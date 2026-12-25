//! Dedicated sealed MLX proof. All captures observe the same model and
//! generation paths as the normal provider. The controller grades the rows.
use super::glimmer_proof::glimmer_native::{second_witness_prompt, DraftInput, NativeProof};
use super::glimmer_proof::{packed, proof_spec, record, reference};
use super::*;
use crate::models::BlockDraft;
use crate::primitives::nn::to_f32_host;
use core_llm::glimmer::{
    self as g,
    draft::DraftTier,
    int4::Execution,
    source::{Kv, Mode},
};
use serde_json::{json, Value};
use std::cell::RefCell;
mod body;
pub(super) mod image;
mod serving;
pub(crate) use body::{attention, context, context_layer, layer_row, peft_observe, qk, selector};
pub(crate) use serving::exact::product;
pub(crate) use serving::q8_parity;
pub(crate) use serving::{
    committed, draft_commit, prompt, raw_tokens, restore, target_commit, target_probabilities,
    verify_rows,
};

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn paired_draft() {
    core_llm::template::with_template_clock(1_788_307_200, || run("glimmer-draft-native"));
    if crate::glimmer_app_build::is_older_process() {
        return;
    }
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_draft_proof::paired_draft");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn paired_peft() {
    core_llm::template::with_template_clock(1_788_307_200, || run("glimmer-adapter-native"));
    if crate::glimmer_app_build::is_older_process() {
        return;
    }
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED provider::glimmer_draft_proof::paired_peft");
}

/// The second adapter pass writes only its witnesses. The ordinary target
/// rows of the same run stay those of the frozen cases.
struct WitnessOnly;
impl packed::TargetProof for WitnessOnly {
    fn inputs(&self, _: &reference::Case, _: &[u32], _: &[u32], _: &[[usize; 2]]) {}
    fn row(&self, _: &reference::Case, _: &str, _: &[f32]) {}
}

impl packed::TargetProof for NativeProof {
    fn inputs(&self, case: &reference::Case, ids: &[u32], positions: &[u32], media: &[[usize; 2]]) {
        self.record_inputs(case, ids, positions, media).unwrap();
    }
    fn row(&self, case: &reference::Case, key: &str, values: &[f32]) {
        if self.request["build"] == "bf16" && self.adapter_path.is_none() && key.starts_with("tap")
        {
            return;
        }
        let columns = if key == "logits" {
            g::VOCAB_SIZE
        } else {
            g::HIDDEN_SIZE
        };
        self.write_f32(
            &format!("target.{}.{key}.native.f32le", case.name),
            [values.len() / columns, columns],
            values,
        )
        .unwrap();
    }
}

fn run(selection: &str) {
    let proof = NativeProof::load("mlx", selection).unwrap();
    let req = &proof.request;
    let modes = packed::MODES
        .into_iter()
        .chain([("bf16", "native-bf16kv", Mode::Bf16)]);
    let (build, name, mode) = modes
        .clone()
        .find(|(build, name, _)| req["build"] == *build && req["mode"] == *name)
        .unwrap();
    let mut spec = proof_spec(&proof.model_path);
    if req["layer_residency"] == "resident" {
        spec.layer_residency = core_llm::LayerResidency::Resident;
    }
    if req["offload_policy"] == "resident" {
        spec.offload_policy = core_llm::OffloadPolicy::Resident;
    }
    spec.block_draft_source = proof.draft_path.as_ref().map(|d| d.display().to_string());
    spec.adapter = proof.adapter_path.as_ref().map(|a| {
        core_llm::adapter::LlmAdapterSpec::from_source(a.display().to_string())
            .with_expected_digest(req["adapter_digest"].as_str().unwrap())
    });
    assert!(matches!(
        mlx_rs::Stream::task_local_or_default()
            .get_device()
            .and_then(|d| d.get_type()),
        Ok(mlx_rs::DeviceType::Gpu)
    ));
    if !packed::verify_kernels(proof.plan["proof"]["fqn"].as_str().unwrap(), mode) {
        return;
    }
    if req["policy"] == image::POLICY {
        image::tiny(&proof);
        mlx_rs::memory::clear_cache();
    }
    mlx_rs::memory::reset_peak_memory();
    let provider = if mode == Mode::Bf16 {
        LlamaProvider::load(&spec)
    } else {
        LlamaProvider::load_glimmer(&spec, mode)
    }
    .unwrap();
    let base = provider.glimmer_base().unwrap();
    assert_eq!(provider.glimmer_mode(), Some(mode));
    super::glimmer_proof::decodes_by_row(&provider);
    let (layers, vision) = provider.glimmer_residency().unwrap();
    assert_eq!(
        (layers, vision),
        (spec.layer_residency, spec.offload_policy)
    );
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    let runtime = provider.glimmer.as_ref().unwrap();
    let draft = runtime.draft.as_ref();
    let adapter = provider.adapter_identity();
    assert_eq!(
        provider.descriptor().capabilities.supports_lora_adapter,
        adapter.is_some()
    );
    assert_eq!(
        provider
            .load_report()
            .unwrap()
            .adapter
            .as_ref()
            .map(|a| &a.adapter_digest),
        adapter.map(|a| &a.adapter_digest)
    );
    assert_eq!(adapter.is_some(), spec.adapter.is_some());
    assert_eq!(draft.is_some(), provider.block_draft.is_some());
    assert_eq!(
        draft.is_some(),
        spec.block_draft_source.is_some(),
        "{:?}",
        provider.load_report
    );
    assert_eq!(
        provider
            .descriptor
            .capabilities
            .speculative
            .iter()
            .any(|c| c.proposer == SpeculativeProposer::BlockDraft),
        draft.is_some()
    );
    let parity = proof.plan.get("mlx_q8_parity").is_some();
    let probe = proof.plan.get("kernel_probe").is_some();
    let compares = req["policy"] == serving::exact::POLICY;
    let times = serving::speed::probe(req["policy"].as_str().unwrap());
    // A timing of an optimized build must be one, and the others stay comparable with the proofs.
    assert!(times.is_none_or(|(_, release)| release != cfg!(debug_assertions)));
    let times = times.map(|(policy, _)| policy);
    let times_bf16 = times == Some(serving::speed::BF16_POLICY);
    let times_int4 = times == Some(serving::speed::INT4_POLICY);
    assert_eq!(probe, compares || times.is_some());
    let mut estimate = runtime.admission.unwrap().required_bytes;
    let mut settled = None;
    if let Some(verified) = draft {
        let block = &provider.block_draft.as_ref().unwrap().model;
        assert_eq!(block.glimmer_identity(), Some(verified.identity()));
        // The loaded INT4 draft reads all its matrices in place for a block of 16 rows.
        let BlockDraft::DFlash2(loaded) = block else {
            panic!("expected the Glimmer DFlash2 draft")
        };
        let packed = match verified.plan().tier() {
            DraftTier::Int4 => 36,
            _ => 0,
        };
        assert_eq!(loaded.rows_in_place(), vec![16; packed]);
        let bytes = BlockDraft::glimmer_load_bytes(verified.plan()).unwrap();
        estimate += bytes;
        assert!(
            core_llm::admit_draft_load(estimate - bytes, bytes, estimate - 1)
                .unwrap()
                .is_some()
        );
        if proof.plan["policy"]["childFootprintCapBytes"] == super::glimmer_proof::BF16_DRAFT_CAP {
            use super::glimmer_proof::BF16_DRAFT_SETTLED_MAX;
            use crate::primitives::weights::{footprint, process_footprint_bytes};
            assert_eq!(mode, Mode::Bf16);
            assert_eq!(verified.plan().tier(), DraftTier::Bf16);
            assert!(!layers.is_sequential() && vision.is_sequential());
            // Don't assume that Metal has already returned the two temporary
            // source windows. Verify disjoint phases before the first forward.
            provider.synchronize_before_release().unwrap();
            mlx_rs::memory::clear_cache();
            footprint::wait_until_at_most(&mut process_footprint_bytes, BF16_DRAFT_SETTLED_MAX);
            let bytes = process_footprint_bytes();
            println!("Glimmer BF16 draft settled load footprint {bytes} bytes, maximum {BF16_DRAFT_SETTLED_MAX}");
            assert!((1..=BF16_DRAFT_SETTLED_MAX).contains(&bytes));
            settled = Some(bytes);
        }
        if !parity && !probe {
            body::draft(&proof, model, block);
            mlx_rs::memory::clear_cache();
        }
    }
    if let Some(a) = adapter {
        assert_eq!(a.adapter_digest, req["adapter_digest"]);
        assert_eq!(a.mapped_projection_count, 8);
        assert_eq!(a.base_model_name_or_path, base.origin().repository());
    }
    let (transfer, refusal) = match adapter {
        None => (None, None),
        Some(_) if base.origin() == g::Tier::Bf16 => (Some("qualified"), None),
        Some(_) => {
            let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../testdata/glimmer/peft/bf16");
            assert!(dir.join("adapter_model.safetensors").is_file());
            let reason = core_llm::adapter::glimmer::validate_peft_dir_for_base(&dir, base)
                .expect_err("BF16 adapter reached a QAD base")
                .to_string();
            assert!(reason.contains("origin"), "{reason}");
            (Some("refused"), Some(reason))
        }
    };
    let diagnostic = req["policy"] == image::POLICY;
    let generation = if parity {
        assert!(draft.is_some() && mode == Mode::MlxQ8);
        assert!(!layers.is_sequential() && !vision.is_sequential());
        let policy = if proof.plan["mlx_q8_parity"].get("geometry").is_some() {
            q8_parity::geometry::POLICY
        } else {
            "glimmer-draft-native-mlx-q8-parity-cv-v1"
        };
        assert_eq!(req["policy"], policy);
        // One additional COW cache (32 MiB max), rowwise replay scratch,
        // projected taps, two score rows and bounded host observations.
        let extra = 128_u64 << 20;
        assert_eq!(proof.plan["mlx_q8_parity"]["extra_bytes"], extra);
        assert!(
            estimate + runtime.admission.unwrap().working_room_bytes + extra
                <= proof.plan["policy"]["childFootprintCapBytes"]
                    .as_u64()
                    .unwrap()
        );
        q8_parity::diagnostic(&provider, &proof);
        None
    } else if probe {
        assert!(draft.is_some() && adapter.is_none() && !layers.is_sequential());
        assert!(match mode {
            Mode::Bf16 => times_bf16,
            Mode::Int4 { .. } => times_int4,
            mode => mode == Mode::MlxQ8 && !times_bf16 && !times_int4,
        });
        assert_eq!(vision.is_sequential(), times_bf16);
        Some(if compares {
            serving::exact::diagnostic(&provider, &proof)
        } else {
            serving::speed::diagnostic(&provider, &proof)
        })
    } else if diagnostic {
        assert!(adapter.is_some() && draft.is_none() && mode == Mode::Bf16);
        assert!(!layers.is_sequential() && vision.is_sequential());
        image::run(&proof, &provider, model, runtime);
        None
    } else {
        for case in &proof.reference.cases {
            let input = case.request().unwrap();
            let (_, prompt) = glimmer::render(&input, &provider.tokenizer).unwrap();
            let expected = usize::from(!prompt.media.is_empty() && vision.is_sequential());
            let before = runtime.staged_loads.get();
            let witness = case.name == "short" && adapter.is_some();
            let capture = witness && !proof.second_input;
            if capture {
                body::begin();
            }
            packed::observe(&proof, case, model, runtime, prompt);
            if capture {
                body::finish_adapter(&proof);
            }
            if witness && proof.second_input {
                let (_, mut prompt) = glimmer::render(&input, &provider.tokenizer).unwrap();
                prompt.ids = second_witness_prompt(&prompt.ids, &case.forced_ids).unwrap();
                body::begin();
                packed::observe(&WitnessOnly, case, model, runtime, prompt);
                body::finish_adapter(&proof);
            }
            assert_eq!(runtime.staged_loads.get() - before, expected);
            mlx_rs::memory::clear_cache();
        }
        Some(serving::generation(&provider, &proof))
    };
    if let Some(stream) = provider.stream_observation() {
        assert!(stream.passes() > proof.reference.cases.len());
        assert_eq!(
            stream.layers_materialized(),
            g::NUM_LAYERS * stream.passes()
        );
        assert_eq!(stream.view_drains(), stream.layers_materialized());
    }
    runtime.check_source().unwrap();
    let activation = match mode {
        Mode::Bf16 | Mode::MlxQ8 => "native",
        Mode::Int4 {
            activation: Execution::W4A8,
            ..
        } => "w4a8",
        Mode::Int4 {
            activation: Execution::W4A16,
            ..
        } => "w4a16",
        _ => unreachable!(),
    };
    let placement = |s| if s { "sequential" } else { "resident" };
    let global = if mode.kv(g::Attention::Global) == Kv::Int4 {
        "q4"
    } else {
        "bf16"
    };
    let precision = draft.map(|d| match d.plan().tier() {
        DraftTier::Bf16 => "bf16",
        DraftTier::Int4 => "int4",
        _ => unreachable!(),
    });
    let origin = adapter.map(|_| match base.origin() {
        g::Tier::Bf16 => "bf16",
        g::Tier::Int4 => "int4",
        _ => unreachable!(),
    });
    let weights = draft.map(|d| {
        d.identity()
            .weight_sha256
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    });
    let observation = record::Observation {
        build,
        mode: name,
        repo: base.repository(),
        revision: base.revision(),
        config_sha256: base.config_sha256(),
        load_required_bytes: estimate,
        working_room_bytes: runtime.admission.unwrap().working_room_bytes,
        peak_allocated_bytes: mlx_rs::memory::get_peak_memory(),
        settled_load_footprint_bytes: settled,
        global_kv: global,
        activation,
        layer_residency: placement(layers.is_sequential()),
        offload_policy: placement(vision.is_sequential()),
        draft_precision: precision,
        draft_sha256: weights,
        draft_revision: draft.map(|d| d.plan().tier().artifact().revision.as_str()),
        supports_lora_adapter: provider.descriptor().capabilities.supports_lora_adapter,
        bf16_transfer: transfer,
        adapter_transfer_refusal: refusal,
        adapter_digest: adapter.map(|a| a.adapter_digest.as_str()),
        adapter_origin: origin,
        adapter_base_revision: adapter.map(|_| base.origin().revision()),
    }
    .json();
    if let (true, Some(generation)) = (probe, &generation) {
        record::speed::publish("runtime", &observation);
        proof.finish_speed(observation, generation.clone()).unwrap();
    } else if let Some(generation) = generation {
        proof.finish(observation, generation).unwrap();
    } else {
        image::finish(&proof, &observation);
    }
}
