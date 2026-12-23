use super::*;

#[test]
fn prompt_encoding_is_required_only_for_missing_active_embeddings() {
    let values = vec![0.0; 4096];
    let supplied = MossImageEmbeddings {
        values: &values,
        batch: 1,
        sequence: 1,
        mask: None,
    };
    for positive in [None, Some(supplied)] {
        for negative in [None, Some(supplied)] {
            let inputs = MossImageAdvancedInputs {
                positive,
                negative,
                ..Default::default()
            };
            assert_eq!(
                needs_prompt_encoding(inputs, MossImageAcceleration::Off, 1.0, false),
                positive.is_none()
            );
            // A NAG negative is always encoded from its text.
            assert!(needs_prompt_encoding(
                inputs,
                MossImageAcceleration::Off,
                1.0,
                true
            ));
            assert_eq!(
                needs_prompt_encoding(inputs, MossImageAcceleration::Off, 2.0, false),
                positive.is_none() || negative.is_none()
            );
            assert_eq!(
                needs_prompt_encoding(
                    inputs,
                    MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
                    2.0,
                    false
                ),
                positive.is_none()
            );
            // The turbo and DMD2 LoRAs run the flow sampler, so CFG above 1 needs a negative
            // branch exactly as ordinary sampling does; at their default CFG 1 there is none.
            for mode in [
                MossImageAcceleration::Turbo4Bf16,
                MossImageAcceleration::Turbo8Bf16,
                MossImageAcceleration::Dmd2Bf16,
            ] {
                assert_eq!(
                    needs_prompt_encoding(inputs, mode, 2.0, false),
                    positive.is_none() || negative.is_none()
                );
                assert_eq!(
                    needs_prompt_encoding(inputs, mode, 1.0, false),
                    positive.is_none()
                );
            }
        }
    }
}

use crate::transformer::{Geometry, Transformer};
use candle_gen::{
    candle_core::{DType, Tensor},
    weights::Weights,
};
use serde_json::Value;
use std::collections::HashMap;
fn fixture(name: &str) -> Value {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/gen-core/tests/fixtures/moss_image/tiny_author")
        .join(name);
    serde_json::from_slice(&std::fs::read(p).unwrap()).unwrap()
}
fn tensor(v: &Value, dtype: DType) -> Tensor {
    let shape: Vec<usize> = serde_json::from_value(v["shape"].clone()).unwrap();
    let data: Vec<f32> = serde_json::from_value(v["values"].clone()).unwrap();
    Tensor::from_vec(data, shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}
fn geometry(d: &Value) -> Geometry {
    let c = &d["config"];
    Geometry {
        dim: c["dim"].as_u64().unwrap() as usize,
        ffn: c["ffn_dim"].as_u64().unwrap() as usize,
        heads: c["num_heads"].as_u64().unwrap() as usize,
        layers: c["num_layers"].as_u64().unwrap() as usize,
        text: c["text_dim"].as_u64().unwrap() as usize,
        freq: c["freq_dim"].as_u64().unwrap() as usize,
        channels: c["latent_channels"].as_u64().unwrap() as usize,
    }
}
fn weights(v: &Value, dtype: DType) -> Weights {
    Weights::from_map(
        v.as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), tensor(v, dtype)))
            .collect(),
    )
}
fn checked_delta(a: &[f32], shape: &[usize], b: &[f32], expected_shape: &[usize]) -> f32 {
    assert_eq!(shape, expected_shape, "oracle shape");
    assert_eq!(a.len(), b.len(), "oracle count");
    assert_eq!(
        shape.iter().product::<usize>(),
        a.len(),
        "oracle shape/count"
    );
    assert!(
        a.iter().chain(b).all(|v| v.is_finite()),
        "nonfinite oracle value"
    );
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}
fn compare(actual: &Tensor, expected: &Value, tolerance: f32, label: &str) {
    let a = loader::tensor_f32(actual).unwrap();
    let b: Vec<f32> = serde_json::from_value(expected["values"].clone()).unwrap();
    let shape: Vec<usize> = serde_json::from_value(expected["shape"].clone()).unwrap();
    let max = checked_delta(&a, actual.dims(), &b, &shape);
    assert!(max <= tolerance, "{label}: max abs {max} > {tolerance}");
}
#[test]
fn numerical_oracle_rejects_nan_truncation_and_shape_mismatch_sc26325() {
    assert_eq!(checked_delta(&[1., 2.], &[2], &[1., 2.], &[2]), 0.);
    for (a, shape, b, expected_shape) in [
        (vec![f32::NAN], vec![1], vec![0.], vec![1]),
        (vec![0.], vec![1], vec![f32::NAN], vec![1]),
        (vec![f32::INFINITY], vec![1], vec![0.], vec![1]),
        (vec![1.], vec![1], vec![1., 2.], vec![2]),
        (vec![1., 2.], vec![2], vec![1.], vec![2]),
        (vec![1., 2.], vec![1, 2], vec![1., 2.], vec![2, 1]),
    ] {
        assert!(
            std::panic::catch_unwind(|| checked_delta(&a, &shape, &b, &expected_shape)).is_err()
        );
    }
}
#[test]
fn descriptors_keep_acceleration_explicit() {
    for descriptor in [descriptor_base(), descriptor_sft()] {
        assert!(descriptor.capabilities.supports_lora);
        assert!(descriptor.capabilities.supports_lokr);
        assert!(descriptor.capabilities.supports_prompt_batch);
        assert!(descriptor.capabilities.supports_sequential_offload);
        assert_eq!(
            descriptor.capabilities.pag,
            Some(moss_image_pag_capability())
        );
        let pag_cap = descriptor.capabilities.pag.as_ref().unwrap();
        assert_eq!(pag_cap.num_blocks, 42);
        assert_eq!(pag_cap.default_layers, vec![20]);
        assert!(candle_gen::gen_core::registry::model_descriptor_errors(&descriptor).is_empty());
    }
    let request = GenerationRequest {
        steps: Some(8),
        ..Default::default()
    };
    assert_eq!(
        MossImageResolved::resolve(MossImageVariant::Sft, &request)
            .unwrap()
            .acceleration,
        MossImageAcceleration::Off
    );
    let pag_zero = GenerationRequest {
        features: candle_gen::gen_core::FeatureParams {
            pag: Some(candle_gen::gen_core::pag::PagConfig {
                scale: 0.0,
                layers: Some(vec![20]),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(MossImageResolved::resolve(MossImageVariant::Sft, &pag_zero)
        .unwrap()
        .pag
        .is_none());
    let pag_invalid = GenerationRequest {
        features: candle_gen::gen_core::FeatureParams {
            pag: Some(candle_gen::gen_core::pag::PagConfig {
                scale: 2.0,
                layers: Some(vec![42]),
                ..Default::default()
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    assert!(MossImageResolved::resolve(MossImageVariant::Sft, &pag_invalid).is_err());
}

#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn exact_author_graph_fp32_bf16_and_ragged_masks() {
    let d = fixture("fixture.json");
    let g = geometry(&d);
    let x = tensor(&d["inputs"]["hidden_states"], DType::F32);
    let c = tensor(&d["inputs"]["encoder_hidden_states"], DType::F32);
    let mask: Vec<f32> =
        serde_json::from_value(d["inputs"]["encoder_attention_mask"]["values"].clone()).unwrap();
    let times: Vec<f32> =
        serde_json::from_value(d["inputs"]["timestep"]["values"].clone()).unwrap();
    for case in d["cases"].as_array().unwrap() {
        let dtype = if case["dtype"] == "float32" {
            DType::F32
        } else {
            DType::BF16
        };
        let model = Transformer::load(&weights(&d["weights"], dtype), g, None).unwrap();
        let skip: Vec<u32> = serde_json::from_value(case["skip_layers"].clone()).unwrap();
        let mut outputs = Vec::new();
        for (b, time) in times.iter().enumerate() {
            outputs.push(
                model
                    .forward(
                        &x.narrow(0, b, 1).unwrap(),
                        *time,
                        &c.narrow(0, b, 1).unwrap(),
                        &mask[b * 4..(b + 1) * 4]
                            .iter()
                            .map(|v| *v as u8)
                            .collect::<Vec<_>>(),
                        &skip,
                        &CancelFlag::default(),
                    )
                    .unwrap(),
            );
        }
        compare(
            &Tensor::cat(&outputs, 0).unwrap(),
            &case["velocity"],
            if dtype == DType::F32 { 2e-6 } else { 0.001 },
            &format!("author {dtype:?}/{skip:?}"),
        );
    }
}
#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn exact_author_leaf_functions() {
    ordinary_author_time_silu(&Device::Cpu);
    let d = fixture("fixture.json");
    let l = &d["leaf_ops"];
    compare(
        &transformer::test_norm(
            &tensor(&l["rms_input"], DType::F32),
            tensor(&l["rms_weight"], DType::F32),
        )
        .unwrap(),
        &l["rms_expected"],
        2e-7,
        "RMSNorm",
    );
    compare(
        &transformer::situ(
            &tensor(&l["situ_hidden"], DType::F32),
            &tensor(&l["situ_gate"], DType::F32),
        )
        .unwrap(),
        &l["situ_expected"],
        2e-7,
        "situ",
    );
    compare(
        &transformer::rope(2, 3, 3, 8, DType::F32, &Device::Cpu).unwrap(),
        &l["rope_2x3_text3"],
        2e-7,
        "rope",
    );
}

pub(crate) fn ordinary_author_time_silu(device: &Device) {
    // CI_IMPACT: five tiny BF16 activation checks, reached only through existing
    // manual CPU/CUDA profiles. Reuse actual author nn.SiLU hooks; no new golden.
    let time_fixture: Value = serde_json::from_str(include_str!(
        "../../../../contracts/gen-core/tests/fixtures/moss_image/tiny_edit_v2/fixture.json"
    ))
    .unwrap();
    let mut eager_differs = false;
    for probe in time_fixture["time_probes"].as_array().unwrap() {
        let input = &probe["silu_input"];
        let shape: Vec<usize> = serde_json::from_value(input["shape"].clone()).unwrap();
        let values: Vec<f32> = serde_json::from_value(input["values"].clone()).unwrap();
        let input = Tensor::from_vec(values, shape, device)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        compare(
            &transformer::ordinary_time_silu(&input).unwrap(),
            &probe["silu"],
            0.0,
            "author BF16 time SiLU",
        );
        let eager = loader::tensor_f32(&candle_gen::candle_nn::ops::silu(&input).unwrap()).unwrap();
        let expected: Vec<f32> = serde_json::from_value(probe["silu"]["values"].clone()).unwrap();
        eager_differs |= eager != expected;
    }
    assert!(
        eager_differs,
        "author time SiLU hooks must discriminate eager BF16 rounding"
    );
}

#[test]
fn same_owned_buffer_auth_rejects_substitution_even_while_original_pin_is_stable() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("transformer/pipeline_moss_image.py");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let approved=include_bytes!("../../../../contracts/gen-core/tests/fixtures/moss_image/tiny_author/frozen_author_pipeline.py");
    std::fs::write(&path, approved).unwrap();
    let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
    let asset = loader::Asset::new(
        &spec,
        path.clone(),
        MossImageAssetRole::Transformer,
        SFT_REPO,
        SFT_REVISION,
        "transformer/pipeline_moss_image.py",
    )
    .unwrap();
    let owned = asset.authenticated_bytes().unwrap();
    assert_eq!(&owned, approved);
    let mut substituted = owned.clone();
    substituted[100] ^= 1;
    asset.pin.verify_unchanged().unwrap();
    assert!(asset.verify_owned_bytes(&substituted).is_err());
    assert!(asset.verify_owned_bytes(&owned[..owned.len() - 1]).is_err());
    asset.verify_owned_bytes(&owned).unwrap();
    std::fs::write(path, b"replacement after owned read").unwrap();
    assert!(asset.authenticated_bytes().is_err());
    assert_eq!(
        &owned, approved,
        "the parser owns the exact authenticated bytes independently of later path replacement"
    );
}

#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn exact_unmerged_fp32_residual_and_fixed_noise_recurrence() {
    let d = fixture("dmd_fixture.json");
    let base = weights(&d["base_weights"], DType::BF16);
    let replace = weights(&d["replacement_tensors"], DType::F32);
    let base = transformer::install_replacements(&base, &replace).unwrap();
    let mut map = HashMap::new();
    for (name, a) in d["adapters"].as_object().unwrap() {
        map.insert(
            format!("diffusion_model.{name}.lora_down.weight"),
            tensor(&a["down"], DType::F32),
        );
        map.insert(
            format!("diffusion_model.{name}.lora_up.weight"),
            tensor(&a["up"], DType::F32),
        );
        map.insert(
            format!("diffusion_model.{name}.alpha"),
            Tensor::new(a["alpha"].as_f64().unwrap() as f32, &Device::Cpu).unwrap(),
        );
    }
    let adapter = Weights::from_map(map);
    let model = Transformer::load(&base, geometry(&d), Some(&adapter)).unwrap();
    let z = tensor(&d["noise"], DType::F32);
    let q = tensor(&d["mix_matrix"], DType::F32);
    let ctx = tensor(&d["conditioning"], DType::F32);
    let mask: Vec<f32> = serde_json::from_value(d["mask"]["values"].clone()).unwrap();
    let mask: Vec<_> = mask.iter().map(|v| *v as u8).collect();
    let codes: Vec<f32> = serde_json::from_value(d["step_codes"]["values"].clone()).unwrap();
    let mut x0 = Tensor::zeros(z.shape(), DType::F32, &Device::Cpu).unwrap();
    for (i, code) in codes.iter().enumerate() {
        let expected = &d["runs"]["correct_widened"]["steps"][i];
        let x = pipeline::dmd_input(&z, &q, &x0).unwrap();
        let previous = if i == 0 {
            Tensor::zeros(z.shape(), DType::F32, &Device::Cpu).unwrap()
        } else {
            tensor(
                &d["runs"]["correct_widened"]["steps"][i - 1]["x0"],
                DType::F32,
            )
        };
        compare(
            &pipeline::dmd_input(&z, &q, &previous).unwrap(),
            &expected["input"],
            2e-6,
            "DMD Q orientation",
        );
        compare(
            &x,
            &expected["input"],
            0.001,
            "DMD input with accumulated BF16 tolerance",
        );
        let v = model
            .forward(&x, *code, &ctx, &mask, &[], &CancelFlag::default())
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        compare(&v, &expected["velocity"], 0.001, "DMD velocity");
        x0 = z.sub(&v).unwrap();
        compare(&x0, &expected["x0"], 0.001, "DMD x0");
    }
    // Leaf residual dtype/value assertions discriminate BF16 merge or cast-down, independently
    // of end-to-end BF16 attention implementation tolerances.
    let probe = &d["projection_probe"];
    let name = probe["module"].as_str().unwrap();
    let input = tensor(&probe["input"], DType::F32);
    let project = |adapter, in_base_dtype| {
        transformer::test_projection(
            &base,
            name,
            geometry(&d).dim,
            adapter,
            in_base_dtype,
            &input,
        )
        .unwrap()
    };
    let p = project(Some(&adapter), false);
    assert_eq!(p.dtype(), DType::F32);
    compare(&p, &probe["correct"], 2e-7, "unmerged projection");
    // The four-step author's LoRALinear instead returns the backbone dtype:
    // `out + (up(down(x.float())) * alpha / rank).to(out.dtype)`.
    let factors = &d["adapters"][name];
    let (down, up) = (
        tensor(&factors["down"], DType::F32),
        tensor(&factors["up"], DType::F32),
    );
    let scale = factors["alpha"].as_f64().unwrap() / down.dim(0).unwrap() as f64;
    let delta = input
        .broadcast_matmul(&down.t().unwrap())
        .and_then(|rank| rank.broadcast_matmul(&up.t()?))
        .and_then(|delta| (delta * scale)?.to_dtype(DType::BF16))
        .unwrap();
    let backbone = project(None, false);
    let p = project(Some(&adapter), true);
    assert_eq!((backbone.dtype(), p.dtype()), (DType::BF16, DType::BF16));
    assert_eq!(
        loader::tensor_f32(&p).unwrap(),
        loader::tensor_f32(&backbone.add(&delta).unwrap()).unwrap()
    );
    assert_ne!(
        loader::tensor_f32(&p).unwrap(),
        loader::tensor_f32(&backbone).unwrap()
    );
}

#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn mask_and_cancellation_refuse_before_blocks() {
    let d = fixture("fixture.json");
    let model = Transformer::load(&weights(&d["weights"], DType::F32), geometry(&d), None).unwrap();
    let x = tensor(&d["inputs"]["hidden_states"], DType::F32);
    let c = tensor(&d["inputs"]["encoder_hidden_states"], DType::F32);
    assert!(model
        .forward(&x, 2.0, &c, &[0; 8], &[], &CancelFlag::default())
        .is_err());
    let cancel = CancelFlag::default();
    cancel.cancel();
    assert!(matches!(
        model.forward(&x, 2.0, &c, &[1; 8], &[], &cancel),
        Err(candle_gen::CandleError::Canceled)
    ));
}

pub(crate) fn synthetic_sources() -> Sources {
    Sources{variant:MossImageVariant::Sft,adapter_pins:vec![],selection:Some(MossImageAcceleration::Off),ordinary:vec![],mixed:None,full:None,headers:BTreeMap::new(),config:MossImageConfig::default(),
        text_config:candle_llm::models::qwen35::Qwen35Config::from_json(&serde_json::json!({"hidden_size":4096,"num_hidden_layers":2,"intermediate_size":24,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"vocab_size":32,"linear_num_value_heads":2,"linear_num_key_heads":1,"linear_key_head_dim":8,"linear_value_head_dim":8})).unwrap(),
        tokenizer:{let path=std::env::current_exe().unwrap();loader::Asset{#[cfg(feature="test-support")] fixture_digest:None,pin:PinnedWeightsFile::pin(path).unwrap(),role:MossImageAssetRole::Tokenizer,repo:SFT_REPO,revision:SFT_REVISION,relative:"tokenizer/tokenizer.json".into()}},
        spec:LoadSpec::new(WeightsSource::Dir("synthetic-unloaded-only".into())),enhancer_head:None}
}
fn synthetic_generator() -> MossImageGenerator {
    MossImageGenerator {
        descriptor: descriptor_sft(),
        sources: synthetic_sources(),
        device: Device::Cpu,
        state: Mutex::new(State::default()),
        contract: route(MossImageVariant::Sft)
            .weights_free_memory_contract(&LoadSpec::new(WeightsSource::Dir("unused".into())))
            .unwrap(),
        admission: Mutex::new(None),
    }
}
fn synthetic_report() -> MossImageExecutionReport {
    let r =
        MossImageResolved::resolve(MossImageVariant::Sft, &GenerationRequest::default()).unwrap();
    let assets = SNAPSHOT_FILES
        .iter()
        .filter(|p| **p != "LICENSE")
        .map(|path| {
            let role = if path.starts_with("transformer/") {
                MossImageAssetRole::Transformer
            } else if path.starts_with("text_encoder/") {
                MossImageAssetRole::TextEncoder
            } else if path.starts_with("tokenizer/") {
                MossImageAssetRole::Tokenizer
            } else if path.starts_with("scheduler/") {
                MossImageAssetRole::Scheduler
            } else {
                MossImageAssetRole::Vae
            };
            let a = moss_image_asset(SFT_REPO, SFT_REVISION, path).unwrap();
            MossImageAssetReceipt {
                role,
                repository: SFT_REPO.into(),
                revision: SFT_REVISION.into(),
                relative_path: (*path).into(),
                sha256: a.sha256.into(),
            }
        })
        .collect();
    let cond = MossImageConditioningInputReceipt {
        source: MossImageConditioningSource::Text,
        sha256: "a".repeat(64),
        sequence_length: 1,
        valid_tokens: 1,
    };
    MossImageExecutionReport::new(MossImageExecutionData {
        execution_device: MossImageExecutionDevice::Cpu,
        selected_stream_device: None,
        sampling: MossImageSamplingReceipt::Euler {
            sigmas: moss_image_schedule(r.steps, r.shift, r.training_shift).unwrap(),
        },
        resolved: r,
        assets,
        samples: vec![MossImageSampleReceipt {
            seed: Some(1),
            noise_sha256: "b".repeat(64),
        }],
        conditioning: vec![MossImageConditioningReceipt {
            positive: cond.clone(),
            negative: Some(cond),
        }],
        images_per_prompt: 1,
        latent_shape: [1, 128, 64, 64],
        output_kind: MossImageOutputKind::Images,
        component_dtypes: component_dtypes(MossImageAcceleration::Off, true),
        adapter_reports: vec![],
        pag: None,
        prompt_enhancement: None,
    })
    .unwrap()
}
#[test]
fn failure_and_cancel_clear_completed_receipt_and_allow_reentry() {
    // Synthetic metadata exercises failure state only; it cannot load or produce a model result.
    let g = synthetic_generator();
    candle_gen::lock_recover(&g.state).report = Some(synthetic_report());
    let req = GenerationRequest {
        width: 17,
        ..Default::default()
    };
    assert!(g.generate(&req, &mut |_| {}).is_err());
    assert!(g.last_execution_report().is_none());
    candle_gen::lock_recover(&g.state).report = Some(synthetic_report());
    let req = GenerationRequest::default();
    req.cancel.cancel();
    assert!(matches!(
        g.generate(&req, &mut |_| {}),
        Err(gen_core::Error::Canceled)
    ));
    assert!(g.last_execution_report().is_none());
    let mut req = GenerationRequest::default();
    req.extensions.moss_image_mut().options = Some(MossImageOptions {
        acceleration: MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
        ..Default::default()
    });
    assert!(g
        .generate(&req, &mut |_| {})
        .unwrap_err()
        .to_string()
        .contains("provision frozen"));
    assert!(g.last_execution_report().is_none());
    assert!(g.validate(&GenerationRequest::default()).is_ok());
}
#[test]
fn completed_entrypoints_never_reuse_a_previous_receipt_after_rejection_or_cancel() {
    let g = synthetic_generator();
    let invalid = GenerationRequest {
        width: 17,
        ..Default::default()
    };
    for streaming in [false, true] {
        candle_gen::lock_recover(&g.state).report = Some(synthetic_report());
        let result = if streaming {
            g.generate_streaming_with_execution_report(
                &invalid,
                &mut |_| panic!("image request has no audio chunks"),
                &mut |_| {},
            )
        } else {
            g.generate_with_execution_report(&invalid, &mut |_| {})
        };
        assert!(result.is_err());
        assert!(g.last_execution_report().is_none());
    }
    let cancelled = GenerationRequest::default();
    cancelled.cancel.cancel();
    candle_gen::lock_recover(&g.state).report = Some(synthetic_report());
    assert!(matches!(
        g.generate_with_execution_report(&cancelled, &mut |_| {}),
        Err(gen_core::Error::Canceled)
    ));
    assert!(g.last_execution_report().is_none());
    // Edit validation fails before loading a renderer or accessing model tensors.
    candle_gen::lock_recover(&g.state).report = Some(synthetic_report());
    let mut empty_edit = GenerationRequest::default();
    empty_edit.extensions.moss_image_mut().edit =
        Some(gen_core::moss_image_edit::MossImageEditRequest::default());
    assert!(g
        .generate_with_execution_report(&empty_edit, &mut |_| {})
        .is_err());
    assert!(g.last_execution_report().is_none());
    assert!(g.last_edit_execution_report().is_none());
    assert!(g
        .generate_with_execution_report(&invalid, &mut |_| {})
        .is_err());
    assert!(g.last_execution_report().is_none());
}

#[test]
fn supplied_embeddings_compact_noncontiguous_masks_and_hash_exact_inputs() {
    let mut values = vec![0f32; 2 * 3 * 4096];
    for (i, v) in values.iter_mut().enumerate() {
        *v = i as f32 / 10000.0;
    }
    let mask = [1, 0, 1, 0, 1, 0];
    let e = MossImageEmbeddings {
        values: &values,
        batch: 2,
        sequence: 3,
        mask: Some(&mask),
    };
    e.validate(3).unwrap();
    let c = text_encoder::supplied(e, &Device::Cpu).unwrap();
    assert_eq!(c.rows[0].dims(), [1, 2, 4096]);
    assert_eq!(c.rows[1].dims(), [1, 1, 4096]);
    assert_eq!(c.receipts[0].valid_tokens, 2);
    assert_eq!(
        c.receipts[1].sha256,
        text_encoder::digest_f32(&values[3 * 4096..], Some(&mask[3..]))
    );
    let actual = loader::tensor_f32(&c.rows[0]).unwrap();
    assert_eq!(&actual[..4096], &values[..4096]);
    assert_eq!(&actual[4096..], &values[8192..12288]);
}
#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn supplied_fp32_conditioning_preserves_precision_until_selected_projection_sc26324() {
    // sc-26324 (F-276): the same ingestion path runs on CUDA and CPU. Deliberately
    // non-BF16 values plus a ragged mask expose narrowing before a full-FP32 consumer.
    let mut values = vec![0f32; 3 * 4096];
    for (i, value) in values.iter_mut().enumerate() {
        *value = 1.001 + (i % 19) as f32 * 0.013;
    }
    let mask = [1, 0, 1];
    let supplied = text_encoder::supplied(
        MossImageEmbeddings {
            values: &values,
            batch: 1,
            sequence: 3,
            mask: Some(&mask),
        },
        &Device::Cpu,
    )
    .unwrap();
    assert_eq!(supplied.rows[0].dtype(), DType::F32);
    let compact = loader::tensor_f32(&supplied.rows[0]).unwrap();
    assert_eq!(&compact[..4096], &values[..4096]);
    assert_eq!(&compact[4096..], &values[8192..]);
    assert_eq!(
        supplied.receipts[0].sha256,
        text_encoder::digest_f32(&values, Some(&mask))
    );

    let d = fixture("fixture.json");
    let g = geometry(&d);
    let context = supplied.rows[0]
        .narrow(2, 0, g.text)
        .unwrap()
        .contiguous()
        .unwrap();
    let rounded = context
        .to_dtype(DType::BF16)
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap();
    assert_ne!(
        loader::tensor_f32(&context).unwrap(),
        loader::tensor_f32(&rounded).unwrap()
    );
    let full = Transformer::load(&weights(&d["weights"], DType::F32), g, None).unwrap();
    let actual = full.project_context(&context).unwrap();
    assert_eq!(actual.dtype(), DType::F32);
    let actual = loader::tensor_f32(&actual).unwrap();
    let input = loader::tensor_f32(&context).unwrap();
    let projection: Vec<f32> =
        serde_json::from_value(d["weights"]["text_embedder.proj.weight"]["values"].clone())
            .unwrap();
    let bias: Vec<f32> =
        serde_json::from_value(d["weights"]["text_embedder.proj.bias"]["values"].clone()).unwrap();
    for (row, input) in input.chunks_exact(g.text).enumerate() {
        for output in 0..g.dim {
            let expected = input
                .iter()
                .zip(&projection[output * g.text..(output + 1) * g.text])
                .fold(0f32, |sum, (x, w)| sum + x * w)
                + bias[output];
            assert!((actual[row * g.dim + output] - expected).abs() < 1e-6);
        }
    }
    let wrong = loader::tensor_f32(&full.project_context(&rounded).unwrap()).unwrap();
    assert!(actual.iter().zip(&wrong).any(|(a, b)| (a - b).abs() > 1e-4));
    let x = tensor(&d["inputs"]["hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let output = full
        .forward(&x, 500.0, &context, &[1, 1], &[], &CancelFlag::default())
        .unwrap();
    let wrong = full
        .forward(&x, 500.0, &rounded, &[1, 1], &[], &CancelFlag::default())
        .unwrap();
    assert!(loader::tensor_f32(&output)
        .unwrap()
        .iter()
        .zip(loader::tensor_f32(&wrong).unwrap())
        .any(|(a, b)| (a - b).abs() > 1e-8));

    // Ordinary and unmerged DMD keep BF16 text projection weights; the consumer
    // still performs the author's BF16 conversion, even with FP32 time/head islands.
    let ordinary = weights(&d["weights"], DType::BF16);
    let dm = fixture("dmd_fixture.json");
    let mixed = transformer::install_replacements(
        &ordinary,
        &weights(&dm["replacement_tensors"], DType::F32),
    )
    .unwrap();
    for (name, w) in [("ordinary", ordinary), ("mixed", mixed)] {
        let model = Transformer::load(&w, g, None).unwrap();
        let output = model.project_context(&context).unwrap();
        assert_eq!(output.dtype(), DType::BF16, "{name}");
        assert_eq!(
            loader::tensor_f32(&output).unwrap(),
            loader::tensor_f32(&model.project_context(&rounded).unwrap()).unwrap(),
            "{name}"
        );
    }
}

#[test]
fn load_refuses_noncanonical_precision_and_missing_prepared_children() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("config.json");
    std::fs::write(&p, b"untrusted").unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
    spec.prepare_with_file_pins([]).unwrap();
    let e = loader::Asset::new(
        &spec,
        p.clone(),
        MossImageAssetRole::Transformer,
        SFT_REPO,
        SFT_REVISION,
        "transformer/config.json",
    )
    .err()
    .unwrap();
    assert!(e.to_string().contains("prepared source missing"));
    let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
    spec.prepare_with_file_pins([PinnedWeightsFile::pin(&p).unwrap()])
        .unwrap();
    assert!(loader::Asset::new(
        &spec,
        p,
        MossImageAssetRole::Transformer,
        SFT_REPO,
        SFT_REVISION,
        "transformer/config.json"
    )
    .is_err());
    let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
    spec.precision = Precision::Fp32;
    assert!(Sources::new(MossImageVariant::Sft, &spec).is_err());
}
#[test]
fn dmd_header_validation_checks_finite_values_coverage_dtype_and_mutation() {
    let tmp = tempfile::tempdir().unwrap();
    let p = tmp.path().join("tiny.safetensors");
    let save = |v: f32| {
        let m: HashMap<_, _> = [(
            "test".to_string(),
            Tensor::new(&[v, 2.0], &Device::Cpu).unwrap(),
        )]
        .into_iter()
        .collect();
        candle_gen::candle_core::safetensors::save(&m, &p).unwrap();
    };
    save(1.0);
    let mut a = loader::Asset {
        #[cfg(feature = "test-support")]
        fixture_digest: None,
        pin: PinnedWeightsFile::pin(&p).unwrap(),
        role: MossImageAssetRole::DmdTime,
        repo: DMD_REPO,
        revision: DMD_REVISION,
        relative: "tiny.safetensors".into(),
    };
    let expected = [("test".into(), vec![2])].into_iter().collect();
    loader::validate_frozen_bytes(&std::fs::read(&p).unwrap(), &expected).unwrap();
    assert!(loader::validate_frozen_bytes(
        &std::fs::read(&p).unwrap(),
        &[("extra".into(), vec![2])].into_iter().collect()
    )
    .is_err());
    save(f32::NAN);
    assert!(a.pin.verify_unchanged().is_err());
    a.pin = PinnedWeightsFile::pin(&p).unwrap();
    assert!(
        loader::validate_frozen_bytes(&std::fs::read(&p).unwrap(), &expected)
            .unwrap_err()
            .to_string()
            .contains("nonfinite")
    );
}
/// The checkpoint tensors of a text encoder of `synthetic_sources`' geometry: zero weights, no head.
fn synthetic_text_weights(dtype: DType) -> HashMap<String, Tensor> {
    let cfg = synthetic_sources().text_config;
    let n = |v: i32| v as usize;
    let (h, inter) = (n(cfg.hidden_size), n(cfg.intermediate_size));
    let (heads, head_dim) = (n(cfg.linear_num_value_heads), n(cfg.linear_value_head_dim));
    let value = heads * head_dim;
    let conv = 2 * n(cfg.linear_key_head_dim) * n(cfg.linear_num_key_heads) + value;
    let mut map = HashMap::new();
    let mut put = |name: String, shape: &[usize]| {
        map.insert(
            format!("{MOSS_TEXT_ENCODER_PREFIX}.{name}"),
            Tensor::zeros(shape, dtype, &Device::Cpu).unwrap(),
        );
    };
    put("embed_tokens.weight".into(), &[n(cfg.vocab_size), h]);
    put("norm.weight".into(), &[h]);
    for i in 0..cfg.num_layers {
        assert!(
            cfg.is_linear(i),
            "the synthetic config has linear layers only"
        );
        for (name, shape) in [
            ("input_layernorm.weight", vec![h]),
            ("post_attention_layernorm.weight", vec![h]),
            ("mlp.gate_proj.weight", vec![inter, h]),
            ("mlp.up_proj.weight", vec![inter, h]),
            ("mlp.down_proj.weight", vec![h, inter]),
            ("linear_attn.in_proj_qkv.weight", vec![conv, h]),
            ("linear_attn.in_proj_z.weight", vec![value, h]),
            ("linear_attn.in_proj_a.weight", vec![heads, h]),
            ("linear_attn.in_proj_b.weight", vec![heads, h]),
            (
                "linear_attn.conv1d.weight",
                vec![conv, 1, n(cfg.linear_conv_kernel_dim)],
            ),
            ("linear_attn.A_log", vec![heads]),
            ("linear_attn.dt_bias", vec![heads]),
            ("linear_attn.norm.weight", vec![head_dim]),
            ("linear_attn.out_proj.weight", vec![h, value]),
        ] {
            put(format!("layers.{i}.{name}"), &shape);
        }
    }
    map
}
/// `synthetic_text_weights` loaded at FP32.
fn synthetic_text_encoder() -> Qwen35Model {
    Qwen35Model::from_weights_headless(
        &candle_llm::primitives::Weights::from_map(synthetic_text_weights(DType::F32), Device::Cpu),
        MOSS_TEXT_ENCODER_PREFIX,
        synthetic_sources().text_config,
    )
    .unwrap()
}
#[cfg(feature = "test-support")]
#[test]
fn encoder_estimate_equals_the_loaded_encoder_on_each_device() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("model-00001-of-00001.safetensors");
    // The published shards are BF16 and also hold a vision tower the loader skips.
    let mut tensors = synthetic_text_weights(DType::BF16);
    tensors.insert(
        "visual.blocks.0.weight".into(),
        Tensor::zeros((64, 64), DType::BF16, &Device::Cpu).unwrap(),
    );
    candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
    let pin = PinnedWeightsFile::pin(&path).unwrap();
    let digest = *pin.require_content_sha256().unwrap();
    let mut s = synthetic_sources();
    s.headers.insert(
        digest,
        weightsmeta::safetensors_path_tensor_headers(&path).unwrap(),
    );
    s.ordinary = vec![loader::Asset {
        fixture_digest: Some(digest),
        pin,
        role: MossImageAssetRole::TextEncoder,
        repo: SFT_REPO,
        revision: SFT_REVISION,
        relative: "text_encoder/model-00001-of-00001.safetensors".into(),
    }];
    let resident = |encoder: &Qwen35Model| encoder.weight_census().total().resident_bytes;
    let priced = |on_cpu| {
        memory_strategy::runtime_facts(&s, on_cpu)
            .unwrap()
            .asset_facts
            .conditioning_bytes
    };
    // The encoder picks its compute dtype from the device it is built on, so only a real
    // accelerator shows the narrow one constructed.
    let mut devices = vec![Device::Cpu];
    devices.extend(candle_gen::default_device().ok().filter(|d| !d.is_cpu()));
    for device in devices {
        assert_eq!(
            priced(device.is_cpu()),
            resident(&s.text(&device).unwrap()),
            "{device:?}"
        );
    }
    // What the loader hands over at either dtype, checkable without an accelerator.
    for on_cpu in [true, false] {
        let (plain, _) = loader::load_weights(
            &s.ordinary,
            MossImageAssetRole::TextEncoder,
            &Device::Cpu,
            loader::text_encoder_dtype(on_cpu),
            &["language_model."],
        )
        .unwrap()
        .into_checkpoint_parts();
        let loaded: usize = plain
            .values()
            .map(|t| t.elem_count() * t.dtype().size_in_bytes())
            .sum();
        assert_eq!(priced(on_cpu), loaded as u64);
    }
    assert_eq!(priced(true), 2 * priced(false));
}
fn enhanced_request(staged: bool) -> GenerationRequest {
    GenerationRequest {
        prompt: "a cat".into(),
        enhance_prompt: true,
        memory: Some(gen_core::GenerationMemory {
            stage_residency: staged,
            ..Default::default()
        }),
        ..Default::default()
    }
}
#[test]
fn static_loaded_and_runtime_admission_agree_on_an_enhanced_request() {
    let generator = synthetic_generator();
    let s = &generator.sources;
    for staged in [false, true] {
        let enhanced = enhanced_request(staged);
        let plain = GenerationRequest {
            enhance_prompt: false,
            ..enhanced.clone()
        };
        let r = MossImageResolved::resolve(MossImageVariant::Sft, &enhanced).unwrap();
        let runtime = memory_strategy::estimate(s, &r, &enhanced, 1, staged, true).unwrap();
        let preload = memory_strategy::preload_estimate(s, &r, &enhanced, 1, staged, true).unwrap();
        assert_eq!(preload.peak_bytes, runtime);
        assert_eq!(
            generator
                .estimated_peak_bytes(&enhanced, MossImageAdvancedInputs::default())
                .unwrap(),
            runtime
        );
        let demand = enhancer::memory_demand(&s.text_config, &enhanced, true)
            .unwrap()
            .unwrap();
        assert_eq!(demand.head, 32 * 4096 * 4);
        let bare = memory_strategy::preload_estimate(s, &r, &plain, 1, staged, true).unwrap();
        assert_eq!(
            preload.asset_facts.conditioning_bytes,
            bare.asset_facts.conditioning_bytes + demand.head
        );
        if !staged {
            // The render holds the head too, so the resident peak grows by exactly the head.
            assert_eq!(runtime, bare.peak_bytes + demand.head);
            // An accelerator attaches the head at BF16. These sources hold no encoder weights, the
            // only other cost that depends on the device.
            let gpu = memory_strategy::estimate(s, &r, &enhanced, 1, staged, false).unwrap();
            assert_eq!(gpu, bare.peak_bytes + demand.head / 2);
        }
        // A budget long enough to outgrow the render shows in every estimate.
        let long = GenerationRequest {
            enhance_max_tokens: Some(MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT),
            prompt_batch: vec!["a long prompt ".repeat(20_000)],
            ..enhanced.clone()
        };
        let long = memory_strategy::preload_estimate(s, &r, &long, 1, staged, true).unwrap();
        assert!(long.workspace_bytes > preload.workspace_bytes);
        assert!(long.peak_bytes > preload.peak_bytes);
    }
}
#[test]
fn a_warm_enhancer_head_is_credited_once_and_priced_again_when_staging() {
    let generator = synthetic_generator();
    let resident = enhanced_request(false);
    let budget = MemoryBudget {
        total_bytes: u64::MAX / 2,
        committed_bytes: u64::MAX / 4,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    let peak = |req: &GenerationRequest| {
        generator
            .estimated_peak_bytes(req, MossImageAdvancedInputs::default())
            .unwrap()
    };
    let demand = |req: &GenerationRequest| {
        generator
            .estimated_incremental_peak_bytes(req, MossImageAdvancedInputs::default(), budget)
            .unwrap()
    };
    let cold = peak(&resident);
    assert_eq!(demand(&resident), cold);

    // What the first enhanced request leaves behind: the encoder with its head attached.
    let mut text = synthetic_text_encoder();
    let body = text.weight_census().total().resident_bytes;
    text.attach_lm_head(Tensor::zeros((32, 4096), DType::F32, &Device::Cpu).unwrap())
        .unwrap();
    let held = text.weight_census().total().resident_bytes;
    let head = held - body;
    // The peak prices the head a CPU load attaches, FP32, so the credit below never subtracts more
    // head than the peak carries.
    let priced = enhancer::memory_demand(&generator.sources.text_config, &resident, true)
        .unwrap()
        .unwrap();
    assert_eq!(priced.head, head);
    candle_gen::lock_recover(&generator.state).text = Some(text);

    // The second enhanced request has the same peak, less everything held, the head once.
    assert_eq!(peak(&resident), cold);
    assert_eq!(demand(&resident), cold - held);

    // Staging drops the warm weights and loads them again: the peak still carries the head.
    let staged = enhanced_request(true);
    let staged_peak = peak(&staged);
    assert_eq!(demand(&staged), staged_peak - held);
    candle_gen::lock_recover(&generator.state).text = None;
    assert_eq!(peak(&staged), staged_peak);
    assert_eq!(demand(&staged), staged_peak);
}
#[test]
fn architecture_facts_and_structural_cost_scale_batch_context_and_guidance() {
    let s = synthetic_sources();
    // Small enough that the denoise step, which context and guidance scale, sets the peak.
    let request = GenerationRequest {
        width: 512,
        height: 512,
        ..Default::default()
    };
    let r = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
    let resident = memory_strategy::estimate(&s, &r, &request, 1, false, true).unwrap();
    let batch = memory_strategy::estimate(&s, &r, &request, 3, false, true).unwrap();
    assert!(batch > resident);
    let mut short = r.clone();
    short.max_sequence_length = 1;
    assert!(memory_strategy::estimate(&s, &short, &request, 1, false, true).unwrap() < resident);
    let mut no_cfg = r.clone();
    no_cfg.guidance = 1.0;
    assert!(memory_strategy::estimate(&s, &no_cfg, &request, 1, false, true).unwrap() < resident);
    let c = memory_strategy::contract_sources(MossImageVariant::Sft, &s, true).unwrap();
    assert_eq!(
        c.architecture_facts.attention_heads,
        Some(s.config.num_heads as u32)
    );
    assert_eq!(
        c.architecture_facts.latent_channels,
        Some(s.config.latent_channels as u32)
    );
    assert!(c.calibration.is_some());
    for strategy in [
        MemoryStrategy::Resident,
        MemoryStrategy::StagedResidency,
        MemoryStrategy::BoundedDecode,
        MemoryStrategy::BoundedAttention,
    ] {
        assert_eq!(
            c.capability(strategy).unwrap().support,
            MemoryStrategySupport::Implemented,
            "{strategy:?}"
        );
    }
    assert_eq!(
        c.capability(MemoryStrategy::BoundedTransformerResidency)
            .unwrap()
            .support,
        MemoryStrategySupport::Missing
    );
}
/// A published-style LoRA over every projection of the fixture transformer.
fn published_lora(model: &Transformer, down: f32) -> Weights {
    let mut map = HashMap::new();
    for (name, (output, input)) in model.projection_shapes() {
        let prefix = format!("diffusion_model.{name}");
        for (part, value, shape) in [
            ("lora_down", down, (2, input)),
            ("lora_up", 0.05, (output, 2)),
        ] {
            map.insert(
                format!("{prefix}.{part}.weight"),
                Tensor::full(value, shape, &Device::Cpu).unwrap(),
            );
        }
        map.insert(
            format!("{prefix}.alpha"),
            Tensor::new(2f32, &Device::Cpu).unwrap(),
        );
    }
    Weights::from_map(map)
}
fn fixture_backbone(dtype: DType, source: u8) -> pipeline::Backbone {
    let d = fixture("fixture.json");
    pipeline::Backbone {
        key: pipeline::BackboneKey {
            dtype,
            sources: vec![[source; 32]],
        },
        transformer: Transformer::load(&weights(&d["weights"], dtype), geometry(&d), None).unwrap(),
    }
}
/// What `pipeline::Renderer::load` builds over a kept base, without the published files.
fn lora_renderer(
    mode: MossImageAcceleration,
    base: pipeline::Backbone,
    down: f32,
) -> pipeline::Renderer {
    let mut transformer = base.transformer;
    if mode.applies_unmerged_lora() {
        let lora = published_lora(&transformer, down);
        transformer.attach_low_rank(&lora).unwrap();
    }
    if mode.rounds_lora_residual() {
        transformer.keep_low_rank_in_base_dtype();
    }
    pipeline::Renderer {
        mode,
        transformer,
        backbone: Some(base.key),
        dataspace: None,
        adapter_reports: vec![],
        dmd_report: None,
    }
}
#[test]
fn a_mode_switch_keeps_an_equal_base_and_frees_its_lora_before_conditioning() {
    let (turbo4, turbo8) = (
        MossImageAcceleration::Turbo4Bf16,
        MossImageAcceleration::Turbo8Bf16,
    );
    let base = fixture_backbone(DType::BF16, 1);
    let key = base.key.clone();
    let token = base.transformer.immutable_base_tensor_id();
    let bare = base.transformer.resident_bytes();
    let factors: u64 = base
        .transformer
        .projection_shapes()
        .iter()
        // The published eight- and four-step LoRAs adapt block projections only.
        .filter(|(path, _)| path.starts_with("layers."))
        .map(|(_, (output, input))| 2 * 4 * (output + input) as u64)
        .sum();
    let mut generator = synthetic_generator();
    generator.state.get_mut().unwrap().renderer = Some(lora_renderer(turbo8, base, 0.1));
    assert_eq!(generator.retained_weight_bytes(), Some(bare + factors));

    let synchronized = std::cell::Cell::new(0);
    let sync = || {
        synchronized.set(synchronized.get() + 1);
        Ok(())
    };
    let state = generator.state.get_mut().unwrap();
    assert!(!state
        .release_for_request(turbo8, false, Some(&key), sync)
        .unwrap());
    assert!(state.renderer.is_some(), "the same mode changes nothing");
    assert_eq!(synchronized.get(), 0);
    assert!(state
        .release_for_request(turbo4, false, Some(&key), sync)
        .unwrap());
    assert!(state.renderer.is_none());
    assert_eq!(synchronized.get(), 1, "freed factors reach the driver");
    assert_eq!(
        generator.retained_weight_bytes(),
        Some(bare),
        "the kept base stays charged, without the old LoRA"
    );
    let state = generator.state.get_mut().unwrap();
    state
        .select_renderer(turbo4, sync, |kept| {
            Ok(lora_renderer(turbo4, kept.unwrap(), 0.2))
        })
        .unwrap();
    let renderer = state.renderer.as_ref().unwrap();
    assert_eq!(renderer.transformer.immutable_base_tensor_id(), token);
    assert_eq!(renderer.transformer.resident_bytes(), bare + factors);
    assert!(state.backbone.is_none(), "one owner, so one charge");
}
#[test]
fn a_mode_switch_drops_a_base_the_next_request_does_not_run() {
    let off = MossImageAcceleration::Off;
    let turbo4 = MossImageAcceleration::Turbo4Bf16;
    let same = fixture_backbone(DType::BF16, 1).key;
    let other_file = fixture_backbone(DType::BF16, 2).key;
    let other_dtype = fixture_backbone(DType::F32, 1).key;
    for (edit, wanted) in [
        (false, Some(&other_file)),
        (false, Some(&other_dtype)),
        (false, None),
        (true, Some(&same)),
    ] {
        // Both as another mode's renderer and as a base left by an unfinished switch.
        for bare in [false, true] {
            let base = fixture_backbone(DType::BF16, 1);
            let mut state = State::default();
            if bare {
                state.backbone = Some(base);
            } else {
                state.renderer = Some(lora_renderer(off, base, 0.0));
            }
            assert!(state
                .release_for_request(turbo4, edit, wanted, || Ok(()))
                .unwrap());
            assert!(state.renderer.is_none() && state.backbone.is_none());
        }
    }
    // A renderer that widened its own base has none to hand over.
    let mut own = lora_renderer(off, fixture_backbone(DType::BF16, 1), 0.0);
    own.backbone = None;
    assert!(own.into_backbone().is_none());
}
/// Sources whose `text_encoder/`, `vae/` and transformer files hold the given contents.
fn sealed_sources(root: &std::path::Path, text: &str, transformer: &str) -> Sources {
    let mut sources = synthetic_sources();
    let mut pins = Vec::new();
    for (relative, content, role) in [
        (
            "text_encoder/model.safetensors",
            text,
            MossImageAssetRole::TextEncoder,
        ),
        ("vae/model.safetensors", "vae", MossImageAssetRole::Vae),
        (
            "transformer/model.safetensors",
            transformer,
            MossImageAssetRole::Transformer,
        ),
    ] {
        let path = root.join(relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
        let mut asset = sources.tokenizer.clone();
        asset.pin = PinnedWeightsFile::pin(&path).unwrap();
        asset.role = role;
        asset.relative = relative.into();
        pins.push(asset.pin.clone());
        // Like a load that has not selected a mode, leave the transformer to the sealed pins.
        if role != MossImageAssetRole::Transformer {
            sources.ordinary.push(asset);
        }
    }
    sources.spec = LoadSpec::new(WeightsSource::Dir(root.into()));
    sources.spec.prepare_with_file_pins(pins).unwrap();
    sources
}
#[test]
fn source_reconfiguration_keeps_only_a_base_the_new_load_seals() {
    let temp = tempfile::tempdir().unwrap();
    let generator = |name: &str, text: &str, transformer: &str| {
        let mut generator = synthetic_generator();
        generator.sources = sealed_sources(&temp.path().join(name), text, transformer);
        generator
    };
    let base = |generator: &MossImageGenerator| {
        let mut base = fixture_backbone(DType::BF16, 0);
        base.key.sources = generator
            .sources
            .spec
            .prepared_file_pins()
            .iter()
            .filter(|(path, _)| path.parent().unwrap().ends_with("transformer"))
            .map(|(_, pin)| *pin.require_content_sha256().unwrap())
            .collect();
        base
    };
    let turbo8 = MossImageAcceleration::Turbo8Bf16;

    let mut current = generator("current", "text", "bf16");
    let kept = base(&current);
    let token = kept.transformer.immutable_base_tensor_id();
    let bytes = kept.transformer.resident_bytes();
    current.state.get_mut().unwrap().renderer = Some(lora_renderer(turbo8, kept, 0.1));
    let next = generator("next", "text", "bf16");
    let next_spec = next.sources.spec.clone();
    assert!(current.adopt(next).unwrap());
    assert_eq!(current.retained_weight_bytes(), Some(bytes));
    let state = current.state.get_mut().unwrap();
    assert!(state.renderer.is_none(), "the new load attaches its LoRA");
    assert_eq!(
        state
            .backbone
            .as_ref()
            .unwrap()
            .transformer
            .immutable_base_tensor_id(),
        token
    );
    assert_eq!(current.sources.spec.weights, next_spec.weights);

    // Another transformer shares nothing that is loaded, so the owner loads it cold and this
    // generator keeps serving its own load, whole.
    let mut current = generator("whole", "text", "bf16");
    let kept = base(&current);
    current.state.get_mut().unwrap().renderer = Some(lora_renderer(turbo8, kept, 0.1));
    let before = current.retained_weight_bytes();
    let spec = current.sources.spec.weights.clone();
    assert!(!current.adopt(generator("int8", "text", "int8")).unwrap());
    assert_eq!(current.retained_weight_bytes(), before);
    assert_eq!(current.sources.spec.weights, spec);
}
#[test]
fn shared_components_are_decided_by_sealed_content_not_by_path() {
    let temp = tempfile::tempdir().unwrap();
    let sources = |name: &str, text: &str| sealed_sources(&temp.path().join(name), text, "dit");
    let (a, b, c) = (
        sources("a", "text"),
        sources("b", "text"),
        sources("c", "other"),
    );
    assert!(a.same_component(&b, "text_encoder/"));
    assert!(!a.same_component(&c, "text_encoder/"));
    assert!(a.same_component(&c, "vae/"));
    assert!(!a.same_component(&b, "absent/"));
}
#[test]
fn source_reconfiguration_needs_sealed_resident_loads() {
    let temp = tempfile::tempdir().unwrap();
    let mut generator = synthetic_generator();
    assert!(!generator.supports_source_reconfiguration());
    let mut staged = sealed_sources(temp.path(), "text", "dit").spec;
    assert!(!generator.try_reconfigure_sources(&staged).unwrap());
    generator.sources.spec = staged.clone();
    assert!(generator.supports_source_reconfiguration());
    staged.offload_policy = OffloadPolicy::Sequential;
    assert!(!generator.try_reconfigure_sources(&staged).unwrap());
    let unprepared = LoadSpec::new(staged.weights.clone());
    assert!(!generator.try_reconfigure_sources(&unprepared).unwrap());
    generator.sources.spec = staged;
    assert!(!generator.supports_source_reconfiguration());
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn renderer_off_on_off_never_reuses_modified_backbone() {
    let ordinary = fixture("fixture.json");
    let g = geometry(&ordinary);
    let mut state = State::default();
    let mode = MossImageAcceleration::Off;
    let make = |mode, dtype| {
        Ok(pipeline::Renderer {
            mode,
            transformer: Transformer::load(&weights(&ordinary["weights"], dtype), g, None).unwrap(),
            backbone: None,
            dataspace: None,
            adapter_reports: vec![],
            dmd_report: None,
        })
    };
    state
        .select_renderer(mode, || Ok(()), |_| make(mode, DType::BF16))
        .unwrap();
    let x = tensor(&ordinary["inputs"]["hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let ctx = tensor(&ordinary["inputs"]["encoder_hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let run = |s: &State| {
        let result = s.renderer.as_ref().unwrap().transformer.forward(
            &x,
            731.25,
            &ctx,
            &[1, 1, 1, 0],
            &[],
            &CancelFlag::default(),
        );
        __model_proof_output!(result).unwrap()
    };
    let first = loader::tensor_f32(&run(&state)).unwrap();
    let accelerated = MossImageAcceleration::Dmd(MossDmdPrecision::FullFp32);
    state
        .select_renderer(accelerated, || Ok(()), |_| make(accelerated, DType::F32))
        .unwrap();
    assert_eq!(state.renderer.as_ref().unwrap().mode, accelerated);
    state
        .select_renderer(mode, || Ok(()), |_| make(mode, DType::BF16))
        .unwrap();
    assert_eq!(first, loader::tensor_f32(&run(&state)).unwrap());

    // The BF16 modes share that base. Through a kept base each must reproduce its own cold load
    // bit for bit, and a return to Off must reproduce the ordinary graph.
    let key = fixture_backbone(DType::BF16, 1).key;
    state.renderer.as_mut().unwrap().backbone = Some(key.clone());
    let token = |s: &State| {
        let transformer = &s.renderer.as_ref().unwrap().transformer;
        transformer.immutable_base_tensor_id()
    };
    let base = token(&state);
    for (next, down) in [
        (MossImageAcceleration::Turbo8Bf16, 0.1),
        (MossImageAcceleration::Turbo4Bf16, 0.2),
        (mode, 0.0),
    ] {
        state
            .release_for_request(next, false, Some(&key), || Ok(()))
            .unwrap();
        state
            .select_renderer(
                next,
                || Ok(()),
                |kept| Ok(lora_renderer(next, kept.unwrap(), down)),
            )
            .unwrap();
        assert_eq!(token(&state), base);
        let switched = loader::tensor_f32(&run(&state)).unwrap();
        let cold = State {
            renderer: Some(lora_renderer(next, fixture_backbone(DType::BF16, 1), down)),
            ..Default::default()
        };
        assert_eq!(switched, loader::tensor_f32(&run(&cold)).unwrap());
        assert_eq!(switched == first, next == mode);
    }

    // Swap a real external LoRA through the public cache-facing interface. Its tensors
    // change the output, but the immutable backbone allocation must survive ON and OFF.
    let base_dir = tempfile::tempdir().unwrap();
    let base_path = base_dir.path().join("synthetic-source");
    std::fs::write(&base_path, b"synthetic fixture base identity").unwrap();
    let base_pin = PinnedWeightsFile::pin(&base_path).unwrap();
    let mut base_spec = LoadSpec::new(WeightsSource::Dir(base_dir.path().into()));
    base_spec
        .prepare_with_file_pins([base_pin.clone()])
        .unwrap();
    let (target, (output, input)) = state
        .renderer
        .as_ref()
        .unwrap()
        .transformer
        .projection_shapes()
        .into_iter()
        .next()
        .unwrap();
    let adapter_file = tempfile::NamedTempFile::new().unwrap();
    let output_root = std::env::var_os("MODEL_PROOF_OUTPUT_DIR").map(std::path::PathBuf::from);
    if let Some(root) = &output_root {
        std::fs::create_dir_all(root).unwrap();
    }
    let adapter_path = output_root
        .as_ref()
        .map(|root| root.join("warm-adapter.safetensors"))
        .unwrap_or_else(|| adapter_file.path().to_path_buf());
    let factors: HashMap<String, Tensor> = [
        (
            format!("{target}.lora_A.weight"),
            Tensor::full(0.1f32, (1, input), &Device::Cpu).unwrap(),
        ),
        (
            format!("{target}.lora_B.weight"),
            Tensor::full(0.1f32, (output, 1), &Device::Cpu).unwrap(),
        ),
    ]
    .into_iter()
    .collect();
    candle_gen::candle_core::safetensors::save(&factors, adapter_path.as_path()).unwrap();
    let mut adapted_spec =
        LoadSpec::new(base_spec.weights.clone()).with_adapters(vec![AdapterSpec::new(
            adapter_path.as_path().into(),
            0.7,
            AdapterKind::Lora,
        )]);
    adapted_spec
        .prepare_with_file_pins([
            base_pin,
            PinnedWeightsFile::pin(adapter_path.as_path()).unwrap(),
        ])
        .unwrap();
    let mut generator = synthetic_generator();
    generator.sources.spec = base_spec.clone();
    *generator.state.get_mut().unwrap() = state;
    let base_residency = generator
        .state
        .get_mut()
        .unwrap()
        .renderer
        .as_ref()
        .unwrap()
        .transformer
        .resident_bytes();
    let token = generator
        .state
        .get_mut()
        .unwrap()
        .renderer
        .as_ref()
        .unwrap()
        .transformer
        .immutable_base_tensor_id();
    let budget = MemoryBudget {
        total_bytes: u64::MAX,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    assert!(generator
        .try_reconfigure_adapters(&adapted_spec, budget)
        .unwrap());
    let current = generator.state.get_mut().unwrap();
    assert_eq!(
        current
            .renderer
            .as_ref()
            .unwrap()
            .transformer
            .immutable_base_tensor_id(),
        token
    );
    assert_eq!(
        current
            .renderer
            .as_ref()
            .unwrap()
            .transformer
            .resident_bytes(),
        base_residency + ((input + output) * 4) as u64
    );
    let adapted = loader::tensor_f32(&run(current)).unwrap();
    assert_ne!(first, adapted);
    assert!(generator
        .try_reconfigure_adapters(&base_spec, budget)
        .unwrap());
    let current = generator.state.get_mut().unwrap();
    assert_eq!(
        current
            .renderer
            .as_ref()
            .unwrap()
            .transformer
            .immutable_base_tensor_id(),
        token
    );
    assert_eq!(
        current
            .renderer
            .as_ref()
            .unwrap()
            .transformer
            .resident_bytes(),
        base_residency
    );
    let restored = loader::tensor_f32(&run(current)).unwrap();
    assert_eq!(first, restored);
    if let Some(root) = output_root {
        std::fs::write(root.join("warm-adapter-result.json"), serde_json::to_vec_pretty(&serde_json::json!({
            "fixture":"tiny_author/fixture.json", "device":"candle-cpu", "baseTensorAllocationRetained":true,
            "ordinary":first, "adapted":adapted, "restored":restored
        })).unwrap()).unwrap();
    }
    #[cfg(feature = "model-inference-proof")]
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED tests::renderer_off_on_off_never_reuses_modified_backbone"
    );
}

#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn warm_admission_credits_only_actual_provider_weights() {
    let d = fixture("fixture.json");
    let generator = synthetic_generator();
    assert_eq!(generator.retained_weight_bytes(), Some(0));
    let mode = MossImageAcceleration::Off;
    let model = Transformer::load(&weights(&d["weights"], DType::F32), geometry(&d), None).unwrap();
    let actual = model.resident_bytes();
    assert!(actual > 0);
    candle_gen::lock_recover(&generator.state).renderer = Some(pipeline::Renderer {
        mode,
        transformer: model,
        backbone: None,
        dataspace: None,
        adapter_reports: vec![],
        dmd_report: None,
    });
    let request = GenerationRequest::default();
    let peak = generator
        .estimated_peak_bytes(&request, MossImageAdvancedInputs::default())
        .unwrap();
    assert_eq!(generator.retained_weight_bytes(), Some(actual));
    let budget = MemoryBudget {
        total_bytes: u64::MAX / 2,
        committed_bytes: actual + 123456,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    assert_eq!(
        generator
            .estimated_incremental_peak_bytes(&request, MossImageAdvancedInputs::default(), budget)
            .unwrap(),
        peak - actual
    );
    let tiny = MemoryBudget {
        committed_bytes: 1,
        ..budget
    };
    assert_eq!(
        generator
            .estimated_incremental_peak_bytes(&request, MossImageAdvancedInputs::default(), tiny)
            .unwrap(),
        peak - 1
    );
}

#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn ordinary_sampler_executes_cfg_zero_one_slg_interval_skips_and_expanded_batch() {
    let d = fixture("fixture.json");
    let renderer = pipeline::Renderer {
        mode: MossImageAcceleration::Off,
        transformer: Transformer::load(&weights(&d["weights"], DType::F32), geometry(&d), None)
            .unwrap(),
        backbone: None,
        dataspace: None,
        adapter_reports: vec![],
        dmd_report: None,
    };
    let c = tensor(&d["inputs"]["encoder_hidden_states"], DType::F32);
    let rows = vec![
        c.narrow(0, 0, 1).unwrap().narrow(1, 0, 3).unwrap(),
        c.narrow(0, 1, 1)
            .unwrap()
            .index_select(&Tensor::new(&[0u32, 2], &Device::Cpu).unwrap(), 1)
            .unwrap(),
    ];
    let positive = text_encoder::Conditioning {
        rows: rows.clone(),
        receipts: vec![],
    };
    let negative = text_encoder::Conditioning {
        rows: rows.iter().map(|r| (r * -0.5).unwrap()).collect(),
        receipts: vec![],
    };
    let noise: Vec<f32> = (0..4 * 4 * 2 * 3)
        .map(|i| (i as f32 * 0.17).sin())
        .collect();
    for cfg in [0.0, 1.0, 3.0] {
        for slg in [false, true] {
            let mut req = GenerationRequest {
                width: 48,
                height: 32,
                count: 2,
                steps: Some(3),
                guidance: Some(cfg),
                prompt_batch: vec!["first".into(), "second".into()],
                ..Default::default()
            };
            req.extensions.moss_image_mut().options = Some(MossImageOptions {
                uncond_skip_layers: Some(vec![1]),
                slg: slg.then_some(MossSkipLayerGuidance {
                    layers: vec![1],
                    scale: 2.0,
                    start: 0.5,
                    stop: 1.0,
                }),
                ..Default::default()
            });
            let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &req).unwrap();
            let mut progress = Vec::new();
            let actual = pipeline::sample(
                &renderer,
                &req,
                &resolved,
                MossImageAdvancedInputs {
                    noise: Some(&noise),
                    output: MossImageOutputKind::Latents,
                    ..Default::default()
                },
                &positive,
                Some(&negative),
                &mut |p| progress.push(p),
            )
            .unwrap();
            let sigmas = moss_image_schedule(3, resolved.shift, resolved.training_shift).unwrap();
            let mut x = noise.clone();
            for step in 0..sigmas.len() - 1 {
                for image in 0..4 {
                    let row = image / 2;
                    let range = image * 24..(image + 1) * 24;
                    let latent =
                        Tensor::from_vec(x[range.clone()].to_vec(), (1, 4, 2, 3), &Device::Cpu)
                            .unwrap();
                    let pos = &positive.rows[row];
                    let neg = &negative.rows[row];
                    let active = resolved.skipping_active(step, sigmas.len() - 1);
                    let pred = |ctx: &Tensor, skip: &[u32]| {
                        loader::tensor_f32(
                            &renderer
                                .transformer
                                .forward(
                                    &latent,
                                    sigmas[step] * 1000.0,
                                    ctx,
                                    &vec![1; ctx.dim(1).unwrap()],
                                    skip,
                                    &req.cancel,
                                )
                                .unwrap(),
                        )
                        .unwrap()
                    };
                    let cond = pred(pos, &[]);
                    let uncond = (cfg != 1.0).then(|| pred(neg, if active { &[1] } else { &[] }));
                    let skipped = (slg && active).then(|| pred(pos, &[1]));
                    let velocity = moss_guidance(
                        &cond,
                        uncond.as_deref(),
                        skipped.as_deref(),
                        cfg,
                        if slg { 2.0 } else { 0.0 },
                    )
                    .unwrap();
                    for (i, v) in velocity.iter().enumerate() {
                        x[image * 24 + i] += v * (sigmas[step + 1] - sigmas[step]);
                    }
                }
            }
            let expected = serde_json::json!({"values":x,"shape":[4,4,2,3]});
            compare(
                &actual.latents,
                &expected,
                2e-6,
                &format!("pipeline cfg{cfg}/slg{slg}"),
            );
            assert_eq!(actual.samples.len(), 4);
            assert!(actual.samples.iter().all(|s| s.seed.is_none()));
            assert_eq!(
                actual.samples[2].noise_sha256,
                text_encoder::digest_f32(&noise[48..72], None)
            );
            assert_eq!(progress.len(), sigmas.len() - 1);
        }
    }
}
#[test]
#[ignore = "manual MOSS CPU model proof; CI lanes=moss-cpu-fixture"]
fn sampler_seed_receipts_progress_cancel_and_warm_reentry_are_actual() {
    let d = fixture("fixture.json");
    let renderer = pipeline::Renderer {
        mode: MossImageAcceleration::Off,
        transformer: Transformer::load(&weights(&d["weights"], DType::F32), geometry(&d), None)
            .unwrap(),
        backbone: None,
        dataspace: None,
        adapter_reports: vec![],
        dmd_report: None,
    };
    let c = tensor(&d["inputs"]["encoder_hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let positive = text_encoder::Conditioning {
        rows: vec![c],
        receipts: vec![],
    };
    let req = GenerationRequest {
        width: 48,
        height: 32,
        count: 2,
        steps: Some(3),
        guidance: Some(1.0),
        seed: Some(77),
        ..Default::default()
    };
    let r = MossImageResolved::resolve(MossImageVariant::Sft, &req).unwrap();
    let run = |req: &GenerationRequest, progress: &mut dyn FnMut(Progress)| {
        pipeline::sample(
            &renderer,
            req,
            &r,
            MossImageAdvancedInputs::default(),
            &positive,
            None,
            progress,
        )
    };
    let first = run(&req, &mut |_| {}).unwrap();
    let second = run(&req, &mut |_| {}).unwrap();
    assert_eq!(
        loader::tensor_f32(&first.latents).unwrap(),
        loader::tensor_f32(&second.latents).unwrap()
    );
    assert_eq!(first.samples, second.samples);
    assert_eq!(first.samples[0].seed, Some(77));
    assert_eq!(first.samples[1].seed, Some(78));
    let canceled = req.clone();
    assert!(matches!(
        run(&canceled, &mut |_| canceled.cancel.cancel()),
        Err(candle_gen::CandleError::Canceled)
    ));
    let mut recovered = req.clone();
    recovered.cancel = CancelFlag::default();
    assert!(run(&recovered, &mut |_| {}).is_ok());
}

#[test]
fn selected_pin_authentication_ignores_unconsumed_optional_pin_mutation_sc26325() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("transformer/pipeline_moss_image.py");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let source=include_bytes!("../../../../contracts/gen-core/tests/fixtures/moss_image/tiny_author/frozen_author_pipeline.py");
    std::fs::write(&path, source).unwrap();
    let unused = tmp.path().join("unused-full-fp32");
    std::fs::write(&unused, b"available unused").unwrap();
    let mut spec = LoadSpec::new(WeightsSource::Dir(tmp.path().into()));
    spec.prepare_with_file_pins([
        PinnedWeightsFile::pin(&path).unwrap(),
        PinnedWeightsFile::pin(&unused).unwrap(),
    ])
    .unwrap();
    std::fs::write(&unused, b"changed unused availability").unwrap();
    assert!(spec.validate_prepared_file_pins().is_err());
    let selected = loader::Asset::new(
        &spec,
        path,
        MossImageAssetRole::Transformer,
        SFT_REPO,
        SFT_REVISION,
        "transformer/pipeline_moss_image.py",
    )
    .unwrap();
    assert_eq!(selected.authenticated_bytes().unwrap(), source);
}

mod training_contract_tests;

#[test]
fn edit_failures_clear_both_reports_release_owned_renderer_and_allow_reentry() {
    let generator = synthetic_generator();
    let ordinary = fixture("fixture.json");
    let model = Transformer::load(
        &weights(&ordinary["weights"], DType::F32),
        geometry(&ordinary),
        None,
    )
    .unwrap();
    let report = MossImageEditExecutionReport {
        base: synthetic_report(),
        adapter_path: "synthetic-only".into(),
        edit_contract: EDIT_CONTRACT.into(),
        adapter_repository: EDIT_REPOSITORY.into(),
        adapter_revision: EDIT_REVISION.into(),
        adapter_sha256: EDIT_WEIGHTS_SHA256.into(),
        config_sha256: EDIT_CONFIG_SHA256.into(),
        applied_projections: 252,
        references: vec![],
        reference_max_edge: 512,
        use_kv_cache: true,
        pag: None,
    };
    {
        let mut state = candle_gen::lock_recover(&generator.state);
        state.report = Some(synthetic_report());
        state.edit_report = Some(report.clone());
        state.renderer = Some(pipeline::Renderer {
            mode: MossImageAcceleration::Off,
            transformer: model,
            backbone: None,
            dataspace: None,
            adapter_reports: vec![],
            dmd_report: None,
        });
    }
    assert!(generator.retained_weight_bytes().unwrap() > 0);
    let mut empty_edit_req = GenerationRequest::default();
    empty_edit_req.extensions.moss_image_mut().edit =
        Some(gen_core::moss_image_edit::MossImageEditRequest::default());
    assert!(generator.generate(&empty_edit_req, &mut |_| {}).is_err());
    assert!(generator.last_edit_execution_report().is_none());
    assert!(generator.last_execution_report().is_none());
    assert_eq!(generator.retained_weight_bytes(), Some(0));
    let references = vec![Image {
        width: 16,
        height: 16,
        pixels: vec![0; 16 * 16 * 3],
    }];
    let edit_req = gen_core::moss_image_edit::MossImageEditRequest {
        references,
        ..Default::default()
    };
    let mut canceled = GenerationRequest::default();
    canceled.extensions.moss_image_mut().edit = Some(edit_req.clone());
    canceled.cancel.cancel();
    assert!(matches!(
        generator.generate(&canceled, &mut |_| {}),
        Err(gen_core::Error::Canceled)
    ));
    let mut request = GenerationRequest::default();
    request.extensions.moss_image_mut().edit = Some(edit_req);
    let error = generator
        .generate(&request, &mut |_| {})
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("exact moss-image-edit package"),
        "fresh call must re-enter validation: {error}"
    );
    candle_gen::lock_recover(&generator.state).edit_report = Some(report);
    assert!(generator
        .generate(
            &GenerationRequest {
                width: 17,
                ..Default::default()
            },
            &mut |_| {}
        )
        .is_err());
    assert!(generator.last_edit_execution_report().is_none());
    assert!(generator.validate(&GenerationRequest::default()).is_ok());
}

#[test]
fn validate_agrees_with_generate_on_edit_requests() {
    let generator = synthetic_generator();
    let reference = Image {
        width: 16,
        height: 16,
        pixels: vec![128; 16 * 16 * 3],
    };
    let make_edit_req = || {
        let mut req = GenerationRequest::default();
        req.extensions.moss_image_mut().edit =
            Some(gen_core::moss_image_edit::MossImageEditRequest {
                references: vec![reference.clone()],
                ..Default::default()
            });
        req
    };

    // Valid edit request passes validate.
    assert!(generator.validate(&make_edit_req()).is_ok());

    // Latents output is accepted by validate (matches typed GenerationOutput::Latents).
    let mut latent_edit = make_edit_req();
    latent_edit
        .extensions
        .moss_image_mut()
        .edit
        .as_mut()
        .unwrap()
        .advanced
        .output = MossImageOutputKind::Latents;
    assert!(generator.validate(&latent_edit).is_ok());

    // Edit + DMD is rejected by validate (matches generate).
    let mut dmd_edit = make_edit_req();
    dmd_edit.extensions.moss_image_mut().options = Some(MossImageOptions {
        acceleration: MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
        ..Default::default()
    });
    let err = generator.validate(&dmd_edit).unwrap_err();
    assert!(
        matches!(err, gen_core::Error::Unsupported(_))
            && err.to_string().contains("no edit sampler"),
        "expected Unsupported edit+DMD refusal, got {err}"
    );

    // Edit + SLG and edit + unconditional skipped layers are accepted by validate.
    let mut slg_edit = make_edit_req();
    slg_edit.extensions.moss_image_mut().options = Some(MossImageOptions {
        slg: Some(MossSkipLayerGuidance {
            scale: 1.5,
            layers: vec![10],
            start: 0.0,
            stop: 1.0,
        }),
        uncond_skip_layers: Some(vec![20]),
        ..Default::default()
    });
    generator.validate(&slg_edit).unwrap();
    // So are another sampler and scheduler.
    let mut sampler_edit = make_edit_req();
    sampler_edit.sampler = Some("er_sde".into());
    sampler_edit.scheduler = Some("simple".into());
    generator.validate(&sampler_edit).unwrap();

    // Edit + conditioning is rejected by validate.
    let mut cond_edit = make_edit_req();
    cond_edit
        .conditioning
        .push(gen_core::Conditioning::Reference {
            image: reference,
            strength: None,
        });
    let err = generator.validate(&cond_edit).unwrap_err();
    assert!(
        matches!(err, gen_core::Error::Unsupported(_))
            && err.to_string().contains("typed edit inputs"),
        "expected Unsupported edit+conditioning refusal, got {err}"
    );
}

#[test]
fn edit_receipts_round_trip_ordered_mixed_aspect_and_duplicate_slots() {
    let mut base = synthetic_report().data().clone();
    base.resolved.uncond_skip_layers.clear();
    let custom_report = AdapterApplyReport {
        adapter_path: "trained-custom.safetensors".into(),
        applied: 1,
        skipped: vec![],
    };
    let mut report = MossImageEditExecutionReport {
        base: MossImageExecutionReport::new(base).unwrap(),
        adapter_path: "synthetic-only".into(),
        edit_contract: EDIT_CONTRACT.into(),
        adapter_repository: EDIT_REPOSITORY.into(),
        adapter_revision: EDIT_REVISION.into(),
        adapter_sha256: EDIT_WEIGHTS_SHA256.into(),
        config_sha256: EDIT_CONFIG_SHA256.into(),
        applied_projections: 252,
        references: vec![],
        reference_max_edge: 512,
        use_kv_cache: true,
        pag: None,
    };
    let slot = |dimensions, digest: char| MossImageEditReferenceReceipt {
        original_dimensions: dimensions,
        encoded_dimensions: dimensions,
        pixels_sha256: digest.to_string().repeat(64),
        resized_pixels_sha256: "b".repeat(64),
        latent_sha256: "c".repeat(64),
    };
    let slots = [
        slot([32, 32], 'a'),
        slot([16, 48], 'b'),
        slot([48, 16], 'c'),
        slot([16, 48], 'b'),
    ];
    assert!(report.validate().is_err());
    for count in 1..=4 {
        report.references = slots[..count].to_vec();
        report.validate().unwrap();
        let roundtrip: MossImageEditExecutionReport =
            serde_json::from_value(serde_json::to_value(&report).unwrap()).unwrap();
        assert_eq!(roundtrip, report);
    }
    report.references.reverse();
    report.validate().unwrap();
    assert_eq!(report.references[0], slots[3]);
    let resolved_pag = candle_gen::gen_core::pag::resolve_pag(
        Some(&moss_image_pag_capability()),
        "moss_image_sft",
        Some(&candle_gen::gen_core::pag::PagConfig {
            scale: 2.25,
            stop: Some(0.75),
            ..Default::default()
        }),
    )
    .unwrap()
    .unwrap();
    let active_pag = resolved_pag.execution_report(report.base.data().resolved.steps);
    let mut pag_base = report.base.data().clone();
    pag_base.pag = Some(active_pag.clone());
    assert!(
        MossImageExecutionReport::new(pag_base.clone()).is_err(),
        "receipt pag report without matching resolved.pag must fail validation"
    );
    pag_base.resolved.pag = Some(resolved_pag);
    let mut pag_edit = report.clone();
    pag_edit.base = MossImageExecutionReport::new(pag_base).unwrap();
    assert!(
        pag_edit.validate().is_err(),
        "mismatched base/edit pag reports must fail validation"
    );
    pag_edit.pag = Some(active_pag);
    pag_edit.validate().unwrap();
    let roundtrip_pag: MossImageEditExecutionReport =
        serde_json::from_value(serde_json::to_value(&pag_edit).unwrap()).unwrap();
    assert_eq!(roundtrip_pag, pag_edit);
    let generator = synthetic_generator();
    // A valid sealed ordinary receipt remains empty even with custom provider reports.
    assert!(report.base.data().adapter_reports.is_empty());
    let mut invalid_base = report.base.data().clone();
    invalid_base.adapter_reports.push(custom_report.clone());
    assert!(MossImageExecutionReport::new(invalid_base).is_err());
    {
        let mut state = candle_gen::lock_recover(&generator.state);
        state.report = Some(report.base.clone());
        state.apply_reports = pipeline::application_reports(None, vec![custom_report.clone()]);
    }
    assert_eq!(
        generator.last_adapter_apply_reports(),
        vec![custom_report.clone()]
    );
    let dmd = AdapterApplyReport {
        adapter_path: "published-dmd.safetensors".into(),
        applied: 252,
        skipped: vec![],
    };
    assert_eq!(
        pipeline::application_reports(Some(&dmd), vec![custom_report.clone()]),
        vec![dmd, custom_report.clone()],
        "unmerged DMD and custom applications must appear once each"
    );
    {
        let mut state = candle_gen::lock_recover(&generator.state);
        state.report = None;
        state.edit_report = Some(report.clone());
        state.apply_reports = vec![
            custom_report.clone(),
            AdapterApplyReport {
                adapter_path: report.adapter_path.clone(),
                applied: report.applied_projections,
                skipped: vec![],
            },
        ];
    }
    assert_eq!(
        generator.last_adapter_apply_reports(),
        vec![
            custom_report,
            AdapterApplyReport {
                adapter_path: report.adapter_path.clone(),
                applied: report.applied_projections,
                skipped: vec![],
            }
        ],
        "edit application reports must retain the custom adapter stack"
    );
    // A failed subsequent entry cannot expose the previous completed application stack.
    assert!(generator
        .generate(
            &GenerationRequest {
                width: 17,
                ..Default::default()
            },
            &mut |_| {}
        )
        .is_err());
    assert!(generator.last_adapter_apply_reports().is_empty());
    report.references.push(slots[0].clone());
    assert!(report.validate().is_err());
    assert!(serde_json::from_value::<MossImageEditExecutionReport>(
        serde_json::to_value(report).unwrap()
    )
    .is_err());
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn training_dmd_overlay_matches_generation_without_changing_parent() {
    let d = fixture("dmd_fixture.json");
    let base = weights(&d["base_weights"], DType::BF16);
    let replace = weights(&d["replacement_tensors"], DType::F32);
    let mut ordinary = Transformer::load(&base, geometry(&d), None).unwrap();
    let base = transformer::install_replacements(&base, &replace).unwrap();
    let mut map = HashMap::new();
    for (name, a) in d["adapters"].as_object().unwrap() {
        map.insert(
            format!("diffusion_model.{name}.lora_down.weight"),
            tensor(&a["down"], DType::F32),
        );
        map.insert(
            format!("diffusion_model.{name}.lora_up.weight"),
            tensor(&a["up"], DType::F32),
        );
        map.insert(
            format!("diffusion_model.{name}.alpha"),
            Tensor::new(a["alpha"].as_f64().unwrap() as f32, &Device::Cpu).unwrap(),
        );
    }
    let adapter = Weights::from_map(map);
    let mut expected = Transformer::load(&base, geometry(&d), Some(&adapter)).unwrap();
    let config = gen_core::TrainingConfig {
        rank: 2,
        alpha: 2.0,
        ..Default::default()
    };
    for model in [&mut ordinary, &mut expected] {
        let factors = model.training_adapter(&config).unwrap();
        for (name, variable) in factors.named_vars() {
            if name.contains("lora_B") {
                variable
                    .set(
                        &Tensor::full(0.03f32, variable.as_tensor().shape(), &Device::Cpu).unwrap(),
                    )
                    .unwrap();
            }
        }
    }
    let noise = tensor(&d["noise"], DType::F32);
    let context = tensor(&d["conditioning"], DType::F32);
    let mask: Vec<f32> = serde_json::from_value(d["mask"]["values"].clone()).unwrap();
    let mask: Vec<_> = mask.iter().map(|v| *v as u8).collect();
    let codes: Vec<f32> = serde_json::from_value(d["step_codes"]["values"].clone()).unwrap();
    let forward = |model: &Transformer| {
        __model_proof_output!(model.forward(
            &noise,
            codes[0],
            &context,
            &mask,
            &[],
            &CancelFlag::default(),
        ))
        .unwrap()
        .to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
    };
    let original = forward(&ordinary);
    let overlay = ordinary.dmd_preview(&adapter, &replace).unwrap();
    assert_eq!(forward(&overlay), forward(&expected));
    assert_eq!(forward(&ordinary), original);
    drop(overlay);
    assert_eq!(forward(&ordinary), original);

    #[cfg(feature = "model-inference-proof")]
    println!("MODEL_INFERENCE_BODY_COMPLETED tests::training_dmd_overlay_matches_generation_without_changing_parent");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn sft_sampling_choices_execute_the_native_graph_and_turbo4_is_euler() {
    let d = fixture("fixture.json");
    let g = geometry(&d);
    let model = Transformer::load(&weights(&d["weights"], DType::F32), g, None).unwrap();
    let context = tensor(&d["inputs"]["encoder_hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let positive = crate::text_encoder::Conditioning {
        rows: vec![context],
        receipts: vec![],
    };
    let request = GenerationRequest {
        width: 32,
        height: 32,
        steps: Some(4),
        guidance: Some(1.0),
        seed: Some(42),
        ..Default::default()
    };
    let mut reference = None;
    for sampler in ["euler", "er_sde"] {
        for scheduler in [
            "moss_training_grid",
            "simple",
            "beta",
            "normal",
            "sgm_uniform",
        ] {
            let req = GenerationRequest {
                sampler: Some(sampler.into()),
                scheduler: Some(scheduler.into()),
                ..request.clone()
            };
            let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &req).unwrap();
            let run = || {
                crate::pipeline::sample_graph(
                    &model,
                    None,
                    &req,
                    &resolved,
                    MossImageAdvancedInputs::default(),
                    &positive,
                    None,
                    &mut |_| {},
                )
                .unwrap()
            };
            let first = run();
            let second = run();
            let observed = __model_proof_output!(first.latents.contiguous()).unwrap();
            let values = loader::tensor_f32(&observed).unwrap();
            assert!(values.iter().all(|v| v.is_finite()));
            assert_eq!(
                values,
                loader::tensor_f32(&second.latents).unwrap(),
                "seeded {sampler}/{scheduler}"
            );
            assert_eq!(
                first.sampling,
                resolved.ordinary_sampling_receipt().unwrap()
            );
            if sampler == "euler" && scheduler == "moss_training_grid" {
                reference = Some(values);
            }
        }
    }
    let mut turbo = request.clone();
    turbo.extensions.moss_image = Some(gen_core::MossImageExtension::from_options(
        MossImageOptions {
            acceleration: MossImageAcceleration::Turbo4Fp32,
            ..Default::default()
        },
    ));
    let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &turbo).unwrap();
    let out = crate::pipeline::sample_graph(
        &model,
        None,
        &turbo,
        &resolved,
        MossImageAdvancedInputs::default(),
        &positive,
        None,
        &mut |_| {},
    )
    .unwrap();
    assert_eq!(Some(loader::tensor_f32(&out.latents).unwrap()), reference);
    for sampler in ["euler", "er_sde"] {
        for scheduler in [
            "moss_training_grid",
            "simple",
            "beta",
            "normal",
            "sgm_uniform",
        ] {
            turbo.sampler = Some(sampler.into());
            turbo.scheduler = Some(scheduler.into());
            let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &turbo).unwrap();
            let execute = || {
                crate::pipeline::sample_graph(
                    &model,
                    None,
                    &turbo,
                    &resolved,
                    MossImageAdvancedInputs::default(),
                    &positive,
                    None,
                    &mut |_| {},
                )
                .unwrap()
            };
            let first = execute();
            let second = execute();
            let values =
                loader::tensor_f32(&__model_proof_output!(first.latents.contiguous()).unwrap())
                    .unwrap();
            assert!(values.iter().all(|value| value.is_finite()));
            assert_eq!(values, loader::tensor_f32(&second.latents).unwrap());
            assert_eq!(
                first.sampling,
                resolved.ordinary_sampling_receipt().unwrap()
            );
        }
    }
    let eight = fixture("dmd_fixture.json");
    let mut factors = HashMap::new();
    for (name, values) in eight["adapters"].as_object().unwrap() {
        factors.insert(
            format!("diffusion_model.{name}.lora_down.weight"),
            tensor(&values["down"], DType::F32),
        );
        factors.insert(
            format!("diffusion_model.{name}.lora_up.weight"),
            tensor(&values["up"], DType::F32),
        );
        factors.insert(
            format!("diffusion_model.{name}.alpha"),
            Tensor::new(values["alpha"].as_f64().unwrap() as f32, &Device::Cpu).unwrap(),
        );
    }
    let adapter = Weights::from_map(factors);
    for mode in [
        MossImageAcceleration::Turbo8Bf16,
        MossImageAcceleration::Turbo8Fp32,
    ] {
        let dtype = if mode.is_full_fp32() {
            DType::F32
        } else {
            DType::BF16
        };
        let parent = weights(&eight["base_weights"], dtype);
        let adapted = Transformer::load(&parent, geometry(&eight), Some(&adapter)).unwrap();
        let original = Transformer::load(&parent, geometry(&eight), None).unwrap();
        let probe = tensor(&eight["noise"], dtype);
        let ctx = tensor(&eight["conditioning"], dtype);
        let mask = vec![1; ctx.dim(1).unwrap()];
        let predict = |m: &Transformer| {
            loader::tensor_f32(
                &m.forward(&probe, 500., &ctx, &mask, &[], &CancelFlag::new())
                    .unwrap(),
            )
            .unwrap()
        };
        assert_ne!(
            predict(&adapted),
            predict(&original),
            "eight-step residual must change the original parent"
        );
        let conditioning = crate::text_encoder::Conditioning {
            rows: vec![ctx],
            receipts: vec![],
        };
        for sampler in ["euler", "er_sde"] {
            for scheduler in [
                "moss_training_grid",
                "simple",
                "beta",
                "normal",
                "sgm_uniform",
            ] {
                let mut req = request.clone();
                req.steps = Some(8);
                req.sampler = Some(sampler.into());
                req.scheduler = Some(scheduler.into());
                req.extensions.moss_image = Some(gen_core::MossImageExtension::from_options(
                    MossImageOptions {
                        acceleration: mode,
                        ..Default::default()
                    },
                ));
                let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &req).unwrap();
                let run = || {
                    crate::pipeline::sample_graph(
                        &adapted,
                        None,
                        &req,
                        &resolved,
                        MossImageAdvancedInputs::default(),
                        &conditioning,
                        None,
                        &mut |_| {},
                    )
                    .unwrap()
                };
                let first = run();
                let second = run();
                let values =
                    loader::tensor_f32(&__model_proof_output!(first.latents.contiguous()).unwrap())
                        .unwrap();
                assert!(values.iter().all(|v| v.is_finite()));
                assert_eq!(
                    values,
                    loader::tensor_f32(&second.latents).unwrap(),
                    "{mode:?}/{sampler}/{scheduler}"
                );
                assert_eq!(
                    first.sampling,
                    resolved.ordinary_sampling_receipt().unwrap()
                );
            }
        }
    }
    #[cfg(feature = "model-inference-proof")]
    println!("MODEL_INFERENCE_BODY_COMPLETED tests::sft_sampling_choices_execute_the_native_graph_and_turbo4_is_euler");
}

#[test]
fn warm_prepared_sources_are_reused_across_geometry_and_sampling_changes() {
    let generator = synthetic_generator();
    let mut state = State::default();
    let cancel = CancelFlag::new();
    let first = generator
        .selected_sources(&mut state, MossImageAcceleration::Off, &cancel)
        .unwrap();
    let second = generator
        .selected_sources(&mut state, MossImageAcceleration::Off, &cancel)
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(&first, &second));
    let request = GenerationRequest {
        width: 2048,
        height: 2048,
        sampler: Some("er_sde".into()),
        scheduler: Some("beta".into()),
        ..Default::default()
    };
    let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
    memory_strategy::estimate(&second, &resolved, &request, 1, false, true).unwrap();
    let third = generator
        .selected_sources(&mut state, resolved.acceleration, &cancel)
        .unwrap();
    assert!(std::sync::Arc::ptr_eq(&first, &third));
    assert_eq!(state.prepared_sources.len(), 1);
    cancel.cancel();
    assert!(generator
        .selected_sources(&mut state, resolved.acceleration, &cancel)
        .is_err());
    assert!(std::sync::Arc::ptr_eq(&first, &state.prepared_sources[0].1));
}

#[test]
fn unprepared_native_loads_keep_the_ordinary_adapter_reload_fallback() {
    let mut generator = synthetic_generator();
    assert!(!generator.supports_adapter_reconfiguration());
    let incoming = LoadSpec::new(WeightsSource::Dir("unprepared-native-caller".into()));
    let budget = MemoryBudget {
        total_bytes: 0,
        committed_bytes: 0,
        reclaimable_bytes: 0,
        reserved_headroom_bytes: 0,
    };
    assert!(!generator
        .try_reconfigure_adapters(&incoming, budget)
        .unwrap());
    assert!(generator.state.get_mut().unwrap().renderer.is_none());
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn resident_vs_optimized_streamed_dit_and_chunked_attention_parity() {
    let d = fixture("fixture.json");
    let g = geometry(&d);
    let w = weights(&d["weights"], DType::F32);
    let resident = Transformer::load(&w, g, None).unwrap();

    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("moss_tiny.safetensors");
    let raw_map: HashMap<String, Tensor> = d["weights"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(k, v)| (k.clone(), tensor(v, DType::F32)))
        .collect();
    candle_gen::candle_core::safetensors::save(&raw_map, &path).unwrap();
    let streamed = Transformer::load_streamed(vec![path], g, &Device::Cpu, DType::F32, 1).unwrap();

    let x = tensor(&d["inputs"]["hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let c = tensor(&d["inputs"]["encoder_hidden_states"], DType::F32)
        .narrow(0, 0, 1)
        .unwrap();
    let mask_f: Vec<f32> =
        serde_json::from_value(d["inputs"]["encoder_attention_mask"]["values"].clone()).unwrap();
    let mask: Vec<u8> = mask_f[..4].iter().map(|v| *v as u8).collect();
    let times: Vec<f32> =
        serde_json::from_value(d["inputs"]["timestep"]["values"].clone()).unwrap();
    let cancel = CancelFlag::default();

    let want = resident
        .forward(&x, times[0], &c, &mask, &[], &cancel)
        .unwrap();
    let got = crate::transformer::with_attention_budget(Some(16), || {
        streamed.forward(&x, times[0], &c, &mask, &[], &cancel)
    })
    .unwrap();
    let max_diff = (&want - &got)
        .unwrap()
        .abs()
        .unwrap()
        .max_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!(
        max_diff < 1e-5,
        "moss_image resident vs streamed+chunked max_diff={max_diff}"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED tests::resident_vs_optimized_streamed_dit_and_chunked_attention_parity");
}

#[test]
fn routes_advertise_nag_with_cfg_off_and_refuse_it_with_cfg_or_pag() {
    use candle_gen::gen_core::{self, GenerationRequest, NagConfig, PagConfig};
    let request = |guidance: Option<f32>, phi: f32| GenerationRequest {
        prompt: "a fox".into(),
        guidance,
        features: gen_core::FeatureParams {
            nag: Some(NagConfig {
                negative_prompt: "blurry".into(),
                phi,
                tau: 2.5,
                alpha: 0.25,
            }),
            ..Default::default()
        },
        ..Default::default()
    };
    let nag = gen_core_moss_image::moss_image::moss_image_nag_capability();
    assert!(gen_core_moss_image::moss_image::MOSS_IMAGE_NAG_WORKSPACE.is_valid());
    for desc in [crate::descriptor_base(), crate::descriptor_sft()] {
        let caps = &desc.capabilities;
        assert_eq!(caps.nag.as_ref(), Some(&nag), "{}", desc.id);
        assert!(caps
            .resolve_nag(&request(Some(1.0), 4.0))
            .unwrap()
            .is_some());
        assert!(caps
            .resolve_nag(&request(Some(1.0), 0.0))
            .unwrap()
            .is_none());
        // The published default CFG scale (3) is on: NAG needs it switched off.
        assert!(matches!(
            caps.resolve_nag(&request(None, 4.0)),
            Err(gen_core::Error::Msg(_))
        ));
        let mut with_pag = request(Some(1.0), 4.0);
        with_pag.features.pag = Some(PagConfig {
            scale: 2.0,
            ..Default::default()
        });
        assert!(caps.resolve_nag(&with_pag).is_err());
    }
}

#[test]
fn nag_layouts_guide_only_video_rows_and_share_edit_references() {
    use candle_gen::gen_core::nag::{NagLayout, NagOutput, NagSpan};
    let (video, positive, references, negative) = (6, 3, 4, 5);
    let t2i = NagLayout::joint([
        NagSpan::target(video),
        NagSpan::positive(positive),
        NagSpan::negative(negative),
    ])
    .unwrap();
    assert_eq!(t2i.target_rows(), video);
    let guided: Vec<_> = t2i
        .outputs()
        .into_iter()
        .filter(|(o, _)| *o == NagOutput::Guided)
        .map(|(_, r)| r)
        .collect();
    assert_eq!(guided, vec![0..video]);
    let edit = NagLayout::new(
        [
            NagSpan::positive(positive),
            NagSpan::target(video),
            NagSpan::negative(negative),
        ],
        [
            NagSpan::positive(positive),
            NagSpan::shared(references),
            NagSpan::target(video),
            NagSpan::negative(negative),
        ],
    )
    .unwrap();
    // Both branches see the reference keys and the video keys; only the video queries are guided.
    let [(pq, pk), (nq, nk)] = edit.branch_shapes();
    assert_eq!((pq, pk), (positive + video, positive + references + video));
    assert_eq!((nq, nk), (video + negative, references + video + negative));
    let guided: Vec<_> = edit
        .outputs()
        .into_iter()
        .filter(|(o, _)| *o == NagOutput::Guided)
        .map(|(_, r)| r)
        .collect();
    assert_eq!(guided, vec![positive..positive + video]);
}

#[test]
fn turbo_nag_defaults_to_the_turbo_cfg_off_and_still_refuses_explicit_cfg() {
    use candle_gen::gen_core::{self, GenerationRequest, NagConfig};
    use gen_core_moss_image::moss_image::{MossImageOptions, MOSS_IMAGE_NAG_SELECTED_DEFAULT};
    let request = |acceleration, guidance: Option<f32>| GenerationRequest {
        prompt: "a fox".into(),
        guidance,
        features: gen_core::FeatureParams {
            nag: Some(NagConfig {
                negative_prompt: "blurry".into(),
                ..Default::default()
            }),
            ..Default::default()
        },
        extensions: gen_core::FamilyExtensions {
            moss_image: Some(gen_core::MossImageExtension::from_options(
                MossImageOptions {
                    acceleration,
                    ..Default::default()
                },
            )),
            ..Default::default()
        },
        ..Default::default()
    };
    for desc in [crate::descriptor_base(), crate::descriptor_sft()] {
        assert_eq!(
            desc.capabilities.nag_selected_default,
            Some(MOSS_IMAGE_NAG_SELECTED_DEFAULT),
            "{}",
            desc.id
        );
    }
    let sft = crate::descriptor_sft();
    let caps = &sft.capabilities;
    for turbo in [
        MossImageAcceleration::Turbo4Fp32,
        MossImageAcceleration::Turbo4Bf16,
        MossImageAcceleration::Turbo8Bf16,
        MossImageAcceleration::Turbo8Fp32,
        MossImageAcceleration::Dmd2Bf16,
    ] {
        // The turbo flow's own default is CFG off, so NAG needs no `guidance`.
        let omitted = request(turbo, None);
        assert_eq!(
            MossImageResolved::resolve(MossImageVariant::Sft, &omitted)
                .unwrap()
                .guidance,
            1.0
        );
        assert!(caps.resolve_nag(&omitted).unwrap().is_some(), "{turbo:?}");
        caps.validate_request(sft.id, &omitted).unwrap();
        assert!(caps
            .resolve_nag(&request(turbo, Some(1.0)))
            .unwrap()
            .is_some());
        // An explicit CFG scale is still refused.
        assert!(
            matches!(
                caps.resolve_nag(&request(turbo, Some(3.0))),
                Err(gen_core::Error::Msg(_))
            ),
            "{turbo:?}"
        );
    }
    // Ordinary sampling defaults to the published scale 3 and DMD to no guidance: both refuse.
    for other in [
        MossImageAcceleration::Off,
        MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
    ] {
        assert!(matches!(
            caps.resolve_nag(&request(other, None)),
            Err(gen_core::Error::Msg(_))
        ));
    }
}

/// The generator prices an active NAG edit at its typed references (which ride in
/// `extensions.moss_image.edit`, never `conditioning`), on a weight-free generator.
#[test]
fn generator_prices_nag_edit_references_from_the_typed_edit_inputs() {
    let generator = synthetic_generator();
    let workspace = gen_core_moss_image::moss_image::MOSS_IMAGE_NAG_WORKSPACE;
    let active = || gen_core::NagConfig {
        negative_prompt: "blurry".into(),
        ..Default::default()
    };
    let side = 2048u32;
    let reference = Image {
        width: side,
        height: side,
        pixels: vec![0; (side * side * 3) as usize],
    };
    let edit = |edge: u32, nag: Option<gen_core::NagConfig>| {
        let mut req = GenerationRequest {
            prompt: "make it night".into(),
            width: 1024,
            height: 1024,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        req.features.nag = nag;
        req.extensions.moss_image = Some(gen_core::MossImageExtension::from_edit(
            gen_core::moss_image_edit::MossImageEditRequest {
                references: vec![reference.clone(); 4],
                reference_max_edge: edge,
                ..Default::default()
            },
        ));
        req
    };
    // Four 2048² references at edge 2048: 4 x 128 x 128 shared reference rows.
    let wide = edit(2048, Some(active()));
    assert_eq!(
        generator.request_nag_workspace_bytes(&wide).unwrap(),
        Some(workspace.incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 65_536))
    );
    // The default edge 512 resizes each to 512²: 4 x 32 x 32 rows.
    let default_edge = edit(512, Some(active()));
    assert_eq!(
        default_edge
            .extensions
            .moss_image
            .as_ref()
            .and_then(|ext| ext.edit.as_ref())
            .map(|edit| edit.reference_max_edge),
        Some(gen_core::moss_image_edit::MossImageEditRequest::default().reference_max_edge)
    );
    assert_eq!(
        generator
            .request_nag_workspace_bytes(&default_edge)
            .unwrap(),
        Some(workspace.incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 4_096))
    );
    // Inactive NAG prices nothing.
    for nag in [
        None,
        Some(gen_core::NagConfig {
            phi: 0.0,
            ..active()
        }),
        Some(gen_core::NagConfig {
            alpha: 0.0,
            ..active()
        }),
    ] {
        assert_eq!(
            generator
                .request_nag_workspace_bytes(&edit(2048, nag))
                .unwrap(),
            None
        );
    }
    // A text-to-image request keeps the shared default.
    let mut t2i = GenerationRequest {
        prompt: "a fox".into(),
        width: 1024,
        height: 1024,
        count: 1,
        guidance: Some(1.0),
        ..Default::default()
    };
    t2i.features.nag = Some(active());
    assert_eq!(
        generator.request_nag_workspace_bytes(&t2i).unwrap(),
        gen_core::nag_request_workspace_bytes(
            &generator.descriptor().capabilities,
            &t2i,
            gen_core::NagRequestShape::of(&t2i),
        )
        .unwrap()
    );
    assert_eq!(
        generator.request_nag_workspace_bytes(&t2i).unwrap(),
        Some(workspace.incremental_workspace_bytes(1024, 1024, 1, 4096, 4096, 0))
    );
}
