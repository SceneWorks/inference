//! Independent frozen upstream data, never expected values calculated by the native implementation.
use super::*;
use candle_gen::gen_core::{GenerationRequest, Progress};
use gen_core_moss_image::{moss_image::*, moss_image_edit::edit_request};
use serde_json::Value;
fn fixture(name: &str) -> Value {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../contracts/gen-core/tests/fixtures/moss_image")
        .join(name);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
fn multi_fixture() -> Value {
    let mut f = fixture("tiny_edit_v2/fixture.json");
    let extra = fixture("tiny_edit_multi/fixture.json");
    assert_eq!(f["weights"], extra["weights"]);
    assert_eq!(f["adapter"], extra["adapter"]);
    f["cases"]
        .as_array_mut()
        .unwrap()
        .extend(extra["cases"].as_array().unwrap().iter().cloned());
    f
}
fn array(v: &Value, device: &Device) -> Tensor {
    let shape: Vec<usize> = serde_json::from_value(v["shape"].clone()).unwrap();
    let values: Vec<f32> = serde_json::from_value(v["values"].clone()).unwrap();
    Tensor::from_vec(values, shape, device)
        .unwrap()
        .to_dtype(if v["dtype"] == "bfloat16" {
            DType::BF16
        } else {
            DType::F32
        })
        .unwrap()
}
fn values(t: &Tensor) -> Vec<f32> {
    crate::loader::tensor_f32(t).unwrap()
}
fn delta(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "oracle shape");
    let (a, b) = (values(a), values(b));
    assert_eq!(a.len(), b.len(), "oracle count");
    assert!(a.iter().chain(&b).all(|x| x.is_finite()), "oracle finite");
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f32::max)
}
fn compare(a: &Tensor, b: &Value, bound: f32, label: &str) {
    let error = delta(a, &array(b, a.device()));
    eprintln!("{label}: max_abs={error}, bound={bound}");
    assert!(error <= bound, "{label}: {error} > {bound}");
}
fn bf16_bound(v: &Value) -> f32 {
    v["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap().abs() as f32)
        .fold(0., f32::max)
        / 64.
        + 1. / 1024.
}
fn compare_bf16(a: &Tensor, b: &Value, label: &str) {
    compare(a, b, bf16_bound(b), label);
}
fn model(f: &Value, device: &Device, fp32: bool) -> Transformer {
    model_with(f, device, fp32, |_| {})
}
/// The edit model, with `before_edit` run on the loaded backbone before the edit adapter installs.
fn model_with(
    f: &Value,
    device: &Device,
    fp32: bool,
    before_edit: impl FnOnce(&mut Transformer),
) -> Transformer {
    let weights = Weights::from_map(
        f["weights"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| {
                let t = array(v, device);
                (
                    k.clone(),
                    if fp32 {
                        t.to_dtype(DType::F32).unwrap()
                    } else {
                        t
                    },
                )
            })
            .collect(),
    );
    let mut model = Transformer::load(
        &weights,
        Geometry {
            dim: 16,
            ffn: 24,
            heads: 2,
            layers: 2,
            text: 12,
            freq: 8,
            channels: 4,
        },
        None,
    )
    .unwrap();
    let adapters = Weights::from_map(
        f["adapter"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), array(v, device)))
            .collect(),
    );
    before_edit(&mut model);
    model.install_edit(&adapters, 2).unwrap();
    if fp32 {
        // Diagnostic graph only: the exact represented BF16 weights widened to F32.
        // Production install continues to reject non-BF16 and non-rank64 packages.
        for block in &mut model.layers {
            for p in [
                &mut block.q,
                &mut block.k,
                &mut block.v,
                &mut block.o,
                &mut block.up_gate,
                &mut block.down,
            ] {
                let a = p.edit_low_rank.as_mut().unwrap();
                a.down = a.down.to_dtype(DType::F32).unwrap();
                a.up = a.up.to_dtype(DType::F32).unwrap();
            }
        }
    }
    model
}
fn masked(v: &Value, mask: &Value, device: &Device) -> Tensor {
    let indices: Vec<u32> = mask["values"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .filter_map(|(i, v)| (v.as_f64().unwrap() != 0.).then_some(i as u32))
        .collect();
    array(v, device)
        .index_select(
            &Tensor::from_vec(indices.clone(), indices.len(), device).unwrap(),
            1,
        )
        .unwrap()
}
fn request() -> GenerationRequest {
    GenerationRequest {
        width: 48,
        height: 32,
        steps: Some(2),
        guidance: Some(4.),
        ..Default::default()
    }
}
fn resolved() -> MossImageResolved {
    MossImageResolved::resolve(MossImageVariant::Sft, &edit_request(&request()).unwrap()).unwrap()
}
fn time_probes(model: &Transformer, f: &Value, device: &Device) {
    for probe in f["time_probes"].as_array().unwrap() {
        for (label, actual, expected) in [
            (
                "time first linear",
                model
                    .time1
                    .forward(&array(&probe["time1_input"], device))
                    .unwrap(),
                &probe["time1"],
            ),
            (
                "time exact SiLU",
                silu(&array(&probe["silu_input"], device)).unwrap(),
                &probe["silu"],
            ),
            (
                "time second linear",
                model
                    .time2
                    .forward(&array(&probe["time2_input"], device))
                    .unwrap(),
                &probe["time2"],
            ),
            (
                "time modulation",
                model
                    .shared
                    .forward(&array(&probe["modulation_flat_input"], device))
                    .unwrap(),
                &probe["modulation_flat"],
            ),
            (
                "time head",
                model
                    .head
                    .forward(&array(&probe["head_flat_input"], device))
                    .unwrap(),
                &probe["head_flat"],
            ),
        ] {
            if matches!(label, "time first linear" | "time exact SiLU") {
                compare(&actual, expected, 0., label);
            } else {
                compare_bf16(&actual, expected, label);
            }
        }
        let input = array(&probe["time1_input"], device);
        let dot = candle_nn::Linear::new(
            model.time1.base.weight().to_dtype(DType::F32).unwrap(),
            None,
        )
        .forward(&input.to_dtype(DType::F32).unwrap())
        .unwrap()
        .to_dtype(DType::BF16)
        .unwrap();
        let split_bias = dot.broadcast_add(model.time1.base.bias().unwrap()).unwrap();
        let silu_input = array(&probe["silu_input"], device);
        let eager = silu_input
            .mul(&candle_nn::ops::sigmoid(&silu_input).unwrap())
            .unwrap();
        for (wrong, expected) in [(&split_bias, &probe["time1"]), (&eager, &probe["silu"])] {
            assert!(
                delta(wrong, &array(expected, device)) > 0.,
                "rounding control must distinguish source-fused arithmetic"
            );
        }
        let (m, h) = model
            .edit_time(probe["normalized_timestep"].as_f64().unwrap() as f32)
            .unwrap();
        compare_bf16(&m, &probe["modulation"], "complete time modulation");
        compare_bf16(&h, &probe["head"], "complete time head");
    }
}
fn sampler_precision(f: &Value, device: &Device, fp32: bool) {
    const F32_BOUND: f32 = 2e-5;
    let mut oracle = fixture("tiny_edit_v4_sampler_analysis/fp32_sampler.json");
    oracle["cases"].as_array_mut().unwrap().extend(
        fixture("tiny_edit_multi/fp32_sampler.json")["cases"]
            .as_array()
            .unwrap()
            .iter()
            .cloned(),
    );
    let input = &f["inputs"];
    let model = model(f, device, fp32);
    for case in f["cases"].as_array().unwrap() {
        let count = case["reference_count"].as_u64().unwrap() as usize;
        let refs: Vec<_> = input["references"].as_array().unwrap()[..count]
            .iter()
            .map(|v| array(v, device))
            .collect();
        let positive = [masked(&input["positive"], &input["positive_mask"], device)];
        let negative = [masked(&input["negative"], &input["negative_mask"], device)];
        let resolved = resolved();
        let sampling = crate::edit::EditSampling {
            transformer: &model,
            resolved: &resolved,
            positive: &positive,
            negative: &negative,
            references: &refs,
            use_cache: true,
            images_per_prompt: 1,
            nag: None,
            seed: 0,
        };
        crate::edit::SAMPLING_TRACE.with(|t| *t.borrow_mut() = Some(Vec::new()));
        let output = sampling
            .run(
                &array(&input["hidden_states"], device),
                &CancelFlag::new(),
                &mut |_| {},
            )
            .unwrap();
        let trace = crate::edit::SAMPLING_TRACE.with(|t| t.borrow_mut().take().unwrap());
        assert_eq!(trace.len(), 2);
        assert_eq!(output.dtype(), DType::F32);
        if fp32 {
            let expected = oracle["cases"]
                .as_array()
                .unwrap()
                .iter()
                .find(|c| c["reference_count"] == case["reference_count"])
                .unwrap();
            compare(
                &output,
                &expected["correct"]["final"],
                F32_BOUND,
                "strict F32 complete sampler",
            );
            for (actual, step) in trace
                .iter()
                .zip(expected["correct"]["steps"].as_array().unwrap())
            {
                for (a, key) in
                    actual
                        .iter()
                        .zip(["input", "conditional", "unconditional", "output"])
                {
                    assert_eq!(a.dtype(), DType::F32);
                    compare(a, &step[key], F32_BOUND, "strict F32 sampler stage");
                }
            }
            for (name, control) in expected["controls"].as_object().unwrap() {
                assert!(
                    delta(&output, &array(&control["final"], device)) > 100. * F32_BOUND,
                    "undiscriminated sampler control {name}"
                );
            }
        } else {
            let cache = model.prepare_edit_cache(&refs, &CancelFlag::new()).unwrap();
            for (index, source) in case["sampling"]["steps"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
            {
                let sigmas = &case["sampling"]["sigmas"]["values"];
                let time = sigmas[index].as_f64().unwrap() as f32;
                for (context, key) in [
                    (&positive[0], "conditional"),
                    (&negative[0], "unconditional"),
                ] {
                    let prediction = model
                        .forward_edit(
                            &array(&source["input"], device),
                            time,
                            EditConditioning {
                                context,
                                references: &refs,
                                cache: Some(&cache),
                            },
                            &CancelFlag::new(),
                        )
                        .unwrap();
                    assert_eq!(prediction.dtype(), DType::BF16);
                    compare_bf16(&prediction, &source[key], "BF16 prediction at source input");
                }
                let rows: Vec<_> = trace[index]
                    .iter()
                    .map(|a| {
                        assert_eq!(a.dtype(), DType::F32);
                        values(a)
                    })
                    .collect();
                let dt = sigmas[index + 1].as_f64().unwrap() as f32 - time;
                assert!(rows.iter().all(|row| row.len() == rows[0].len()));
                for (((current, conditional), unconditional), output) in
                    rows[0].iter().zip(&rows[1]).zip(&rows[2]).zip(&rows[3])
                {
                    let expected =
                        current + dt * (unconditional + 4. * (conditional - unconditional));
                    assert!(
                        (output - expected).abs() <= 1e-6,
                        "production F32 CFG/Euler composition"
                    );
                }
            }
            eprintln!(
                "BF16 trajectory drift (diagnostic only): {}",
                delta(&output, &array(&case["sampling"]["final"], device))
            );
        }
    }
}
// Successive request discriminators execute actual tiny Transformer/LoRA and sampler math.
// Fresh model + uncached sampling is an independent lifetime baseline, not a new golden.
fn request_local_lifecycle(f: &Value, device: &Device) {
    let mut changed_backbone = f.clone();
    let mut changed_adapter = f.clone();
    for value in changed_backbone["weights"]["final_linear_video.weight"]["values"]
        .as_array_mut()
        .unwrap()
    {
        *value = serde_json::json!(-value.as_f64().unwrap());
    }
    for (name, tensor) in changed_adapter["adapter"].as_object_mut().unwrap() {
        if name.ends_with("lora_B") {
            for value in tensor["values"].as_array_mut().unwrap() {
                *value = serde_json::json!(-value.as_f64().unwrap());
            }
        }
    }
    for fp32 in [false, true] {
        let definitions = [f, &changed_backbone, &changed_adapter];
        let models: Vec<_> = definitions.iter().map(|f| model(f, device, fp32)).collect();
        let input = &f["inputs"];
        let refs: Vec<_> = input["references"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| array(v, device))
            .collect();
        let hidden = array(&input["hidden_states"], device);
        let positive = masked(&input["positive"], &input["positive_mask"], device);
        let negative = masked(&input["negative"], &input["negative_mask"], device);
        let mut baseline = None;
        // Return to A after each changed count/order/content/duplicate/model/adapter/context,
        // geometry/noise/CFG request. Both BF16 production boundaries and represented F32.
        for case in [
            0, 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0, 7, 0, 8, 0, 9, 0, 10, 0, 11, 0, 12, 0,
        ] {
            let model_index = match case {
                6 => 1,
                7 => 2,
                _ => 0,
            };
            let mut references = refs.clone();
            match case {
                1 => references.truncate(1),
                2 => references.truncate(2),
                3 => references.truncate(3),
                4 => references.reverse(),
                5 => references[2] = references[0].clone(),
                8 => references[1] = (&references[1] * -1.).unwrap(),
                _ => (),
            }
            let noise = if case == 9 {
                hidden.narrow(3, 0, 2).unwrap()
            } else if case == 10 {
                (&hidden + 0.25).unwrap()
            } else {
                hidden.clone()
            };
            let positive = [if case == 11 {
                negative.clone()
            } else {
                positive.clone()
            }];
            let negative = [if case == 11 {
                array(&input["negative"], device)
            } else {
                negative.clone()
            }];
            let mut resolved = resolved();
            if case == 12 {
                resolved.guidance = 1.;
            }
            let fresh = model(definitions[model_index], device, fp32);
            let sample = |transformer,
                          use_cache,
                          cancel: &CancelFlag,
                          progress: &mut dyn FnMut(Progress)| {
                crate::edit::EditSampling {
                    transformer,
                    resolved: &resolved,
                    positive: &positive,
                    negative: &negative,
                    references: &references,
                    use_cache,
                    images_per_prompt: 1,
                    nag: None,
                    seed: 0,
                }
                .run(&noise, cancel, progress)
            };
            let actual =
                sample(&models[model_index], true, &CancelFlag::new(), &mut |_| {}).unwrap();
            let expected = sample(&fresh, false, &CancelFlag::new(), &mut |_| {}).unwrap();
            assert_eq!(
                values(&actual),
                values(&expected),
                "fresh uncached baseline case={case} fp32={fp32}"
            );
            if case == 0 {
                if let Some(original) = &baseline {
                    assert_eq!(values(&actual), values(original));
                } else {
                    baseline = Some(actual.clone());
                }
            } else if case != 9 {
                assert!(
                    delta(&actual, baseline.as_ref().unwrap()) > 2e-3,
                    "changed request must change real numerical output: case={case} fp32={fp32}"
                );
            }
            let cancel = CancelFlag::new();
            assert!(matches!(
                sample(&models[model_index], true, &cancel, &mut |p| {
                    if matches!(p, Progress::Step { .. }) {
                        cancel.cancel();
                    }
                }),
                Err(CandleError::Canceled)
            ));
            // Fail inside the actual network after preparing K/V, then enter another run.
            let bad_context = [positive[0].narrow(2, 0, 11).unwrap()];
            assert!(crate::edit::EditSampling {
                transformer: &models[model_index],
                resolved: &resolved,
                positive: &bad_context,
                negative: &negative,
                references: &references,
                use_cache: true,
                images_per_prompt: 1,
                nag: None,
                seed: 0,
            }
            .run(&noise, &CancelFlag::new(), &mut |_| {})
            .is_err());
            let recovered =
                sample(&models[model_index], true, &CancelFlag::new(), &mut |_| {}).unwrap();
            assert_eq!(
                values(&recovered),
                values(&expected),
                "cancel/error reentry case={case}"
            );
        }
        eprintln!("request-local lifecycle fp32={fp32}: 25 changed/reentry requests, each cached/fresh-uncached/cancel/network-error/recovered; 4 reference counts");
        let resolved = resolved();
        let positive_batch = [positive.clone()];
        let negative_batch = [negative.clone()];
        crate::verify_numerical_renderer_transitions(
            device,
            |mode| {
                let definition = if mode == MossImageAcceleration::Off {
                    f
                } else {
                    &changed_backbone
                };
                let dtype = if mode == MossImageAcceleration::Off {
                    DType::BF16
                } else {
                    DType::F32
                };
                let weights = Weights::from_map(
                    definition["weights"]
                        .as_object()
                        .unwrap()
                        .iter()
                        .map(|(name, value)| {
                            (name.clone(), array(value, device).to_dtype(dtype).unwrap())
                        })
                        .collect(),
                );
                Transformer::load(&weights, models[0].g, None).unwrap()
            },
            |model| {
                values(
                    &model
                        .forward(
                            &hidden,
                            0.73,
                            &positive,
                            &vec![1; positive.dim(1).unwrap()],
                            &[],
                            &CancelFlag::new(),
                        )
                        .unwrap(),
                )
            },
            || {
                values(
                    &crate::edit::EditSampling {
                        transformer: &models[0],
                        resolved: &resolved,
                        positive: &positive_batch,
                        negative: &negative_batch,
                        references: &refs,
                        use_cache: true,
                        images_per_prompt: 1,
                        nag: None,
                        seed: 0,
                    }
                    .run(&hidden, &CancelFlag::new(), &mut |_| {})
                    .unwrap(),
                )
            },
        );
    }
}

fn run(device: &Device) {
    let f = multi_fixture();
    let model = model(&f, device, false);
    let probe = &f["projection_probe"];
    let projection = model.layers[0]
        .q
        .forward(&array(&probe["input"], device))
        .unwrap();
    compare(&projection, &probe["expected"], 0., "BF16 edit projection");
    for wrong in ["wrong_fp32_residual", "wrong_merged_bf16"] {
        assert!(
            delta(&projection, &array(&probe[wrong], device)) > 0.001,
            "indistinguishable adapter policy {wrong}"
        );
    }
    time_probes(&model, &f, device);
    let old = fixture("tiny_edit_v1_time_probe/fixture.json");
    let weights = Weights::from_map(
        old["weights"]
            .as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), array(v, device)))
            .collect(),
    );
    let mut original = Transformer::load(&weights, model.g, None).unwrap();
    original.enable_edit_precision();
    time_probes(&original, &old, device);
    let input = &f["inputs"];
    let hidden = array(&input["hidden_states"], device);
    let positive = masked(&input["positive"], &input["positive_mask"], device);
    let negative = masked(&input["negative"], &input["negative_mask"], device);
    let references: Vec<_> = input["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| array(v, device))
        .collect();
    let time = input["normalized_timestep"].as_f64().unwrap() as f32;
    let cancel = CancelFlag::new();
    for case in f["cases"].as_array().unwrap() {
        let refs = &references[..case["reference_count"].as_u64().unwrap() as usize];
        let (tokens, rope) = model.edit_reference_inputs(refs).unwrap();
        compare(&tokens, &case["reference_tokens"], 0., "reference tokens");
        compare(&rope, &case["reference_rope"], 0., "reference coordinates");
        compare_bf16(
            &model.edit_time(0.).unwrap().0,
            &case["reference_modulation"],
            "reference t0",
        );
        compare_bf16(
            &model.edit_time(time).unwrap().0,
            &case["body_modulation"],
            "body time",
        );
        let cache = model.prepare_edit_cache(refs, &cancel).unwrap();
        assert_eq!(
            cache.keys_values.len(),
            case["reference_kv"].as_array().unwrap().len()
        );
        for ((key, value), expected) in cache
            .keys_values
            .iter()
            .zip(case["reference_kv"].as_array().unwrap())
        {
            compare_bf16(key, &expected["key"], "reference cache key");
            compare_bf16(value, &expected["value"], "reference cache value");
        }
        let predict = |context, cache| {
            model
                .forward_edit(
                    &hidden,
                    time,
                    EditConditioning {
                        context,
                        references: refs,
                        cache,
                    },
                    &cancel,
                )
                .unwrap()
        };
        let cached = predict(&positive, Some(&cache));
        let uncached = predict(&positive, None);
        compare_bf16(&cached, &case["cached"], "cached prediction");
        compare_bf16(&uncached, &case["uncached"], "uncached prediction");
        assert_eq!(values(&cached), values(&uncached));
        compare_bf16(
            &predict(&negative, Some(&cache)),
            &case["negative_cached"],
            "negative context",
        );
        for (name, control) in case["controls"].as_object().unwrap() {
            if refs.len() == 2 && name == "reversed_reference_order" {
                // Source itself has only .0923 separation at a .1948 three-bound margin.
                // Preserve the BF16 bound; order is gated by exact RoPE + strict F32
                // trajectory/mutant checks. Also execute and retain real BF16 reversal.
                let reversed: Vec<_> = refs.iter().rev().cloned().collect();
                let output = model
                    .forward_edit(
                        &hidden,
                        time,
                        EditConditioning {
                            context: &positive,
                            references: &reversed,
                            cache: None,
                        },
                        &cancel,
                    )
                    .unwrap();
                compare_bf16(
                    &output,
                    &control["output"],
                    "two-reference reversed BF16 prediction",
                );
                let difference = delta(&cached, &output);
                eprintln!(
                    "two-reference BF16 order diagnostic: native={difference}, source={}",
                    control["max_abs_difference"]
                );
                assert!(difference > 0., "actual BF16 graph must retain order");
                continue;
            }
            assert!(
                delta(&cached, &array(&control["output"], device))
                    > 3. * bf16_bound(&case["cached"]),
                "undiscriminated graph control {name}"
            );
        }
        let resolved = resolved();
        let positive = [positive.clone()];
        let negative = [negative.clone()];
        let sampling = crate::edit::EditSampling {
            transformer: &model,
            resolved: &resolved,
            positive: &positive,
            negative: &negative,
            references: refs,
            use_cache: true,
            images_per_prompt: 1,
            nag: None,
            seed: 0,
        };
        let mut steps = Vec::new();
        let sampled = sampling
            .run(&hidden, &CancelFlag::new(), &mut |p| {
                if let Progress::Step { current, total } = p {
                    steps.push((current, total));
                }
            })
            .unwrap();
        assert_eq!(steps, [(1, 2), (2, 2)]);
        let stop = CancelFlag::new();
        assert!(matches!(
            sampling.run(
                &hidden,
                &stop,
                &mut |p| if matches!(p, Progress::Step { .. }) {
                    stop.cancel();
                }
            ),
            Err(CandleError::Canceled)
        ));
        let reentry = sampling
            .run(&hidden, &CancelFlag::new(), &mut |_| {})
            .unwrap();
        assert_eq!(values(&sampled), values(&reentry));

        let mut pag_zero_req = request();
        pag_zero_req.features.pag = Some(candle_gen::gen_core::pag::PagConfig {
            scale: 0.0,
            layers: Some(vec![0]),
            ..Default::default()
        });
        let pag_zero_resolved = MossImageResolved::resolve(
            MossImageVariant::Sft,
            &edit_request(&pag_zero_req).unwrap(),
        )
        .unwrap();
        assert!(pag_zero_resolved.pag.is_none());
        let pag_zero_sampled = crate::edit::EditSampling {
            resolved: &pag_zero_resolved,
            ..sampling
        }
        .run(&hidden, &CancelFlag::new(), &mut |_| {})
        .unwrap();
        assert_eq!(values(&sampled), values(&pag_zero_sampled));

        for guidance in [1.0, 4.0] {
            let mut pag_req = request();
            pag_req.guidance = Some(guidance);
            pag_req.features.pag = Some(candle_gen::gen_core::pag::PagConfig {
                scale: 2.0,
                layers: Some(vec![0]),
                ..Default::default()
            });
            let pag_resolved =
                MossImageResolved::resolve(MossImageVariant::Sft, &edit_request(&pag_req).unwrap())
                    .unwrap();
            let pag_cached = crate::edit::EditSampling {
                resolved: &pag_resolved,
                use_cache: true,
                ..sampling
            }
            .run(&hidden, &CancelFlag::new(), &mut |_| {})
            .unwrap();
            let pag_uncached = crate::edit::EditSampling {
                resolved: &pag_resolved,
                use_cache: false,
                ..sampling
            }
            .run(&hidden, &CancelFlag::new(), &mut |_| {})
            .unwrap();
            assert_eq!(pag_cached.dims(), sampled.dims());
            assert_eq!(values(&pag_cached), values(&pag_uncached));
            if guidance == 4.0 {
                assert_ne!(values(&pag_cached), values(&sampled));
            }
        }
    }
    {
        // Custom FP32 LoRA residuals on a BF16 edit model must compose cleanly with PAG.
        let mut custom_model = self::model(&f, device, false);
        let down = Tensor::from_vec(vec![0.05f32; 2 * 16], (2, 16), device).unwrap();
        let up = Tensor::from_vec(vec![0.05f32; 16 * 2], (16, 2), device).unwrap();
        for target in ["layers.0.proj.q", "layers.0.proj.o"] {
            custom_model
                .push_residual(
                    target,
                    crate::adapters::Residual::Lora {
                        down: down.clone(),
                        up: up.clone(),
                        scale: 0.5,
                    },
                )
                .unwrap();
        }
        let custom_cache = custom_model
            .prepare_edit_cache(&references, &cancel)
            .unwrap();
        let custom_out = custom_model
            .forward_edit_with_pag(
                &hidden,
                time,
                EditConditioning {
                    context: &positive,
                    references: &references,
                    cache: Some(&custom_cache),
                },
                &[],
                &[0],
                &cancel,
            )
            .unwrap();
        assert_eq!(custom_out.dims(), hidden.dims());
    }
    sampler_precision(&f, device, false);
    request_local_lifecycle(&f, device);
    cancel.cancel();
    assert!(matches!(
        model.prepare_edit_cache(&references, &cancel),
        Err(CandleError::Canceled)
    ));
}
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn frozen_edit_oracle_cpu() {
    run(&Device::Cpu);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::frozen_edit_oracle_cpu");
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn frozen_edit_oracle_cuda() {
    // Do not mutate process-global precision flags shared by other GPU tests.
    assert!(!candle_gen::candle_core::cuda_backend::gemm_reduced_precision_f32());
    assert!(!candle_gen::candle_core::cuda_backend::gemm_reduced_precision_bf16());
    let device = Device::new_cuda(0).expect("admitted CUDA lane logical device 0");
    crate::tests::ordinary_author_time_silu(&device);
    run(&device);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::frozen_edit_oracle_cuda");
}

#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn frozen_edit_strict_f32_sampler_cpu() {
    sampler_precision(&multi_fixture(), &Device::Cpu, true);
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::frozen_edit_strict_f32_sampler_cpu");
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn frozen_edit_strict_f32_sampler_cuda() {
    // A strict FP32 oracle: the fused kernel rounds its operands to BF16.
    let _flash = FlashToggle::set(false);
    assert!(!candle_gen::candle_core::cuda_backend::gemm_reduced_precision_f32());
    assert!(!candle_gen::candle_core::cuda_backend::gemm_reduced_precision_bf16());
    sampler_precision(
        &multi_fixture(),
        &Device::new_cuda(0).expect("admitted CUDA lane logical device 0"),
        true,
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::frozen_edit_strict_f32_sampler_cuda");
}

/// NAG through the tiny MOSS DiT (checked-in synthetic weights), text-to-image and edit. A negative
/// caption equal to the positive one reproduces the ordinary forward, which needs the edit
/// reference keys to reach the negative branch exactly as the positive one; a different negative,
/// shorter or longer, moves the output; inactive settings never reach attention.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn nag_guides_video_rows_and_shares_references_with_both_branches() {
    let device = Device::Cpu;
    let f = multi_fixture();
    let model = model(&f, &device, true);
    let input = &f["inputs"];
    let hidden = array(&input["hidden_states"], &device)
        .to_dtype(DType::F32)
        .unwrap();
    let positive = masked(&input["positive"], &input["positive_mask"], &device)
        .to_dtype(DType::F32)
        .unwrap();
    let shorter = masked(&input["negative"], &input["negative_mask"], &device)
        .to_dtype(DType::F32)
        .unwrap();
    let longer = Tensor::cat(&[&shorter, &shorter], 1).unwrap();
    let references: Vec<_> = input["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| array(v, &device).to_dtype(DType::F32).unwrap())
        .collect();
    let cancel = CancelFlag::new();
    let config = candle_gen::gen_core::NagConfig {
        negative_prompt: "blurry".into(),
        phi: 4.0,
        tau: 2.5,
        alpha: 0.25,
    };
    let off = candle_gen::gen_core::NagConfig {
        phi: 0.0,
        ..config.clone()
    };
    let cache = model.prepare_edit_cache(&references, &cancel).unwrap();
    let edit = |cached: bool| crate::transformer::EditConditioning {
        context: &positive,
        references: &references,
        cache: cached.then_some(&cache),
    };
    for mode in ["t2i", "edit", "edit-cached"] {
        let forward = |negative: Option<(&Tensor, &candle_gen::gen_core::NagConfig)>| match (
            mode, negative,
        ) {
            ("t2i", None) => model.forward(
                &hidden,
                500.0,
                &positive,
                &vec![1; positive.dim(1)?],
                &[],
                &cancel,
            ),
            ("t2i", Some((n, c))) => model.forward_nag(
                &hidden,
                500.0,
                &positive,
                crate::transformer::NagText {
                    negative: n,
                    config: c,
                },
                &cancel,
            ),
            (_, None) => model.forward_edit(&hidden, 0.73, edit(mode == "edit-cached"), &cancel),
            (_, Some((n, c))) => model.forward_edit_nag(
                &hidden,
                0.73,
                edit(mode == "edit-cached"),
                crate::transformer::NagText {
                    negative: n,
                    config: c,
                },
                &cancel,
            ),
        };
        let ordinary = forward(None).unwrap();
        let mirrored = forward(Some((&positive, &config))).unwrap();
        assert_eq!(mirrored.dims(), ordinary.dims());
        let d = delta(&mirrored, &ordinary);
        assert!(d < 1e-4, "{mode}: mirrored negative moved output by {d}");
        for negative in [&shorter, &longer] {
            let guided = forward(Some((negative, &config))).unwrap();
            assert!(values(&guided).iter().all(|v| v.is_finite()));
            let moved = delta(&guided, &ordinary);
            assert!(
                moved > 1e3 * d.max(f32::EPSILON),
                "{mode}: NAG moved the output by only {moved}"
            );
        }
        assert!(
            forward(Some((&shorter, &off))).is_err(),
            "{mode}: inactive NAG reached attention"
        );
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::nag_guides_video_rows_and_shares_references_with_both_branches"
    );
}

/// The private MOSS edit-body PAG split this crate carried before SW-F405, kept verbatim as the
/// oracle of the shared [`AttnPerturbation::PagSpan`] route that replaced it.
fn retired_edit_body_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    reference: &(Tensor, Tensor),
    text: usize,
    perturb_video: bool,
    nag: Option<AttnNag<'_>>,
) -> Result<Tensor> {
    let seq_len = v.dim(2)?;
    if text > seq_len {
        return Err(CandleError::Msg(
            "MOSS edit body text length exceeds sequence length".into(),
        ));
    }
    let video_len = seq_len - text;
    let insert = |body: &Tensor, ref_part: &Tensor| -> Result<Tensor> {
        Ok(Tensor::cat(
            &[
                &body.narrow(2, 0, text)?,
                ref_part,
                &body.narrow(2, text, body.dim(2)? - text)?,
            ],
            2,
        )?)
    };
    let k_all = insert(k, &reference.0)?;
    let v_all = insert(v, &reference.1)?;
    if let Some(nag) = nag {
        return nag_heads_attention(q, &k_all, &v_all, nag);
    }
    if !perturb_video {
        return attention(q, &k_all, &v_all);
    }
    let v_video = v.narrow(2, text, video_len)?;
    if text == 0 {
        return Ok(v_video.contiguous()?);
    }
    let q_text = q.narrow(2, 0, text)?;
    let attn_text = attention(&q_text, &k_all, &v_all)?;
    Ok(Tensor::cat(&[&attn_text, &v_video], 2)?)
}

/// Edit body queries `[text, video]` over `[text, reference, video]` keys: the shared span (value
/// rows past the key-only reference rows) is bit-identical to the retired private split, perturbed
/// or not, for every text length including none and all, in BF16 and F32.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn shared_pag_span_is_bit_identical_to_the_retired_private_edit_split() {
    const HEADS: usize = 3;
    const WIDTH: usize = 8;
    const SEQ: usize = 7;
    let bits = |x: &Tensor| -> Vec<u32> {
        x.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    };
    for dtype in [DType::BF16, DType::F32] {
        let make = |seq: usize, offset: usize| {
            let values: Vec<f32> = (0..2 * HEADS * seq * WIDTH)
                .map(|i| (((i * 11 + offset) % 31) as f32 - 15.) / 16.)
                .collect();
            Tensor::from_vec(values, (2, HEADS, seq, WIDTH), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let (q, k, v) = (make(SEQ, 1), make(SEQ, 5), make(SEQ, 9));
        let reference = (make(5, 13), make(5, 17));
        for text in [0, 3, SEQ] {
            for perturb in [false, true] {
                let retired =
                    retired_edit_body_attention(&q, &k, &v, &reference, text, perturb, None)
                        .unwrap();
                let shared = __model_proof_output!(edit_body_attention(
                    &q, &k, &v, &reference, text, perturb, None
                ))
                .unwrap();
                let case = format!("{dtype:?} text {text} perturb {perturb}");
                assert_eq!(retired.dims(), shared.dims(), "{case}");
                assert_eq!(retired.dtype(), shared.dtype(), "{case}");
                assert_eq!(bits(&retired), bits(&shared), "{case}");
            }
        }
        assert!(edit_body_attention(&q, &k, &v, &reference, SEQ + 1, true, None).is_err());
    }

    #[cfg(feature = "model-inference-proof")]
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::shared_pag_span_is_bit_identical_to_the_retired_private_edit_split"
    );
}

/// Every flow control the text-to-image sampler offers runs on the edit sampler too: skip-layer
/// guidance, unconditional skipped layers, the stochastic and few-step samplers and the curated
/// schedulers each change the edit, finite and identical with and without the reference K/V cache.
/// The edit adapter stacks on a distillation LoRA in its own slot instead of being refused.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn edit_sampler_runs_every_flow_control_and_stacks_on_a_distillation_lora() {
    let device = &Device::Cpu;
    let f = multi_fixture();
    let model = model(&f, device, false);
    let input = &f["inputs"];
    let hidden = array(&input["hidden_states"], device);
    let positive = [masked(&input["positive"], &input["positive_mask"], device)];
    let negative = [masked(&input["negative"], &input["negative_mask"], device)];
    let references: Vec<_> = input["references"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| array(v, device))
        .collect();
    let default = resolved();
    let sampling = crate::edit::EditSampling {
        transformer: &model,
        resolved: &default,
        positive: &positive,
        negative: &negative,
        references: &references,
        use_cache: true,
        images_per_prompt: 1,
        nag: None,
        seed: 7,
    };
    let baseline = values(
        &sampling
            .run(&hidden, &CancelFlag::new(), &mut |_| {})
            .unwrap(),
    );
    let resolve = |adjust: &dyn Fn(&mut GenerationRequest)| {
        let mut req = request();
        adjust(&mut req);
        MossImageResolved::resolve(MossImageVariant::Sft, &edit_request(&req).unwrap()).unwrap()
    };
    let cases = [
        (
            "skip-layer guidance",
            resolve(&|req| {
                options(req).slg = Some(MossSkipLayerGuidance {
                    layers: vec![1],
                    scale: 2.0,
                    start: 0.0,
                    stop: 1.0,
                })
            }),
        ),
        (
            "unconditional skipped layers",
            resolve(&|req| options(req).uncond_skip_layers = Some(vec![0])),
        ),
        (
            "unconditional skipped layers inside their own window",
            resolve(&|req| {
                let options = options(req);
                options.uncond_skip_layers = Some(vec![0]);
                options.uncond_skip_start = Some(0.0);
                options.uncond_skip_stop = Some(0.5);
            }),
        ),
        (
            "er_sde on the simple scheduler",
            resolve(&|req| {
                req.sampler = Some("er_sde".into());
                req.scheduler = Some("simple".into());
            }),
        ),
        (
            "lcm on the beta scheduler",
            resolve(&|req| {
                req.sampler = Some("lcm".into());
                req.scheduler = Some("beta".into());
            }),
        ),
        (
            "Euler on the simple scheduler",
            resolve(&|req| req.scheduler = Some("simple".into())),
        ),
    ];
    let mut outputs = Vec::new();
    for (label, resolved) in &cases {
        let cached = crate::edit::EditSampling {
            resolved,
            ..sampling
        }
        .run(&hidden, &CancelFlag::new(), &mut |_| {})
        .unwrap();
        let uncached = crate::edit::EditSampling {
            resolved,
            use_cache: false,
            ..sampling
        }
        .run(&hidden, &CancelFlag::new(), &mut |_| {})
        .unwrap();
        let cached = values(&cached);
        assert!(cached.iter().all(|v| v.is_finite()), "{label}: finite");
        assert_eq!(cached, values(&uncached), "{label}: cache parity");
        assert_ne!(cached, baseline, "{label}: the control reached the edit");
        outputs.push(cached);
    }
    // The window narrows the unconditional skip to the first half instead of every step.
    assert_ne!(
        outputs[1], outputs[2],
        "the unconditional skip window reached the edit"
    );

    // A distillation LoRA already in the projections' low-rank slot stays there under the edit.
    let stacked = model_with(&f, device, false, |transformer| {
        for block in &mut transformer.layers {
            for p in [
                &mut block.q,
                &mut block.k,
                &mut block.v,
                &mut block.o,
                &mut block.up_gate,
                &mut block.down,
            ] {
                let (output, input) = p.base.weight_dims().unwrap();
                p.low_rank = Some(LowRank {
                    down: Tensor::full(0.05f32, (2, input), device).unwrap(),
                    up: Tensor::full(0.05f32, (output, 2), device).unwrap(),
                    scale: 1.0,
                });
            }
        }
    });
    assert!(stacked.layers.iter().all(|block| {
        [
            &block.q,
            &block.k,
            &block.v,
            &block.o,
            &block.up_gate,
            &block.down,
        ]
        .iter()
        .all(|p| p.low_rank.is_some() && p.edit_low_rank.is_some())
    }));
    let stacked_out = values(
        &crate::edit::EditSampling {
            transformer: &stacked,
            ..sampling
        }
        .run(&hidden, &CancelFlag::new(), &mut |_| {})
        .unwrap(),
    );
    assert!(stacked_out.iter().all(|v| v.is_finite()));
    assert_ne!(
        stacked_out, baseline,
        "the distillation LoRA reached the edit"
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::edit::tests::edit_sampler_runs_every_flow_control_and_stacks_on_a_distillation_lora");
}
fn options(req: &mut GenerationRequest) -> &mut MossImageOptions {
    req.extensions
        .moss_image_mut()
        .options
        .get_or_insert_with(Default::default)
}

/// SW-7692: the materialized fallback runs in query blocks, and says what one call would.
#[test]
fn blocked_fallback_matches_the_whole_call() {
    let device = Device::Cpu;
    for dtype in [DType::BF16, DType::F32] {
        let heads = |rows: usize| {
            Tensor::randn(0f32, 1., (1, 2, rows, 8), &device)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
        };
        let (q, k, v) = (heads(7), heads(11), heads(11));
        let values = |t: Tensor| {
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let whole = values(AttentionOp::attend_bhsd_bf16_rounded(&q, &k, &v).unwrap());
        // 2 heads x 11 keys: one row, then three rows (7 = 3 + 3 + 1) per block.
        for budget in [1, 66] {
            let blocked = with_attention_budget(Some(budget), || attention(&q, &k, &v)).unwrap();
            assert_eq!(blocked.dims(), q.dims());
            for (a, b) in values(blocked).iter().zip(&whole) {
                assert!(
                    (a - b).abs() <= 1e-2,
                    "{dtype:?} budget {budget}: {a} vs {b}"
                );
            }
        }
    }
}
