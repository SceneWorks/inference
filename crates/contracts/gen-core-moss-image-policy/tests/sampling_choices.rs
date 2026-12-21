use gen_core_moss_image_policy::*;

#[test]
fn every_checkpoint_accepts_the_curated_pairs_and_retains_defaults() {
    let default =
        MossImageResolved::resolve(MossImageVariant::Sft, &MossPolicyRequest::default()).unwrap();
    assert_eq!(
        (default.steps, default.guidance, default.shift),
        (50, 3.0, 5.0)
    );
    assert!(default.sampler.is_none() && default.scheduler.is_none());
    for sampler in MOSS_SAMPLERS {
        for scheduler in MOSS_SCHEDULERS {
            let request = MossPolicyRequest {
                sampler: Some((*sampler).into()),
                scheduler: Some((*scheduler).into()),
                ..Default::default()
            };
            let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
            let encoded = serde_json::to_string(&resolved).unwrap();
            assert_eq!(
                serde_json::from_str::<MossImageResolved>(&encoded).unwrap(),
                resolved
            );
            assert!(MossImageResolved::resolve(MossImageVariant::Base, &request).is_ok());
            // Edit samples the same flow schedule: every pair is offered there too.
            let edit = apply_edit_defaults(&request).unwrap();
            assert_eq!(
                (edit.sampler.as_deref(), edit.scheduler.as_deref()),
                (Some(*sampler), Some(*scheduler))
            );
            assert!(MossImageResolved::resolve(MossImageVariant::Base, &edit).is_ok());
        }
    }
    for scheduler in ["karras", "exponential", "unknown"] {
        assert!(MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                scheduler: Some(scheduler.into()),
                ..Default::default()
            }
        )
        .is_err());
    }
}

#[test]
fn turbo4_defaults_to_euler_cfg_one_and_accepts_experimental_sampling_choices() {
    for (acceleration, wire) in [
        (MossImageAcceleration::Turbo4Bf16, "turbo4_bf16"),
        (MossImageAcceleration::Turbo4Fp32, "turbo4_fp32"),
    ] {
        assert_eq!(serde_json::to_value(acceleration).unwrap(), wire);
        turbo4_contract(acceleration);
    }
}

fn turbo4_contract(acceleration: MossImageAcceleration) {
    let request = MossPolicyRequest {
        moss_image: Some(MossImageOptions {
            acceleration,
            ..Default::default()
        }),
        ..Default::default()
    };
    let resolved = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
    assert_eq!((resolved.steps, resolved.guidance), (4, 1.0));
    // Layer 22 is the default everywhere; at CFG 1 there is no unconditional pass to skip it from.
    assert_eq!(resolved.uncond_skip_layers, [22]);
    assert!(MossImageResolved::resolve(MossImageVariant::Base, &request).is_err());
    let encoded = serde_json::to_string(&resolved).unwrap();
    assert_eq!(
        serde_json::from_str::<MossImageResolved>(&encoded).unwrap(),
        resolved
    );
    for step in [4, 6, 8] {
        assert!(MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                steps: Some(step),
                ..request.clone()
            }
        )
        .is_ok());
    }
    for sampler in MOSS_SAMPLERS {
        for scheduler in MOSS_SCHEDULERS {
            let resolved = MossImageResolved::resolve(
                MossImageVariant::Sft,
                &MossPolicyRequest {
                    sampler: Some((*sampler).into()),
                    scheduler: Some((*scheduler).into()),
                    ..request.clone()
                },
            )
            .unwrap();
            let encoded = serde_json::to_string(&resolved).unwrap();
            assert_eq!(
                serde_json::from_str::<MossImageResolved>(&encoded).unwrap(),
                resolved
            );
        }
    }
    for scheduler in ["karras", "exponential", "unknown"] {
        assert!(MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                scheduler: Some(scheduler.into()),
                ..request.clone()
            }
        )
        .is_err());
    }
    accepts_experiments(MossImageVariant::Sft, &request);
}

/// The 4-step, 8-step and DMD2 LoRAs run the ordinary flow sampler. Their published CFG 1, shift
/// and step count are defaults only: CFG with a negative prompt, SLG, skipped layers, another shift,
/// training shift or step count all resolve as asked and replay through `validate`.
fn accepts_experiments(variant: MossImageVariant, request: &MossPolicyRequest) {
    let slg = MossSkipLayerGuidance {
        layers: vec![7, 8, 9],
        scale: 2.0,
        start: 0.01,
        stop: 0.5,
    };
    let mut options = request.moss_image.clone().unwrap();
    options.slg = Some(slg.clone());
    options.uncond_skip_layers = Some(vec![22]);
    options.uncond_skip_start = Some(0.0);
    options.uncond_skip_stop = Some(0.5);
    options.training_shift = Some(2.0);
    for steps in [1, 12, 30] {
        let resolved = MossImageResolved::resolve(
            variant,
            &MossPolicyRequest {
                steps: Some(steps),
                guidance: Some(4.0),
                scheduler_shift: Some(3.0),
                negative_prompt: Some("blurry".into()),
                moss_image: Some(options.clone()),
                ..request.clone()
            },
        )
        .unwrap();
        assert_eq!(
            (
                resolved.steps,
                resolved.guidance,
                resolved.shift,
                resolved.training_shift
            ),
            (steps, 4.0, 3.0, 2.0)
        );
        assert_eq!(resolved.slg.as_ref(), Some(&slg));
        assert_eq!(resolved.uncond_skip_layers, vec![22]);
        assert_eq!(resolved.uncond_skip_window, Some((0.0, 0.5)));
        resolved.validate().unwrap();
        assert_eq!(
            serde_json::from_str::<MossImageResolved>(&serde_json::to_string(&resolved).unwrap())
                .unwrap(),
            resolved
        );
    }
}

#[test]
fn eight_step_flow_choices_roundtrip_without_changing_legacy_dmd() {
    for mode in [
        MossImageAcceleration::Turbo8Bf16,
        MossImageAcceleration::Turbo8Fp32,
    ] {
        let request = MossPolicyRequest {
            moss_image: Some(MossImageOptions {
                acceleration: mode,
                ..Default::default()
            }),
            ..Default::default()
        };
        let native = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        assert_eq!((native.steps, native.guidance), (8, 1.0));
        assert_eq!(native.uncond_skip_layers, [22]);
        let base = MossImageResolved::resolve(MossImageVariant::Base, &request).unwrap();
        assert_eq!((base.steps, base.guidance, base.shift), (8, 1.0, 5.0));
        for sampler in MOSS_SAMPLERS {
            for scheduler in MOSS_SCHEDULERS {
                let resolved = MossImageResolved::resolve(
                    MossImageVariant::Sft,
                    &MossPolicyRequest {
                        sampler: Some((*sampler).into()),
                        scheduler: Some((*scheduler).into()),
                        ..request.clone()
                    },
                )
                .unwrap();
                assert_eq!(
                    serde_json::from_str::<MossImageResolved>(
                        &serde_json::to_string(&resolved).unwrap()
                    )
                    .unwrap(),
                    resolved
                );
                resolved.validate().unwrap();
            }
        }
        for scheduler in ["karras", "exponential", "unknown"] {
            assert!(MossImageResolved::resolve(
                MossImageVariant::Sft,
                &MossPolicyRequest {
                    scheduler: Some(scheduler.into()),
                    ..request.clone()
                }
            )
            .is_err());
        }
        accepts_experiments(MossImageVariant::Sft, &request);
        accepts_experiments(MossImageVariant::Base, &request);
    }
    for precision in [MossDmdPrecision::UnmergedBf16, MossDmdPrecision::FullFp32] {
        let request = MossPolicyRequest {
            moss_image: Some(MossImageOptions {
                acceleration: MossImageAcceleration::Dmd(precision),
                ..Default::default()
            }),
            ..Default::default()
        };
        let legacy = MossImageResolved::resolve(MossImageVariant::Sft, &request).unwrap();
        assert_eq!((legacy.steps, legacy.guidance), (8, 0.0));
        assert!(MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                sampler: Some("euler".into()),
                ..request
            }
        )
        .is_err());
    }
}

/// The recommended pair for Base fine-tunes such as MOSS Serenity, ordinary and eight-step.
#[test]
fn base_accepts_euler_with_the_simple_scheduler() {
    for acceleration in [
        MossImageAcceleration::Off,
        MossImageAcceleration::Turbo8Bf16,
        MossImageAcceleration::Dmd2Bf16,
    ] {
        let resolved = MossImageResolved::resolve(
            MossImageVariant::Base,
            &MossPolicyRequest {
                sampler: Some("euler".into()),
                scheduler: Some("simple".into()),
                moss_image: Some(MossImageOptions {
                    acceleration,
                    ..Default::default()
                }),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(resolved.scheduler.as_deref(), Some("simple"));
        resolved.validate().unwrap();
    }
}

#[test]
fn dmd2_runs_on_both_checkpoints_with_its_own_defaults() {
    assert_eq!(
        serde_json::to_value(MossImageAcceleration::Dmd2Bf16).unwrap(),
        "dmd2_bf16"
    );
    let request = MossPolicyRequest {
        moss_image: Some(MossImageOptions {
            acceleration: MossImageAcceleration::Dmd2Bf16,
            ..Default::default()
        }),
        ..Default::default()
    };
    for variant in [MossImageVariant::Base, MossImageVariant::Sft] {
        let native = MossImageResolved::resolve(variant, &request).unwrap();
        assert_eq!(
            (native.steps, native.guidance, native.shift),
            (8, 1.0, MOSS_DMD2_SHIFT)
        );
        assert_eq!(native.sampler.as_deref(), Some(MOSS_DMD2_SAMPLER));
        assert!(native.scheduler.is_none());
        assert_eq!(native.uncond_skip_layers, [22]);
        for sampler in MOSS_SAMPLERS {
            for scheduler in MOSS_SCHEDULERS {
                let resolved = MossImageResolved::resolve(
                    variant,
                    &MossPolicyRequest {
                        sampler: Some((*sampler).into()),
                        scheduler: Some((*scheduler).into()),
                        ..request.clone()
                    },
                )
                .unwrap();
                assert_eq!(resolved.sampler.as_deref(), Some(*sampler));
                assert_eq!(resolved.scheduler.as_deref(), Some(*scheduler));
                assert_eq!(
                    serde_json::from_str::<MossImageResolved>(
                        &serde_json::to_string(&resolved).unwrap()
                    )
                    .unwrap(),
                    resolved
                );
            }
        }
        accepts_experiments(variant, &request);
    }
}

#[test]
fn edit_runs_every_flow_acceleration_with_its_own_defaults_and_every_control() {
    for (acceleration, variant, steps, shift, sampler) in [
        (
            MossImageAcceleration::Turbo4Bf16,
            MossImageVariant::Sft,
            4,
            5.0,
            None,
        ),
        (
            MossImageAcceleration::Turbo4Fp32,
            MossImageVariant::Sft,
            4,
            5.0,
            None,
        ),
        (
            MossImageAcceleration::Turbo8Bf16,
            MossImageVariant::Base,
            8,
            5.0,
            None,
        ),
        (
            MossImageAcceleration::Turbo8Fp32,
            MossImageVariant::Sft,
            8,
            5.0,
            None,
        ),
        (
            MossImageAcceleration::Dmd2Bf16,
            MossImageVariant::Base,
            8,
            MOSS_DMD2_SHIFT,
            Some(MOSS_DMD2_SAMPLER),
        ),
    ] {
        let options = MossImageOptions {
            acceleration,
            ..Default::default()
        };
        let edit = apply_edit_defaults(&MossPolicyRequest {
            moss_image: Some(options.clone()),
            ..Default::default()
        })
        .unwrap();
        let defaults = MossImageResolved::resolve(variant, &edit).unwrap();
        assert_eq!(
            (defaults.steps, defaults.guidance, defaults.shift),
            (steps, 1.0, shift),
            "{acceleration:?}"
        );
        assert_eq!(defaults.sampler.as_deref(), sampler);
        assert!(defaults.uncond_skip_layers.is_empty() && defaults.slg.is_none());

        let slg = MossSkipLayerGuidance {
            layers: vec![7, 8, 9],
            scale: 2.0,
            start: 0.01,
            stop: 0.5,
        };
        let tuned = apply_edit_defaults(&MossPolicyRequest {
            steps: Some(12),
            guidance: Some(4.0),
            scheduler_shift: Some(3.0),
            negative_prompt: Some("blurry".into()),
            sampler: Some("er_sde".into()),
            scheduler: Some("simple".into()),
            moss_image: Some(MossImageOptions {
                uncond_skip_layers: Some(vec![22]),
                uncond_skip_start: Some(0.0),
                uncond_skip_stop: Some(0.5),
                slg: Some(slg.clone()),
                training_shift: Some(2.0),
                ..options
            }),
            ..Default::default()
        })
        .unwrap();
        let tuned = MossImageResolved::resolve(variant, &tuned).unwrap();
        assert_eq!(
            (
                tuned.steps,
                tuned.guidance,
                tuned.shift,
                tuned.training_shift
            ),
            (12, 4.0, 3.0, 2.0)
        );
        assert_eq!(
            (tuned.sampler.as_deref(), tuned.scheduler.as_deref()),
            (Some("er_sde"), Some("simple"))
        );
        assert_eq!(tuned.uncond_skip_layers, vec![22]);
        assert_eq!(tuned.uncond_skip_window, Some((0.0, 0.5)));
        assert!(tuned.uncond_skipping_active(0, 12) && !tuned.uncond_skipping_active(6, 12));
        assert_eq!(tuned.slg, Some(slg));
    }
}

fn options(f: impl FnOnce(&mut MossImageOptions)) -> MossPolicyRequest {
    let mut options = MossImageOptions::default();
    f(&mut options);
    MossPolicyRequest {
        guidance: Some(4.0),
        moss_image: Some(options),
        ..Default::default()
    }
}

/// ComfyUI's SkipLayerGuidanceDiTSimple (layer 22, 0-0.5): the unconditional skip gets its own
/// window, independent of SLG, and replays through the wire and the resolved receipt.
#[test]
fn unconditional_skip_window_is_its_own_control() {
    let resolve = |request: &MossPolicyRequest| {
        MossImageResolved::resolve(MossImageVariant::Base, request).unwrap()
    };
    let windowed = resolve(&options(|o| {
        o.uncond_skip_start = Some(0.0);
        o.uncond_skip_stop = Some(0.5);
    }));
    assert_eq!(windowed.uncond_skip_window, Some((0.0, 0.5)));
    assert!(windowed.slg.is_none());
    let active: Vec<_> = (0..10)
        .map(|s| windowed.uncond_skipping_active(s, 10))
        .collect();
    assert_eq!(
        active,
        [true, true, true, true, true, false, false, false, false, false]
    );
    let json = serde_json::to_value(&windowed).unwrap();
    assert_eq!(
        (
            json["uncond_skip_start"].as_f64(),
            json["uncond_skip_stop"].as_f64()
        ),
        (Some(0.0), Some(0.5))
    );
    assert_eq!(
        serde_json::from_value::<MossImageResolved>(json).unwrap(),
        windowed
    );

    // A lone bound keeps the schedule's other edge.
    assert_eq!(
        resolve(&options(|o| o.uncond_skip_stop = Some(0.3))).uncond_skip_window,
        Some((0.0, 0.3))
    );
    assert_eq!(
        resolve(&options(|o| o.uncond_skip_start = Some(0.6))).uncond_skip_window,
        Some((0.6, 1.0))
    );

    // Its own window wins over SLG's, which keeps its own.
    let both = resolve(&options(|o| {
        o.uncond_skip_start = Some(0.0);
        o.uncond_skip_stop = Some(0.2);
        o.slg = Some(MossSkipLayerGuidance {
            layers: vec![9],
            scale: 1.0,
            start: 0.5,
            stop: 1.0,
        });
    }));
    assert!(both.uncond_skipping_active(1, 10) && !both.uncond_skipping_active(6, 10));
    assert!(!both.skipping_active(1, 10) && both.skipping_active(6, 10));

    // Without a window the skip follows SLG's (as before the window existed), else the whole run;
    // the wire and the receipt stay as they were.
    let legacy = resolve(&options(|o| {
        o.slg = Some(MossSkipLayerGuidance {
            layers: vec![22],
            scale: 0.0,
            start: 0.0,
            stop: 0.5,
        });
    }));
    assert!(legacy.uncond_skipping_active(4, 10) && !legacy.uncond_skipping_active(5, 10));
    let plain = resolve(&options(|_| {}));
    assert!(plain.uncond_skip_window.is_none() && plain.uncond_skipping_active(9, 10));
    let encoded = serde_json::to_value(&plain).unwrap();
    assert!(
        encoded.get("uncond_skip_start").is_none() && encoded.get("uncond_skip_stop").is_none()
    );
    let wire = serde_json::to_value(MossImageOptions::default()).unwrap();
    assert!(wire.get("uncond_skip_start").is_none());
    let parsed: MossImageOptions =
        serde_json::from_value(serde_json::json!({"uncond_skip_start":0.0,"uncond_skip_stop":0.5}))
            .unwrap();
    assert_eq!(parsed.uncond_skip_window(), Some((0.0, 0.5)));
}

#[test]
fn unconditional_skip_window_rejects_impossible_ranges_and_fixed_dmd() {
    for (start, stop) in [
        (Some(0.6), Some(0.5)),
        (Some(-0.1), None),
        (None, Some(1.5)),
        (Some(f32::NAN), None),
    ] {
        let request = options(|o| {
            o.uncond_skip_start = start;
            o.uncond_skip_stop = stop;
        });
        assert!(
            MossImageResolved::resolve(MossImageVariant::Base, &request).is_err(),
            "{start:?}..{stop:?}"
        );
    }
    let dmd = MossPolicyRequest {
        moss_image: Some(MossImageOptions {
            acceleration: MossImageAcceleration::Dmd(MossDmdPrecision::UnmergedBf16),
            uncond_skip_stop: Some(0.5),
            ..Default::default()
        }),
        ..Default::default()
    };
    assert!(MossImageResolved::resolve(MossImageVariant::Sft, &dmd).is_err());
    let one_bound = serde_json::json!({
        "variant":"base","acceleration":"off","steps":30,"guidance":4.0,"shift":5.0,
        "training_shift":1.0,"max_sequence_length":4096,"uncond_skip_layers":[22],
        "uncond_skip_start":0.0,"slg":null
    });
    assert!(serde_json::from_value::<MossImageResolved>(one_bound).is_err());
}
