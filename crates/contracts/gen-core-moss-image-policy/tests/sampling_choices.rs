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
            if *sampler != "euler" || *scheduler != "moss_training_grid" {
                assert!(MossImageResolved::resolve(MossImageVariant::Base, &request).is_ok());
                assert!(apply_edit_defaults(&request).is_err());
            }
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
    assert!(resolved.uncond_skip_layers.is_empty());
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
    assert!(MossImageResolved::resolve(
        MossImageVariant::Sft,
        &MossPolicyRequest {
            guidance: Some(3.0),
            ..request
        }
    )
    .is_err());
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
        assert!(native.uncond_skip_layers.is_empty());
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
        assert!(MossImageResolved::resolve(
            MossImageVariant::Sft,
            &MossPolicyRequest {
                steps: Some(9),
                ..request
            }
        )
        .is_err());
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
        assert!(native.scheduler.is_none() && native.uncond_skip_layers.is_empty());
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
        for changed in [
            MossPolicyRequest {
                steps: Some(9),
                ..request.clone()
            },
            MossPolicyRequest {
                guidance: Some(3.0),
                ..request.clone()
            },
            MossPolicyRequest {
                negative_prompt: Some("bad".into()),
                ..request.clone()
            },
        ] {
            assert!(MossImageResolved::resolve(variant, &changed).is_err());
        }
    }
}
