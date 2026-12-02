use gen_core_moss_image_policy::*;

#[test]
fn ordinary_sft_accepts_only_the_curated_pairs_and_retains_defaults() {
    let default =
        MossImageResolved::resolve(MossImageVariant::Sft, &MossPolicyRequest::default()).unwrap();
    assert_eq!(
        (default.steps, default.guidance, default.shift),
        (50, 3.0, 5.0)
    );
    assert!(default.sampler.is_none() && default.scheduler.is_none());
    for sampler in MOSS_SFT_SAMPLERS {
        for scheduler in MOSS_SFT_SCHEDULERS {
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
                assert!(MossImageResolved::resolve(MossImageVariant::Base, &request).is_err());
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
    for sampler in MOSS_SFT_SAMPLERS {
        for scheduler in MOSS_SFT_SCHEDULERS {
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
        assert!(MossImageResolved::resolve(MossImageVariant::Base, &request).is_err());
        for sampler in MOSS_SFT_SAMPLERS {
            for scheduler in MOSS_SFT_SCHEDULERS {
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
