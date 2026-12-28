use super::*;
use crate::{model_config::Architecture, OffloadPolicy};
use int4::Execution::{W4A16, W4A8};
use serde_json::json;
use DecodeBackend::{CandleCuda, Mlx};

#[test]
fn exact_native_configs_preserve_the_storage_variant() {
    let dense: Value = serde_json::from_str(include_str!("../config.json")).unwrap();
    for (descriptor, variant, backend, mode, foreign) in [
        (
            json!({"bits":8,"group_size":32}),
            Variant::MlxQ8,
            Mlx,
            Mode::MlxQ8,
            CandleCuda,
        ),
        (
            json!({"bits":8,"storage":"ggml"}),
            Variant::CandleQ8,
            CandleCuda,
            Mode::CandleQ8W8A16,
            Mlx,
        ),
    ] {
        let mut raw = dense.clone();
        raw["quantization"] = descriptor;
        let package = Package::parse(&raw).unwrap();
        let mut prior = raw.clone();
        prior["quantization"] = json!({"bits":8,"group_size":64});
        assert!(Package::parse(&prior).is_err());
        assert!(Config::parse(&raw).is_err());
        assert_eq!(
            Architecture::from_config(&raw).unwrap(),
            Architecture::Glimmer
        );
        assert_eq!(package.variant(), variant);
        assert_eq!(package.config(), Config::parse(&dense).unwrap());
        assert_eq!(package.select(backend, None).unwrap(), mode);
        assert_eq!(mode.kv(Attention::Global), Kv::Bf16);
        assert!(package.select(foreign, None).is_err());
        assert!(package.select(backend, Some(Mode::Bf16)).is_err());
        for field in ["bits", "group_size", "storage", "foreign"] {
            let mut bad = raw.clone();
            bad["quantization"][field] = json!(4);
            assert!(Architecture::from_config(&bad).is_err());
        }
        raw["text_config"]["layer_types"][3] = json!("sliding_attention");
        assert!(Package::parse(&raw).is_err());
    }
}

#[test]
fn exact_publisher_modes_and_physical_components() {
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../llm/testdata/glimmer/geometry.json"
    ))
    .unwrap();
    let int4 = Mode::Int4 {
        activation: W4A8,
        kv: Kv::Int4,
    };
    let nvfp4 = Mode::Nvfp4 { kv: Kv::Bf16 };
    for (tier, default, payload, layer, vision) in [
        (
            "bf16",
            Mode::Bf16,
            59_553_253_376,
            967_888_896,
            3_843_691_520,
        ),
        ("int4", int4, 16_019_885_056, 249_573_376, 1_655_198_720),
        ("nvfp4", nvfp4, 17_401_086_400, 272_257_068, 1_730_770_120),
    ] {
        let mut raw = fixture["publisher"][tier]["config"].clone();
        let package = Package::parse(&raw).unwrap();
        assert_eq!(package.select(CandleCuda, None).unwrap(), default);
        assert!(package.select(DecodeBackend::CandleCpu, None).is_err());
        assert!(package.select(DecodeBackend::CandleMetal, None).is_err());
        for backend in [Mlx, CandleCuda] {
            assert_eq!(
                package.select(backend, None).is_ok(),
                tier != "nvfp4" || backend == CandleCuda
            );
            for kv in [Kv::Bf16, Kv::Int4, Kv::Nvfp4] {
                for activation in [W4A8, W4A16] {
                    let mode = Mode::Int4 { activation, kv };
                    assert_eq!(
                        package.select(backend, Some(mode)).ok(),
                        (tier == "int4" && kv != Kv::Nvfp4).then_some(mode)
                    );
                }
                let mode = Mode::Nvfp4 { kv };
                assert_eq!(
                    package.select(backend, Some(mode)).ok(),
                    (tier == "nvfp4" && backend == CandleCuda && kv != Kv::Int4).then_some(mode)
                );
            }
        }
        if tier != "bf16" {
            raw["quantization"] = json!({"bits":8,"group_size":32});
            assert!(Package::parse(&raw).is_err());
        }

        let tensors = package.config().tensors();
        let mut headers = tensors
            .iter()
            .map(|(name, (dtype, shape))| Header {
                shard: Path::new("model.safetensors"),
                name,
                dtype,
                shape,
                bytes: tensor_bytes(dtype, shape),
            })
            .collect::<Vec<_>>();
        let layout = Layout::checked(&headers).unwrap();
        assert_eq!(layout.payload_bytes(), payload);
        assert_eq!(layout.vision, vision);
        assert_eq!(layout.layers, [layer; NUM_LAYERS]);
        for vision_policy in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
            for decoder in [OffloadPolicy::Resident, OffloadPolicy::Sequential] {
                let spec = LoadSpec::default()
                    .with_offload_policy(vision_policy)
                    .with_layer_residency(decoder);
                let bytes = layout.residency(&spec, 3).unwrap();
                assert_eq!(
                    bytes.staged_vision,
                    if vision_policy.is_sequential() {
                        vision
                    } else {
                        0
                    }
                );
                assert_eq!(
                    bytes.staged_layers,
                    if decoder.is_sequential() {
                        3 * layer
                    } else {
                        0
                    }
                );
                let layers = if decoder.is_sequential() {
                    layer * NUM_LAYERS as u64
                } else {
                    0
                };
                assert_eq!(bytes.resident + bytes.staged_vision + layers, payload);
                assert_eq!(layout.residency(&spec, 0).is_err(), decoder.is_sequential());
            }
        }
        assert!(Header {
            name: "foreign.weight",
            ..headers[0]
        }
        .component()
        .is_err());
        headers[0].bytes += 1;
        assert!(Layout::checked(&headers).is_err());
    }
}

#[test]
fn mixed_kv_rows_price_both_heads_and_scale_planes() {
    for (mode, kv) in [
        (
            Mode::Int4 {
                activation: W4A8,
                kv: Kv::Int4,
            },
            Kv::Int4,
        ),
        (Mode::Nvfp4 { kv: Kv::Nvfp4 }, Kv::Nvfp4),
    ] {
        assert_eq!(mode.kv(Attention::Local), Kv::Bf16);
        assert_eq!(mode.kv(Attention::Global), kv);
    }
    assert_eq!(Kv::Bf16.row_bytes(), 1024);
    assert_eq!(Kv::Int4.row_bytes(), 320);
    assert_eq!(Kv::Nvfp4.row_bytes(), 288);
}
