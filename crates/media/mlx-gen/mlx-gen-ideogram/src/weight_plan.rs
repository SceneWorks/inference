//! Declarative [`WeightPlan`] for the MLX Ideogram 4 family (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers both `ideogram_4` (conditional + unconditional DiTs for asymmetric CFG) and
//! `ideogram_4_turbo` (single conditional DiT):
//! - `text_encoder`: Qwen3-VL-8B (`language_model.*`, with FP32 norm island `ideogram-te-norm-f32`),
//! - `transformer`: conditional Ideogram 4 DiT (`transformer/`),
//! - `unconditional_transformer`: unconditional DiT for `ideogram_4` (`unconditional_transformer/`),
//! - `vae`: FLUX.2 AutoencoderKL (`vae/`, dense floor + MLX `OIHW -> OHWI`).

use gen_core_family::ideogram_4_6::artifacts::AffineComponent;
use mlx_gen::gen_core::checkpoint_codec::WeightEncoding;
use mlx_gen::gen_core::weight_plan::{
    AlignmentFallback, BlockLayout, ComponentPlan, ComponentTier, DtypeIsland, DtypePolicy,
    KeyExpectation, KeyMatcher, KeyRules, LayoutRule, LayoutTransform, PlannedDtype,
    PlannedQuantTier, QuantPredicate, SourceDialect, WeightExpectation, WeightPlan,
    WeightPlanBackend,
};

fn text_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("ideogram-qwen3-vl-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: vec![DtypeIsland {
                island_id: "ideogram-te-norm-f32".into(),
                matcher: KeyMatcher::suffix("norm.weight"),
                dtype: PlannedDtype::F32,
            }],
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![
                KeyMatcher::contains("norm"),
                KeyMatcher::contains("embed_tokens"),
            ],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

fn dit_component(component_id: &str) -> ComponentPlan {
    ComponentPlan {
        component_id: component_id.into(),
        required: true,
        subdir: Some(component_id.into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity(format!("ideogram-{component_id}-mlx-v1")),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate {
            enabled: true,
            quantizable: KeyMatcher::suffix(".weight"),
            excluded: vec![KeyMatcher::contains("norm"), KeyMatcher::suffix(".bias")],
            min_rank: 2,
            group_size: 64,
            alignment_fallback: AlignmentFallback::KeepDense,
        },
        tier: ComponentTier::follow_selected(),
        block_layout: BlockLayout::IndexedBlocks {
            prefix: "layers.".into(),
            count: 34,
            streamable: true,
        },
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

fn vae_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![
            SourceDialect::SplitTier,
            SourceDialect::Diffusers,
            SourceDialect::SingleFile,
        ],
        key_rules: KeyRules::identity("ideogram-flux2-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "ideogram-vae-conv2d-mlx-ohwi".into(),
            backend: Some(WeightPlanBackend::Mlx),
            dialect: None,
            key_matcher: KeyMatcher::suffix(".weight"),
            rank: Some(4),
            transform: LayoutTransform::OihwToOhwi,
        }],
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "ideogram-vae-dense-floor",
            "FLUX.2 AutoencoderKL stays dense on MLX",
        ),
        block_layout: BlockLayout::Monolithic,
        expectations: WeightExpectation {
            required_keys: Vec::new(),
            required_prefixes: Vec::new(),
            min_tensor_count: 1,
            allow_extra_keys: true,
            require_all_indexed_blocks: false,
        },
    }
}

/// Complete multi-component declarative [`WeightPlan`] attached to Ideogram 4 [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn ideogram_weight_plan(route_id: &'static str, turbo: bool) -> WeightPlan {
    let mut components = vec![text_encoder_component(), dit_component("transformer")];
    if !turbo {
        components.push(dit_component("unconditional_transformer"));
    }
    components.push(vae_component());
    WeightPlan::new(format!("{route_id}_mlx"), components)
}

fn bf16_tensor(key: impl Into<String>, shape: &[usize]) -> KeyExpectation {
    KeyExpectation::required(key)
        .with_shape(shape.to_vec())
        .with_encodings(vec![WeightEncoding::DenseBf16])
}

fn dev_tensor(component: AffineComponent, key: &str, shape: &[usize]) -> KeyExpectation {
    let expectation = bf16_tensor(key, shape);
    // The exact artifact inspector checks tier and byte layout. Also check the logical shape
    // after the shared weight planner resolves a stored affine projection.
    if key
        .strip_suffix(".weight")
        .is_some_and(|base| component.should_pack(base))
    {
        expectation.with_encodings(vec![WeightEncoding::DenseBf16, WeightEncoding::MlxAffine])
    } else {
        expectation
    }
}

fn text_encoder_component_46() -> ComponentPlan {
    let mut component = text_encoder_component();
    component.dtype_policy.islands.clear();
    component.quant_predicate = QuantPredicate::disabled();
    let cfg = crate::config::Ideogram4TextEncoderConfig::qwen3_vl_8b();
    let hidden = cfg.hidden_size as usize;
    let head = cfg.head_dim as usize;
    let kv = cfg.num_kv_heads as usize * head;
    let intermediate = cfg.intermediate_size as usize;
    let block: [(&str, &[usize]); 11] = [
        ("input_layernorm.weight", &[hidden]),
        ("post_attention_layernorm.weight", &[hidden]),
        ("self_attn.q_norm.weight", &[head]),
        ("self_attn.k_norm.weight", &[head]),
        ("self_attn.q_proj.weight", &[hidden, hidden]),
        ("self_attn.k_proj.weight", &[kv, hidden]),
        ("self_attn.v_proj.weight", &[kv, hidden]),
        ("self_attn.o_proj.weight", &[hidden, hidden]),
        ("mlp.gate_proj.weight", &[intermediate, hidden]),
        ("mlp.up_proj.weight", &[intermediate, hidden]),
        ("mlp.down_proj.weight", &[hidden, intermediate]),
    ];
    component.expectations.required_keys = std::iter::once(bf16_tensor(
        "language_model.embed_tokens.weight",
        &[cfg.vocab_size as usize, hidden],
    ))
    .chain((0..cfg.num_layers).flat_map(|layer| {
        block.into_iter().map(move |(key, shape)| {
            dev_tensor(
                AffineComponent::TextEncoder,
                &format!("language_model.layers.{layer}.{key}"),
                shape,
            )
        })
    }))
    .collect();
    component
}

fn dit_component_46() -> ComponentPlan {
    let mut component = dit_component("transformer");
    component.quant_predicate = QuantPredicate::disabled();
    let cfg = crate::config::Ideogram4DitConfig::v4();
    let hidden = cfg.emb_dim as usize;
    let head = cfg.head_dim as usize;
    let features = cfg.llm_features_dim as usize;
    let channels = cfg.in_channels as usize;
    let adaln = cfg.adaln_dim as usize;
    let mlp = cfg.mlp_dim as usize;
    let ref_features = channels
        * (gen_core_family::ideogram_4_6::REFERENCE_PATCH_SIZE / crate::pipeline::PATCH as usize)
            .pow(2);
    let trunk: [(&str, &[usize]); 19] = [
        ("input_proj.weight", &[hidden, channels]),
        ("input_proj.bias", &[hidden]),
        ("llm_cond_norm.weight", &[features]),
        ("llm_cond_proj.weight", &[hidden, features]),
        ("llm_cond_proj.bias", &[hidden]),
        ("t_embedding.mlp_in.weight", &[hidden, hidden]),
        ("t_embedding.mlp_in.bias", &[hidden]),
        ("t_embedding.mlp_out.weight", &[hidden, hidden]),
        ("t_embedding.mlp_out.bias", &[hidden]),
        ("adaln_proj.weight", &[adaln, hidden]),
        ("adaln_proj.bias", &[adaln]),
        ("embed_image_indicator.weight", &[2, hidden]),
        ("ref_latent_proj.weight", &[hidden, ref_features]),
        ("ref_latent_proj.bias", &[hidden]),
        ("reference_latent_indicator.weight", &[2, hidden]),
        ("final_layer.adaln_modulation.weight", &[hidden, adaln]),
        ("final_layer.adaln_modulation.bias", &[hidden]),
        ("final_layer.linear.weight", &[channels, hidden]),
        ("final_layer.linear.bias", &[channels]),
    ];
    let block: [(&str, &[usize]); 15] = [
        ("attention.to_q.weight", &[hidden, hidden]),
        ("attention.to_k.weight", &[hidden, hidden]),
        ("attention.to_v.weight", &[hidden, hidden]),
        ("attention.to_out.0.weight", &[hidden, hidden]),
        ("attention.norm_q.weight", &[head]),
        ("attention.norm_k.weight", &[head]),
        ("attention_norm1.weight", &[hidden]),
        ("attention_norm2.weight", &[hidden]),
        ("ffn_norm1.weight", &[hidden]),
        ("ffn_norm2.weight", &[hidden]),
        ("feed_forward.w1.weight", &[mlp, hidden]),
        ("feed_forward.w2.weight", &[hidden, mlp]),
        ("feed_forward.w3.weight", &[mlp, hidden]),
        ("adaln_modulation.weight", &[4 * hidden, adaln]),
        ("adaln_modulation.bias", &[4 * hidden]),
    ];
    component.expectations.required_keys = trunk
        .into_iter()
        .map(|(key, shape)| dev_tensor(AffineComponent::Transformer, key, shape))
        .chain((0..cfg.num_layers).flat_map(|i| {
            block.into_iter().map(move |(key, shape)| {
                dev_tensor(
                    AffineComponent::Transformer,
                    &format!("layers.{i}.{key}"),
                    shape,
                )
            })
        }))
        .collect();
    component.expectations.require_all_indexed_blocks = true;
    component
}

pub(crate) fn ideogram_46_weight_plan(route_id: &str) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![
            text_encoder_component_46(),
            dit_component_46(),
            vae_component(),
        ],
    )
}

/// Single-component declarative plan for `text_encoder/`.
pub fn ideogram_text_encoder_plan() -> WeightPlan {
    ideogram_text_encoder_plan_for(false)
}

pub(crate) fn ideogram_text_encoder_plan_for(ideogram_46: bool) -> WeightPlan {
    if ideogram_46 {
        WeightPlan::new(
            "ideogram_46_text_encoder_mlx",
            vec![text_encoder_component_46()],
        )
    } else {
        WeightPlan::new("ideogram_text_encoder_mlx", vec![text_encoder_component()])
    }
}

/// Single-component declarative plan for `transformer/` or `unconditional_transformer/`.
pub fn ideogram_transformer_plan(component_id: &str) -> WeightPlan {
    ideogram_transformer_plan_for(component_id, false)
}

pub(crate) fn ideogram_transformer_plan_for(component_id: &str, ideogram_46: bool) -> WeightPlan {
    if ideogram_46 {
        WeightPlan::new("ideogram_46_transformer_mlx", vec![dit_component_46()])
    } else {
        WeightPlan::new(
            format!("ideogram_{component_id}_mlx"),
            vec![dit_component(component_id)],
        )
    }
}

/// Single-component declarative plan for `vae/`.
pub fn ideogram_vae_plan() -> WeightPlan {
    WeightPlan::new("ideogram_vae_mlx", vec![vae_component()])
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use mlx_gen::gen_core::weightsmeta::{Dtype as StoredDtype, SafetensorsTensorHeader};
    use mlx_gen::Quant;

    fn hdr(name: &str, dtype: StoredDtype, shape: Vec<usize>) -> SafetensorsTensorHeader {
        let elems: u64 = shape.iter().fold(1_u64, |a, &d| a * (d as u64));
        SafetensorsTensorHeader {
            name: name.to_owned(),
            dtype,
            shape,
            data_bytes: elems * (dtype.size() as u64),
        }
    }

    #[test]
    fn registered_routes_carry_valid_weight_plans() {
        for (route, expected_components) in [
            (crate::model::route_quality(), 4),
            (crate::model::route_turbo(), 3),
            (crate::dev::route(), 3),
        ] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("ideogram route weight plan");
            plan.validate_definition().unwrap();
            assert_eq!(plan.components.len(), expected_components);
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
            assert_eq!(
                route.compute_descriptor().capabilities.supported_quants,
                &[Quant::Q4, Quant::Q8]
            );
        }
    }

    #[test]
    fn dev_transformer_requires_official_split_bf16_layout_in_each_shard() {
        let plan = ideogram_transformer_plan_for("transformer", true);
        let expectation = &plan.components[0].expectations;
        assert_eq!(expectation.required_keys.len(), 529);
        let test_headers: Vec<_> = expectation
            .required_keys
            .iter()
            .map(|entry| {
                hdr(
                    &entry.logical_key,
                    StoredDtype::BF16,
                    entry.expected_shape.clone().unwrap(),
                )
            })
            .collect();
        let compile = |headers| {
            let inventory =
                HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
                    "transformer",
                    SourceDialect::ShardedSafetensors,
                    headers,
                ));
            compile_weight_plan(
                &plan,
                &inventory,
                &CheckpointCodecRegistry::weight_plan_default(),
                WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
            )
        };
        assert!(compile(test_headers.clone()).is_ok());
        for (name, shape, dtype) in [
            ("ref_latent_proj.weight", vec![4608, 128], StoredDtype::BF16),
            (
                "layers.33.attention.to_v.weight",
                vec![4608, 4608],
                StoredDtype::F16,
            ),
        ] {
            let mut wrong = test_headers.clone();
            let index = wrong.iter().position(|entry| entry.name == name).unwrap();
            wrong[index] = hdr(name, dtype, shape);
            assert!(compile(wrong).is_err(), "{name} accepted invalid storage");
        }
    }

    #[test]
    fn dev_selected_affine_plans_bind_storage_and_preserve_dense_islands() {
        use gen_core_family::ideogram_4_6::artifacts::{AffineTier, AFFINE_GROUP_SIZE};
        use mlx_gen::gen_core::weight_plan::PlannedTensorCodec;

        let codecs = CheckpointCodecRegistry::weight_plan_default();
        for (tier, quant) in [(AffineTier::Q4, Quant::Q4), (AffineTier::Q8, Quant::Q8)] {
            for component in [AffineComponent::TextEncoder, AffineComponent::Transformer] {
                let plan = match component {
                    AffineComponent::TextEncoder => ideogram_text_encoder_plan_for(true),
                    AffineComponent::Transformer => {
                        ideogram_transformer_plan_for("transformer", true)
                    }
                };
                let mut headers = Vec::new();
                let mut packed_count = 0;
                for entry in &plan.components[0].expectations.required_keys {
                    let key = &entry.logical_key;
                    let shape = entry.expected_shape.as_ref().unwrap();
                    if let Some(base) = key
                        .strip_suffix(".weight")
                        .filter(|base| component.should_pack(base))
                    {
                        let (codes, sides) = tier.packed_shapes(shape[0], shape[1]).unwrap();
                        headers.push(hdr(key, StoredDtype::U32, codes.to_vec()));
                        for companion in ["scales", "biases"] {
                            headers.push(hdr(
                                &format!("{base}.{companion}"),
                                StoredDtype::BF16,
                                sides.to_vec(),
                            ));
                        }
                        packed_count += 1;
                    } else {
                        headers.push(hdr(key, StoredDtype::BF16, shape.clone()));
                    }
                }
                let inv = HeaderInventory::new().with_component(
                    ComponentHeaderInventory::from_headers(
                        component.id(),
                        SourceDialect::SplitTier,
                        headers,
                    )
                    .with_config(serde_json::json!({
                        "quantization": {"bits": tier.bits(), "group_size": AFFINE_GROUP_SIZE}
                    })),
                );
                let compiled = compile_weight_plan(
                    &plan,
                    &inv,
                    &codecs,
                    WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(quant)),
                )
                .unwrap();
                let tensors = &compiled.component(component.id()).unwrap().tensors;
                assert_eq!(packed_count, component.packed_matrix_count());
                assert_eq!(
                    packed_count,
                    tensors.iter().filter(|tensor| matches!(
                        tensor.codec,
                        PlannedTensorCodec::MlxAffine { bits, group_size: AFFINE_GROUP_SIZE, .. }
                            if bits == tier.bits()
                    )).count()
                );
                let island = match component {
                    AffineComponent::TextEncoder => "language_model.embed_tokens.weight",
                    AffineComponent::Transformer => "reference_latent_indicator.weight",
                };
                let entry = tensors
                    .iter()
                    .find(|tensor| tensor.logical_key == island)
                    .unwrap();
                assert!(matches!(entry.codec, PlannedTensorCodec::Dense));
                assert_eq!(entry.planned_dtype, "bf16");
            }
        }
    }

    #[test]
    fn text_encoder_preserves_f32_norm_island_under_bf16_q4() {
        let inv = HeaderInventory::new().with_component(ComponentHeaderInventory::from_headers(
            "text_encoder",
            SourceDialect::SplitTier,
            vec![
                hdr(
                    "language_model.layers.0.self_attn.q_proj.weight",
                    StoredDtype::U32,
                    vec![4096, 512],
                ),
                hdr(
                    "language_model.layers.0.self_attn.q_proj.scales",
                    StoredDtype::BF16,
                    vec![4096, 64],
                ),
                hdr(
                    "language_model.layers.0.self_attn.q_proj.biases",
                    StoredDtype::BF16,
                    vec![4096, 64],
                ),
                hdr(
                    "language_model.layers.0.input_layernorm.weight",
                    StoredDtype::BF16,
                    vec![4096],
                ),
            ],
        ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &ideogram_text_encoder_plan(),
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, Some(Quant::Q4)),
        )
        .expect("ideogram text_encoder compiles");
        let norm = compiled
            .component("text_encoder")
            .expect("text_encoder")
            .tensors
            .iter()
            .find(|t| t.logical_key.ends_with("norm.weight"))
            .expect("norm tensor");
        assert_eq!(norm.planned_dtype, "f32");
    }
}
