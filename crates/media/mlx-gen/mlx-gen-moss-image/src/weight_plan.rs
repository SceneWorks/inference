//! Declarative [`WeightPlan`] for MLX MOSS-Image (`SW-6993`, `WGT-1`, `REG-1`).
//!
//! Covers `moss_image_base` (which also accepts an imported single-file transformer) and
//! `moss_image_sft`:
//! - `text_encoder`: Qwen3 dense BF16 text encoder (frozen SHA-256 pinned shards),
//! - `transformer`: MOSS-Image DiT (frozen sharded Diffusers or imported single-file),
//! - `vae`: FLUX.2 AutoencoderKL (dense floor + MLX `OIHW -> OHWI`).

use mlx_gen::gen_core::weight_plan::{
    BlockLayout, ComponentPlan, ComponentTier, DtypePolicy, KeyMatcher, KeyRules, LayoutRule,
    LayoutTransform, PlannedDtype, PlannedQuantTier, QuantPredicate, SourceDialect,
    WeightExpectation, WeightPlan, WeightPlanBackend,
};

fn text_encoder_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "text_encoder".into(),
        required: true,
        subdir: Some("text_encoder".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::ShardedSafetensors],
        key_rules: KeyRules::identity("moss-qwen3-te-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "moss-qwen3-dense-floor",
            "MOSS-Image Qwen3 text encoder loads from frozen dense BF16 shards",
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

fn transformer_component(is_base: bool) -> ComponentPlan {
    let accepted_dialects = if is_base {
        vec![
            SourceDialect::Diffusers,
            SourceDialect::ShardedSafetensors,
            SourceDialect::SingleFile,
        ]
    } else {
        vec![SourceDialect::Diffusers, SourceDialect::ShardedSafetensors]
    };
    ComponentPlan {
        component_id: "transformer".into(),
        required: true,
        subdir: Some("transformer".into()),
        accepted_dialects,
        key_rules: KeyRules::identity("moss-dit-mlx-v1"),
        layout_rules: Vec::new(),
        dtype_policy: DtypePolicy {
            default_dtype: PlannedDtype::Bf16,
            islands: Vec::new(),
        },
        quant_predicate: QuantPredicate::disabled(),
        tier: ComponentTier::with_floor(
            PlannedQuantTier::Dense,
            "moss-dit-dense-floor",
            "MOSS-Image DiT runs dense BF16 with SHA-256 pinned asset verification",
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

fn vae_component() -> ComponentPlan {
    ComponentPlan {
        component_id: "vae".into(),
        required: true,
        subdir: Some("vae".into()),
        accepted_dialects: vec![SourceDialect::Diffusers, SourceDialect::SingleFile],
        key_rules: KeyRules::identity("moss-flux2-vae-mlx-v1"),
        layout_rules: vec![LayoutRule {
            rule_id: "moss-vae-conv2d-mlx-ohwi".into(),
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
            "moss-flux2-vae-dense-floor",
            "MOSS-Image FLUX.2 VAE runs dense with MLX OHWI conv layout",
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

/// Complete multi-component declarative [`WeightPlan`] attached to MOSS-Image [`RouteRecord`](mlx_gen::gen_core::RouteRecord)s.
pub fn moss_image_weight_plan(route_id: &'static str, is_base: bool) -> WeightPlan {
    WeightPlan::new(
        format!("{route_id}_mlx"),
        vec![
            text_encoder_component(),
            transformer_component(is_base),
            vae_component(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::checkpoint_codec::CheckpointCodecRegistry;
    use mlx_gen::gen_core::weight_plan::{
        compile_weight_plan, ComponentHeaderInventory, HeaderInventory, WeightPlanCompileTarget,
    };
    use mlx_gen::gen_core::weightsmeta::{Dtype as StoredDtype, SafetensorsTensorHeader};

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
    fn base_and_sft_routes_carry_valid_weight_plans() {
        for route in [crate::model::route_base(), crate::model::route_sft()] {
            let plan = route
                .structure
                .weight_plan
                .plan
                .as_ref()
                .expect("moss route weight plan");
            plan.validate_definition().unwrap();
            mlx_gen::gen_core::verify_route_conformance(&route).unwrap();
        }
    }

    #[test]
    fn base_plan_compiles_imported_single_file_transformer() {
        let base = moss_image_weight_plan("moss_image_base", true);
        let inv = HeaderInventory::new()
            .with_component(ComponentHeaderInventory::from_headers(
                "text_encoder",
                SourceDialect::ShardedSafetensors,
                vec![hdr(
                    "model.embed_tokens.weight",
                    StoredDtype::BF16,
                    vec![151936, 2560],
                )],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "transformer",
                SourceDialect::SingleFile,
                vec![hdr("img_in.weight", StoredDtype::BF16, vec![3072, 128])],
            ))
            .with_component(ComponentHeaderInventory::from_headers(
                "vae",
                SourceDialect::Diffusers,
                vec![hdr(
                    "decoder.conv_in.weight",
                    StoredDtype::BF16,
                    vec![512, 32, 3, 3],
                )],
            ));
        let codecs = CheckpointCodecRegistry::weight_plan_default();
        let compiled = compile_weight_plan(
            &base,
            &inv,
            &codecs,
            WeightPlanCompileTarget::new(WeightPlanBackend::Mlx, None),
        )
        .expect("base plan compiles imported single-file transformer");
        assert_eq!(
            compiled.component("vae").unwrap().tensors[0].layout_transform,
            LayoutTransform::OihwToOhwi
        );
    }
}
