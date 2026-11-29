use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::checkpoint_codec::{LogicalTransformDeclaration, LogicalTransformOutput};
use crate::route::{AdapterInstallPolicy, AdapterSurface};
use crate::runtime::{AdapterKind, AdapterSpec, ExpertAdapterOrder, MoeExpert};
use crate::weight_plan::{KeyRule, KeyRules, RowSplitOutput};
use crate::Error;

use super::families::*;
use super::*;

#[test]
fn classify_adapter_weight_kind_detects_all_six_kinds_without_changing_adapter_kind() {
    let lora = classify_adapter_weight_kind(
        [
            "transformer.blocks.0.attn.to_q.lora_A.weight",
            "transformer.blocks.0.attn.to_q.lora_B.weight",
        ],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(lora, AdapterWeightKind::Lora);
    assert_eq!(
        lora.commutativity(),
        AdapterCommutativity::CommutativeAdditive
    );

    let lokr = classify_adapter_weight_kind(
        ["blocks.0.attn.to_q.lokr_w1", "blocks.0.attn.to_q.lokr_w2"],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(lokr, AdapterWeightKind::Lokr);
    assert_eq!(
        lokr.commutativity(),
        AdapterCommutativity::CommutativeAdditive
    );

    let loha = classify_adapter_weight_kind(
        [
            "blocks.0.attn.to_q.hada_w1_a",
            "blocks.0.attn.to_q.hada_w1_b",
            "blocks.0.attn.to_q.hada_w2_a",
            "blocks.0.attn.to_q.hada_w2_b",
        ],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(loha, AdapterWeightKind::Loha);

    let diff = classify_adapter_weight_kind(
        ["blocks.0.attn.to_q.diff", "blocks.0.attn.to_q.diff_b"],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(diff, AdapterWeightKind::DiffPatch);

    // DoRA via PEFT `lora_magnitude_vector` and LyCORIS `dora_scale`
    let dora_peft = classify_adapter_weight_kind(
        [
            "transformer.blocks.0.attn.to_q.lora_A.weight",
            "transformer.blocks.0.attn.to_q.lora_B.weight",
            "transformer.blocks.0.attn.to_q.lora_magnitude_vector",
        ],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(dora_peft, AdapterWeightKind::Dora);
    assert_eq!(
        dora_peft.commutativity(),
        AdapterCommutativity::NonCommutativeOrdered
    );

    let dora_lycoris = classify_adapter_weight_kind(
        [
            "lora_unet_blocks_0_attn_to_q.lora_down.weight",
            "lora_unet_blocks_0_attn_to_q.lora_up.weight",
            "lora_unet_blocks_0_attn_to_q.dora_scale",
        ],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(dora_lycoris, AdapterWeightKind::Dora);

    // BoRA via orthogonal/block keys and via metadata
    let bora_keys = classify_adapter_weight_kind(
        ["transformer.blocks.0.attn.to_q.bora_block.weight"],
        None,
        AdapterKind::Lora,
    );
    assert_eq!(bora_keys, AdapterWeightKind::Bora);
    assert_eq!(
        bora_keys.commutativity(),
        AdapterCommutativity::NonCommutativeOrdered
    );

    let mut meta = BTreeMap::new();
    meta.insert("networkType".into(), "bora".into());
    let bora_meta = classify_adapter_weight_kind(
        ["transformer.blocks.0.attn.to_q.weight"],
        Some(&meta),
        AdapterKind::Lora,
    );
    assert_eq!(bora_meta, AdapterWeightKind::Bora);
}

#[test]
fn real_family_alias_fixtures_bind_canonical_targets() {
    // 1. FLUX.1 BFL fused QKV + single-block linear1 4-way split
    let flux1 = flux1_canonical_alias_table();
    flux1.validate().unwrap();
    let empty = BTreeMap::new();

    let (role, res) = flux1
        .resolve_key(
            "lora_unet_double_blocks_5_img_attn_qkv.lora_up.weight",
            &empty,
        )
        .unwrap();
    assert_eq!(role, AdapterFactorRole::Up);
    let targets = res.targets().unwrap();
    assert_eq!(targets.len(), 3);
    assert_eq!(
        targets[0].canonical_module,
        "transformer_blocks.5.attn.to_q"
    );
    assert_eq!(
        targets[1].canonical_module,
        "transformer_blocks.5.attn.to_k"
    );
    assert_eq!(
        targets[2].canonical_module,
        "transformer_blocks.5.attn.to_v"
    );
    assert_eq!(
        targets[1].up_slice,
        Some(AdapterRowSlice::EqualChunk { count: 3, index: 1 })
    );

    let (_, single_res) = flux1
        .resolve_key("lora_unet_single_blocks_12_linear1.lora_up.weight", &empty)
        .unwrap();
    let single_targets = single_res.targets().unwrap();
    assert_eq!(single_targets.len(), 4);
    assert_eq!(
        single_targets[3].canonical_module,
        "single_transformer_blocks.12.proj_mlp"
    );
    assert_eq!(
        single_targets[3].up_slice,
        Some(AdapterRowSlice::Dims {
            dims: vec![3072, 3072, 3072, 12288],
            index: 3,
        })
    );

    // 2. FLUX.2 BFL dotted & kohya aliases bind the exact same canonical modules
    let flux2 = flux2_canonical_alias_table();
    flux2.validate().unwrap();
    let r_dotted = flux2.resolve_stem("base_model.model.double_blocks.3.img_attn.qkv", &empty);
    let r_kohya = flux2.resolve_stem("lora_unet_double_blocks_3_img_attn_qkv", &empty);
    assert_eq!(r_dotted, r_kohya);
    assert_eq!(
        flux2
            .resolve_stem("base_model.model.final_layer.linear", &empty)
            .single_module(),
        Some("proj_out")
    );

    // 3. SDXL original-SD / A1111 kohya & diffusers PEFT resolve to the exact same canonical module
    let sdxl_surface = CanonicalAdapterSurface::from_module_paths(
        "sdxl-test",
        "unet",
        [
            "down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
            "down_blocks.1.resnets.0.conv1",
        ],
        true,
    );
    let sdxl_router = CanonicalAdapterRouter::new(sdxl_surface, sdxl_alias_table(), true);
    let from_a1111 =
        sdxl_router.resolve_stem("lora_unet_input_blocks_4_1_transformer_blocks_0_attn1_to_q");
    let from_peft = sdxl_router.resolve_stem(
        "base_model.model.unet.down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q",
    );
    assert_eq!(from_a1111, from_peft);
    assert_eq!(
        from_a1111.single_module(),
        Some("down_blocks.1.attentions.0.transformer_blocks.0.attn1.to_q")
    );
    assert_eq!(
        sdxl_router
            .resolve_stem("lora_unet_input_blocks_4_0_in_layers_2")
            .single_module(),
        Some("down_blocks.1.resnets.0.conv1")
    );
    assert_eq!(
        sdxl_router.resolve_stem("lora_te1_text_model_encoder_layers_0_self_attn_q_proj"),
        AdapterResolution::Foreign
    );

    // 4. Krea 2 native ai-toolkit vs diffusers PEFT vs Kohya
    let krea_surface = CanonicalAdapterSurface::from_module_paths(
        "krea-test",
        "transformer",
        [
            "img_in",
            "transformer_blocks.7.attn.to_out.0",
            "transformer_blocks.7.ff.linear_in",
        ],
        false,
    );
    let krea_router = CanonicalAdapterRouter::new(krea_surface, krea_alias_table(), true);
    assert_eq!(
        krea_router
            .resolve_stem("diffusion_model.first")
            .single_module(),
        Some("img_in")
    );
    assert_eq!(
        krea_router
            .resolve_stem("diffusion_model.blocks.7.attn.wo")
            .single_module(),
        Some("transformer_blocks.7.attn.to_out.0")
    );
    assert_eq!(
        krea_router
            .resolve_stem("lora_transformer_transformer_blocks_7_attn_to_out_0")
            .single_module(),
        Some("transformer_blocks.7.attn.to_out.0")
    );

    // 5. Wan native vs diffusers PEFT vs Kohya
    let wan_surface = CanonicalAdapterSurface::from_module_paths(
        "wan-test",
        "transformer",
        [
            "blocks.2.attn1.to_q",
            "blocks.2.attn2.to_out.0",
            "blocks.2.ffn.net.0.proj",
            "vace_blocks.0.proj_in",
            "condition_embedder.text_embedder.linear_1",
        ],
        false,
    );
    let wan_router = CanonicalAdapterRouter::new(wan_surface, wan_diffusers_alias_table(), true);
    assert_eq!(
        wan_router
            .resolve_stem("diffusion_model.blocks.2.self_attn.q")
            .single_module(),
        Some("blocks.2.attn1.to_q")
    );
    assert_eq!(
        wan_router
            .resolve_stem("transformer.blocks.2.cross_attn.o")
            .single_module(),
        Some("blocks.2.attn2.to_out.0")
    );
    assert_eq!(
        wan_router.resolve_stem("blocks.2.ffn.0").single_module(),
        Some("blocks.2.ffn.net.0.proj")
    );
    assert_eq!(
        wan_router
            .resolve_stem("vace_blocks.0.before_proj")
            .single_module(),
        Some("vace_blocks.0.proj_in")
    );
    assert_eq!(
        wan_router
            .resolve_stem("lora_unet_blocks_2_attn1_to_q")
            .single_module(),
        Some("blocks.2.attn1.to_q")
    );

    // 6. MiniMax-H3 ComfyUI fused QKV + SwiGLU half-swap + native top-level
    let h3 = minimax_h3_alias_table();
    h3.validate().unwrap();
    let h3_qkv = h3.resolve_stem("diffusion_model.blocks.4.attn.qkv_proj", &empty);
    let h3_targets = h3_qkv.targets().unwrap();
    assert_eq!(h3_targets.len(), 3);
    assert_eq!(
        h3_targets[0].canonical_module,
        "transformer_blocks.4.attn.to_q"
    );
    assert_eq!(h3_targets[0].alpha_divisor, Some(3));
    let h3_fc1 = h3.resolve_stem("diffusion_model.blocks.4.mlp.fc1", &empty);
    let fc1_t = &h3_fc1.targets().unwrap()[0];
    assert_eq!(fc1_t.canonical_module, "transformer_blocks.4.ff.net.0.proj");
    assert!(fc1_t.half_swap);
    assert_eq!(
        h3.resolve_stem("model.diffusion_model.patch_embed.proj", &empty)
            .single_module(),
        Some("x_embedder.proj")
    );

    // 7. SD3.5 MMDiT-native fused QKV
    let sd3 = sd3_alias_table();
    sd3.validate().unwrap();
    let sd3_qkv = sd3.resolve_stem("lora_unet_joint_blocks_1_context_block_attn_qkv", &empty);
    let sd3_t = sd3_qkv.targets().unwrap();
    assert_eq!(sd3_t.len(), 3);
    assert_eq!(
        sd3_t[2].canonical_module,
        "transformer_blocks.1.attn.add_v_proj"
    );
    assert_eq!(
        sd3_t[2].up_slice,
        Some(AdapterRowSlice::EqualChunk { count: 3, index: 2 })
    );

    // 8. LTX-2.3 & LTX-2.5 MLX + Candle aliases
    let ltx25 = ltx25_mlx_alias_table();
    ltx25.validate().unwrap();
    assert_eq!(
        ltx25
            .resolve_stem(
                "diffusion_model.transformer_blocks.0.attn1.to_out.0",
                &empty
            )
            .single_module(),
        Some("transformer_blocks.0.attn1.to_out")
    );
    assert_eq!(
        ltx25
            .resolve_stem(
                "model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1",
                &empty
            )
            .single_module(),
        Some("adaln_single.emb.timestep_embedder.linear1")
    );
}

#[test]
fn logical_transform_and_weight_plan_key_rules_derive_fused_adapter_aliases() {
    let decl = LogicalTransformDeclaration::new(vec![
        LogicalTransformOutput::row_slice("blocks.0.attn.to_q.weight", 0, 128),
        LogicalTransformOutput::row_slice("blocks.0.attn.to_k.weight", 128, 128),
        LogicalTransformOutput::row_slice("blocks.0.attn.to_v.weight", 256, 128),
    ]);
    let surface =
        CanonicalAdapterSurface::from_logical_transform("qkv-surface", "transformer", &decl, false);
    assert_eq!(surface.targets.len(), 3);
    let rule = AdapterAliasRule::from_logical_transform("blocks.0.qkv", &decl).unwrap();
    let table = AdapterAliasTable::new("qkv-from-transform").with_rules(vec![rule]);
    let router = CanonicalAdapterRouter::new(surface, table, true);

    let res = router.resolve_stem("blocks.0.qkv");
    let targets = res.targets().unwrap();
    assert_eq!(targets.len(), 3);
    assert_eq!(targets[0].canonical_module, "blocks.0.attn.to_q");
    assert_eq!(
        targets[0].up_slice,
        Some(AdapterRowSlice::Range {
            row_start: 0,
            row_len: 128,
        })
    );
    assert_eq!(targets[2].canonical_module, "blocks.0.attn.to_v");
    assert_eq!(
        targets[2].up_slice,
        Some(AdapterRowSlice::Range {
            row_start: 256,
            row_len: 128,
        })
    );

    // Also test deriving directly from `WeightPlan`'s `KeyRules` with `SplitRows`
    let key_rules = KeyRules {
        mapping_id: "test-split".into(),
        dialect_rules: vec![crate::weight_plan::DialectKeyRules {
            dialect: None,
            rules: vec![KeyRule::SplitRows {
                suffix: ".qkv.weight".into(),
                outputs: vec![
                    RowSplitOutput {
                        output_suffix: ".to_q.weight".into(),
                        row_start: 0,
                        row_len: 64,
                        half_swap: false,
                    },
                    RowSplitOutput {
                        output_suffix: ".to_k.weight".into(),
                        row_start: 64,
                        row_len: 64,
                        half_swap: true,
                    },
                ],
            }],
            fused_component_prefixes: Vec::new(),
            ignore_other_fused_components: false,
        }],
    };
    let from_plan = AdapterAliasTable::from_weight_plan_key_rules(
        "from-plan",
        &key_rules,
        vec!["diffusion_model.".into()],
    );
    let split = from_plan.resolve_stem("diffusion_model.blk.0.qkv", &BTreeMap::new());
    let split_t = split.targets().unwrap();
    assert_eq!(split_t.len(), 2);
    assert_eq!(split_t[0].canonical_module, "blk.0.to_q");
    assert!(!split_t[0].half_swap);
    assert_eq!(split_t[1].canonical_module, "blk.0.to_k");
    assert!(split_t[1].half_swap);
}

#[test]
fn install_policy_preserves_dense_default_switches_on_residual_capable_and_refuses_merge_only() {
    let spec_uniform = AdapterSpec::new(PathBuf::from("style.safetensors"), 0.8, AdapterKind::Lora);
    let spec_phased =
        AdapterSpec::new(PathBuf::from("distill.safetensors"), 1.0, AdapterKind::Lora)
            .with_pass_scales(vec![1.0, 0.5]);

    // 1. Candle dense merge-only route (supports_residual_switch = false)
    let merge_only_surface =
        AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge).with_routing(
            CanonicalAdapterRouting::new("sdxl-candle", "unet", sdxl_alias_table(), false),
        );

    // Uniform scale -> stays FusedMerge (AP13 class (a) parity preserved!)
    let req_uniform = AdapterInstallRequest::from_specs(
        "sdxl",
        std::slice::from_ref(&spec_uniform),
        &[AdapterWeightKind::Lora],
        false,
    );
    let plan_uniform = resolve_adapter_install_policy(&merge_only_surface, &req_uniform).unwrap();
    assert_eq!(
        plan_uniform.declared_policy,
        AdapterInstallPolicy::FusedMerge
    );
    assert_eq!(
        plan_uniform.effective_policy,
        AdapterInstallPolicy::FusedMerge
    );
    assert_eq!(
        plan_uniform.policy_switch,
        InstallPolicySwitch::PreservedRouteDefault
    );
    assert!(plan_uniform.policy_switch_reason.is_none());

    // Per-phase pass_scales on merge-only route -> DEC-13 typed refusal!
    let req_phased = AdapterInstallRequest::from_specs(
        "sdxl",
        std::slice::from_ref(&spec_phased),
        &[AdapterWeightKind::Lora],
        false,
    );
    let err = resolve_adapter_install_policy(&merge_only_surface, &req_phased).unwrap_err();
    assert!(matches!(
        err,
        AdapterRoutingError::RuntimeScalesUnsupportedOnMergeOnlyRoute {
            default_policy: AdapterInstallPolicy::FusedMerge,
            ..
        }
    ));
    let core_err: Error = err.into();
    assert!(matches!(core_err, Error::Unsupported(_)));

    // 2. Residual-capable dense route (supports_residual_switch = true)
    let switchable_surface =
        AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge).with_routing(
            CanonicalAdapterRouting::new("krea-candle", "transformer", krea_alias_table(), true),
        );

    // Uniform scale -> STILL stays FusedMerge! Never switched arbitrarily!
    let plan_stay = resolve_adapter_install_policy(&switchable_surface, &req_uniform).unwrap();
    assert_eq!(plan_stay.effective_policy, AdapterInstallPolicy::FusedMerge);
    assert_eq!(
        plan_stay.policy_switch,
        InstallPolicySwitch::PreservedRouteDefault
    );

    // Per-phase pass_scales -> explicitly switches to ForwardResidual with receipt note!
    let plan_switch = resolve_adapter_install_policy(&switchable_surface, &req_phased).unwrap();
    assert_eq!(
        plan_switch.declared_policy,
        AdapterInstallPolicy::FusedMerge
    );
    assert_eq!(
        plan_switch.effective_policy,
        AdapterInstallPolicy::ForwardResidual
    );
    assert_eq!(
        plan_switch.policy_switch,
        InstallPolicySwitch::SwitchedToResidualForRuntimeScales
    );
    assert!(plan_switch
        .policy_switch_reason
        .as_deref()
        .is_some_and(|r| r.contains("ForwardResidual")));

    // 3. Native ForwardResidual route (MLX / LTX) -> preserves default even with pass_scales
    let residual_surface =
        AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual).with_routing(
            CanonicalAdapterRouting::new("ltx-mlx", "transformer", ltx23_mlx_alias_table(), true),
        );
    let plan_res = resolve_adapter_install_policy(&residual_surface, &req_phased).unwrap();
    assert_eq!(
        plan_res.effective_policy,
        AdapterInstallPolicy::ForwardResidual
    );
    assert_eq!(
        plan_res.policy_switch,
        InstallPolicySwitch::PreservedRouteDefault
    );

    // 4. Unsupported route -> AdaptersUnsupportedOnRoute
    let unsupported = AdapterSurface::unsupported();
    let unsup_err = resolve_adapter_install_policy(&unsupported, &req_uniform).unwrap_err();
    assert!(matches!(
        unsup_err,
        AdapterRoutingError::AdaptersUnsupportedOnRoute { .. }
    ));
}

#[test]
fn ordered_fold_plan_respects_moe_order_and_marks_non_commutative_dora_bora() {
    let surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge).with_routing(
        CanonicalAdapterRouting::new("wan-a14b", "transformer", wan_diffusers_alias_table(), true)
            .with_expert_order(ExpertAdapterOrder::SharedFirst),
    );
    let specs = [
        AdapterSpec::new(
            PathBuf::from("high_dora.safetensors"),
            0.7,
            AdapterKind::Lora,
        )
        .with_moe_expert(MoeExpert::High),
        AdapterSpec::new(
            PathBuf::from("shared_lora.safetensors"),
            0.5,
            AdapterKind::Lora,
        ),
        AdapterSpec::new(
            PathBuf::from("low_bora.safetensors"),
            0.9,
            AdapterKind::Lora,
        )
        .with_moe_expert(MoeExpert::Low),
        AdapterSpec::new(
            PathBuf::from("shared_bora.safetensors"),
            0.4,
            AdapterKind::Lora,
        ),
    ];
    let kinds = [
        AdapterWeightKind::Dora,
        AdapterWeightKind::Lora,
        AdapterWeightKind::Bora,
        AdapterWeightKind::Bora,
    ];
    let req = AdapterInstallRequest::from_specs("wan2_2_t2v_14b", &specs, &kinds, false)
        .with_moe_expert(MoeExpert::High, ExpertAdapterOrder::SharedFirst);
    let plan = resolve_adapter_install_policy(&surface, &req).unwrap();

    assert!(plan.ordered_fold.requires_strict_order);
    let slots: Vec<usize> = plan
        .ordered_fold
        .steps
        .iter()
        .map(|s| s.request_slot)
        .collect();
    assert_eq!(slots, vec![1, 3, 0]);
    assert_eq!(
        plan.ordered_fold.steps[0].weight_kind,
        AdapterWeightKind::Lora
    );
    assert_eq!(
        plan.ordered_fold.steps[1].weight_kind,
        AdapterWeightKind::Bora
    );
    assert_eq!(
        plan.ordered_fold.steps[2].weight_kind,
        AdapterWeightKind::Dora
    );
    assert_eq!(
        plan.ordered_fold.steps[2].commutativity,
        AdapterCommutativity::NonCommutativeOrdered
    );
}

#[test]
fn adapter_surface_routing_metadata_does_not_alter_capabilities_wire_schema() {
    let plain = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge);
    let with_routing = plain.clone().with_routing(CanonicalAdapterRouting::new(
        "flux1-candle",
        "transformer",
        flux1_canonical_alias_table(),
        true,
    ));
    assert_eq!(
        serde_json::to_value(&plain).unwrap(),
        serde_json::to_value(&with_routing).unwrap()
    );
}

#[test]
fn non_commutative_dora_and_bora_with_runtime_scales_are_structurally_refused_dec13() {
    let switchable = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge).with_routing(
        CanonicalAdapterRouting::new("wan-test", "transformer", wan_diffusers_alias_table(), true),
    );
    let residual =
        AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual).with_routing(
            CanonicalAdapterRouting::new("ltx-test", "transformer", ltx23_mlx_alias_table(), true),
        );
    let phased_spec = AdapterSpec::new(PathBuf::from("a.safetensors"), 1.0, AdapterKind::Lora)
        .with_pass_scales(vec![1.0, 0.5]);
    let uniform_spec = AdapterSpec::new(PathBuf::from("b.safetensors"), 1.0, AdapterKind::Lora);

    for (label, surface) in [("switchable", &switchable), ("residual", &residual)] {
        for kind in [AdapterWeightKind::Dora, AdapterWeightKind::Bora] {
            // 1. Entry with pass_scales
            let req_phased = AdapterInstallRequest::from_specs(
                label,
                std::slice::from_ref(&phased_spec),
                &[kind],
                false,
            );
            let err = resolve_adapter_install_policy(surface, &req_phased).unwrap_err();
            assert!(
                matches!(
                    err,
                    AdapterRoutingError::NonCommutativeRuntimeScalesUnsupported {
                        weight_kind,
                        ..
                    } if weight_kind == kind
                ),
                "{label} {kind:?} with pass_scales must fail with DEC-13 NonCommutativeRuntimeScalesUnsupported, got {err:?}"
            );
            let core_err: Error = err.into();
            assert!(matches!(core_err, Error::Unsupported(_)));

            // 2. Explicit feature needs_runtime_scales = true
            let req_feature = AdapterInstallRequest::from_specs(
                label,
                std::slice::from_ref(&uniform_spec),
                &[kind],
                true,
            );
            let err_feat = resolve_adapter_install_policy(surface, &req_feature).unwrap_err();
            assert!(
                matches!(
                    err_feat,
                    AdapterRoutingError::NonCommutativeRuntimeScalesUnsupported {
                        weight_kind,
                        ..
                    } if weight_kind == kind
                ),
                "{label} {kind:?} with needs_runtime_scales must fail structurally, got {err_feat:?}"
            );
        }
    }
}

#[test]
fn scail2_and_ideogram_alias_tables_preserve_native_stems_and_strip_model_prefix() {
    let empty = BTreeMap::new();

    // SCAIL-2 preserves native blocks.{i}.self_attn.{q,k,v,o} and blocks.{i}.ffn.{0,2}
    let scail2 = scail2_alias_table();
    assert_eq!(
        scail2
            .resolve_stem("diffusion_model.blocks.0.self_attn.q", &empty)
            .single_module(),
        Some("blocks.0.self_attn.q")
    );
    assert_eq!(
        scail2
            .resolve_stem("blocks.3.ffn.0", &empty)
            .single_module(),
        Some("blocks.3.ffn.0")
    );

    // Ideogram strips both model.diffusion_model. and bare model.
    let ideogram = ideogram_alias_table();
    assert_eq!(
        ideogram
            .resolve_stem("model.layers.0.attention.qkv", &empty)
            .single_module(),
        Some("layers.0.attention.qkv")
    );
    assert_eq!(
        ideogram
            .resolve_stem("model.diffusion_model.layers.0.attention.qkv", &empty)
            .single_module(),
        Some("layers.0.attention.qkv")
    );
}
