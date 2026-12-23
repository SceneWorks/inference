use super::*;
use crate::BlockDraftHead;
use serde_json::json;

const BF16_HEADER: &str =
    include_str!("../../../../../llm/testdata/glimmer/draft/bf16.header.json");
const INT4_HEADER: &str =
    include_str!("../../../../../llm/testdata/glimmer/draft/int4.header.json");
const NVFP4_HEADER: &str =
    include_str!("../../../../../llm/testdata/glimmer/draft/nvfp4.header.json");
const INT4_INDEX: &str = include_str!("../../../../../llm/testdata/glimmer/draft/int4.index.json");
const NVFP4_INDEX: &str =
    include_str!("../../../../../llm/testdata/glimmer/draft/nvfp4.index.json");
const INT4_QUANT: &str = include_str!("../../../../../llm/testdata/glimmer/draft/int4.quant.json");
const NVFP4_QUANT: &str =
    include_str!("../../../../../llm/testdata/glimmer/draft/nvfp4.quant.json");

fn plan(tier: DraftTier) -> DraftPlan {
    let target = match tier {
        DraftTier::Bf16 => Variant::Bf16,
        DraftTier::Int4 => Variant::Int4,
        DraftTier::Nvfp4 => Variant::Nvfp4,
    };
    DraftPlan::new(target, DecodeBackend::CandleCuda, tier, &raw_config(tier)).unwrap()
}

fn raw_config(tier: DraftTier) -> Value {
    serde_json::from_str(tier.config()).unwrap()
}

fn exact_header(tier: DraftTier, text: &str) -> Vec<u8> {
    // These source fixtures preserve every original JSON byte except the final
    // safetensors space padding. Their SHA-256 verifies the restoration.
    let mut bytes = text.trim_end_matches('\n').as_bytes().to_vec();
    bytes.resize(tier.artifact().safetensors_header.size as usize, b' ');
    bytes
}

fn assert_file_fixture(tier: DraftTier, path: &str, bytes: &[u8]) {
    let identity = tier
        .artifact()
        .files
        .iter()
        .find(|file| file.path == path)
        .unwrap();
    assert_eq!(bytes.len() as u64, identity.size);
    assert_eq!(format!("{:x}", Sha256::digest(bytes)), identity.sha256);
}

#[test]
fn exact_target_pairings_are_backend_and_origin_specific() {
    use DecodeBackend::{CandleCpu, CandleCuda, CandleMetal, Mlx};
    use DraftTier::{Bf16, Int4, Nvfp4};
    let allowed = [
        (Variant::Bf16, Mlx, Bf16),
        (Variant::Bf16, CandleCuda, Bf16),
        (Variant::MlxQ8, Mlx, Bf16),
        (Variant::CandleQ8, CandleCuda, Bf16),
        (Variant::Int4, Mlx, Int4),
        (Variant::Int4, CandleCuda, Int4),
        (Variant::Nvfp4, CandleCuda, Nvfp4),
    ];
    for target in [
        Variant::Bf16,
        Variant::MlxQ8,
        Variant::CandleQ8,
        Variant::Int4,
        Variant::Nvfp4,
    ] {
        for backend in [Mlx, CandleCuda, CandleMetal, CandleCpu] {
            let expected = allowed
                .iter()
                .find(|(t, b, _)| *t == target && *b == backend)
                .map(|(_, _, d)| *d);
            assert_eq!(DraftTier::for_target(target, backend).ok(), expected);
            for tier in [Bf16, Int4, Nvfp4] {
                let result = DraftPlan::new(target, backend, tier, &raw_config(tier));
                if expected == Some(tier) {
                    let p = result.unwrap();
                    assert_eq!((p.target(), p.backend(), p.tier()), (target, backend, tier));
                } else {
                    assert!(matches!(result, Err(Error::Unsupported(_))));
                }
            }
        }
    }
}

#[test]
fn all_three_pinned_configs_use_the_shared_dflash2_geometry() {
    use DraftTier::*;
    for tier in [Bf16, Int4, Nvfp4] {
        let p = plan(tier);
        assert_file_fixture(tier, CONFIG, tier.config().as_bytes());
        let g = p.config();
        assert_eq!(g.format, crate::BlockDraftFormat::DFlash2);
        assert_eq!(g.verifier_family, Some(BlockDraftFamily::Glimmer));
        assert_eq!(g.num_target_layers, Some(52));
        assert_eq!(g.target_layer_ids, [1, 13, 25, 37, 49]);
        assert_eq!(g.tap_width(), 33280);
        assert_eq!(g.hidden_size, 6656);
        assert_eq!(g.intermediate_size, 19968);
        assert_eq!(g.num_hidden_layers, 5);
        assert_eq!(g.num_attention_heads, 32);
        assert_eq!(g.num_key_value_heads, 8);
        assert_eq!(g.head_dim, 128);
        assert_eq!(g.vocab_size, 202048);
        assert_eq!(g.rms_norm_eps, 1e-5);
        assert_eq!(g.rope_theta, 500000.);
        assert_eq!(g.sliding_window, Some(2048));
        assert_eq!(g.context_rows(), Some(2047));
        assert_eq!(g.block_size, 16);
        assert_eq!(g.max_depth(), 15);
        assert_eq!(g.mask_token_id, 201818);
        assert_eq!(g.head_topk, 16);
        assert_eq!(
            g.head,
            BlockDraftHead::DFlash2 {
                conv_kernel_size: 2,
                conv_group_size: 16,
                selector_rank: 256,
                causal: false,
                input_embedding_scale: 1.0,
                output_multiplier: 1.0,
                final_logit_softcapping: None,
            }
        );
        assert_eq!(
            raw_config(tier)["max_position_embeddings"],
            super::super::MAX_POSITION_EMBEDDINGS
        );
    }
}

#[test]
fn generic_shape_match_cannot_claim_glimmer_pairing() {
    let raw = raw_config(DraftTier::Bf16);
    let g = BlockDraftConfig::from_json(&raw).unwrap();
    let mut target = BlockDraftTarget {
        family: BlockDraftFamily::Glimmer,
        hidden_size: 6656,
        num_layers: 52,
        vocab_size: 202048,
        tokenizer_vocab: 202048,
    };
    assert!(!g.mismatches(&target).is_empty());
    let p = plan(DraftTier::Bf16);
    assert!(p.config().mismatches(&target).is_empty());
    target.family = BlockDraftFamily::Qwen35;
    assert!(!p.config().mismatches(&target).is_empty());
    target.family = BlockDraftFamily::Gemma4;
    assert!(!p.config().mismatches(&target).is_empty());
}

#[test]
fn changed_config_and_precision_fail_closed() {
    let config = raw_config(DraftTier::Bf16);
    let check = |raw: Value| {
        assert!(DraftPlan::new(Variant::Bf16, DecodeBackend::Mlx, DraftTier::Bf16, &raw).is_err());
    };
    for (key, changed) in [
        ("is_causal", json!(true)),
        ("num_key_value_heads", json!(2)),
        ("sliding_window", json!(4096)),
        ("dtype", json!("float16")),
        (
            "rope_parameters",
            json!({"rope_theta": 500000., "rope_type": "default", "use_fope": true}),
        ),
        ("new_unsupported_field", json!(true)),
    ] {
        let mut wrong = config.clone();
        wrong[key] = changed;
        check(wrong);
    }
    let mut wrong = config.clone();
    wrong["dflash_config"]["target_layer_ids"] = json!([0, 13, 25, 37, 49]);
    check(wrong);
    let mut wrong = config.clone();
    wrong["dflash_config"]["output_multiplier"] = json!(0.19611613513818404);
    check(wrong);
    let mut missing = config.clone();
    missing.as_object_mut().unwrap().remove("dflash_config");
    check(missing);
    check(raw_config(DraftTier::Int4));
    check(raw_config(DraftTier::Nvfp4));
    assert!(parse_json(br#"{"a":1,"a":2}"#).is_err());
}

#[test]
fn independently_captured_headers_match_all_tensor_keys_dtypes_shapes_and_offsets() {
    use DraftTier::*;
    for (tier, fixture, bytes, count) in [
        (Bf16, BF16_HEADER, 5_544_319_488, 81),
        (Int4, INT4_HEADER, 1_750_399_488, 153),
        (Nvfp4, NVFP4_HEADER, 1_870_207_632, 153),
    ] {
        let p = plan(tier);
        let artifact = tier.artifact();
        let header = exact_header(tier, fixture);
        p.validate_header(&header, artifact.weights().size).unwrap();
        assert_eq!(p.tensors().len(), count);
        assert_eq!(p.payload_bytes(), bytes);
        let dense: Vec<_> = p
            .tensors()
            .into_iter()
            .filter(|(_, (dtype, _))| *dtype == "BF16")
            .collect();
        assert_eq!(dense.len(), if tier == Bf16 { 81 } else { 45 });
    }
    let int4 = plan(Int4).tensors();
    assert_eq!(int4["fc.weight_packed"], ("U8", vec![6656, 16640]));
    assert_eq!(int4["fc.weight_offset"], ("F16", vec![6656, 130]));
    assert_eq!(
        int4["layers.4.self_attn.k_proj.weight_scale"],
        ("F16", vec![1024, 26])
    );
    let nvfp4 = plan(Nvfp4).tensors();
    assert_eq!(nvfp4["fc.weight"], ("U8", vec![6656, 16640]));
    assert_eq!(nvfp4["fc.weight_scale"], ("F8_E4M3", vec![6656, 2080]));
    assert_eq!(nvfp4["fc.weight_scale_2"], ("F32", vec![]));
    assert_eq!(
        nvfp4["candidate_selector.predecessor_codebook"],
        ("BF16", vec![202048, 256])
    );
}

#[test]
fn malformed_headers_do_not_pass_shape_or_source_checks() {
    let p = plan(DraftTier::Int4);
    let good: Value = serde_json::from_str(INT4_HEADER).unwrap();
    for (key, field, value) in [
        ("fc.weight_scale", "dtype", json!("BF16")),
        ("fc.weight_scale", "shape", json!([6656, 520])),
        ("fc.weight_packed", "data_offsets", json!([0, 1])),
    ] {
        let mut wrong = good.clone();
        wrong[key][field] = value;
        assert!(p.validate_header_layout(&wrong, p.payload_bytes()).is_err());
    }
    let mut missing = good.clone();
    missing.as_object_mut().unwrap().remove("fc.weight_offset");
    assert!(p
        .validate_header_layout(&missing, p.payload_bytes())
        .is_err());
    let mut extra = good.clone();
    extra["unknown.weight"] = good["fc.weight_packed"].clone();
    assert!(p.validate_header_layout(&extra, p.payload_bytes()).is_err());
    let entries = p.tensors();
    let first = entries.iter().next().unwrap();
    assert!(p
        .validate_tensors(
            entries
                .iter()
                .chain(std::iter::once(first))
                .map(|(n, (d, s))| (n.as_str(), *d, s.as_slice()))
        )
        .is_err());
    let mut raw = exact_header(DraftTier::Int4, INT4_HEADER);
    let len = DraftTier::Int4.artifact().weights().size;
    assert!(p.validate_header(&raw, len - 1).is_err());
    let last = raw.len() - 1;
    raw[last] = b'\n';
    // Ignorable JSON whitespace still changes the immutable header intent.
    assert!(p.validate_header(&raw, len).is_err());
    assert!(p
        .validate_header(&exact_header(DraftTier::Nvfp4, NVFP4_HEADER), len)
        .is_err());
}

#[test]
fn pinned_sidecars_and_indexes_preserve_original_quantization() {
    use DraftTier::*;
    for (tier, index, sidecar, quant) in [
        (Int4, INT4_INDEX, "packed_quant_config.json", INT4_QUANT),
        (Nvfp4, NVFP4_INDEX, "hf_quant_config.json", NVFP4_QUANT),
    ] {
        assert_file_fixture(tier, INDEX, index.as_bytes());
        assert_file_fixture(tier, sidecar, quant.as_bytes());
        let p = plan(tier);
        let mut map = parse_json(index.as_bytes()).unwrap();
        p.validate_index(&map).unwrap();
        map["weight_map"]["hidden_norm.weight"] = json!("other.safetensors");
        assert!(p.validate_index(&map).is_err());
    }
    let int4 = parse_json(INT4_QUANT.as_bytes()).unwrap();
    assert_eq!(int4["group_size"], 256);
    assert_eq!(int4["packing_order"], "low_nibble_even_col");
    assert_eq!(
        int4["activations"],
        "bfloat16 (unquantized; W4A16 weight-only)"
    );
    let fp4 = parse_json(NVFP4_QUANT.as_bytes()).unwrap();
    assert_eq!(fp4["quantization"]["group_size"], 16);
    assert_eq!(fp4["quantization"]["quant_algo"], "W4A16_NVFP4");
    assert!(fp4["quantization"]["kv_cache_quant_algo"].is_null());
}

#[test]
fn draft_probe_requires_original_sidecars_and_weight_size_before_pricing() {
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path();
    let probe = || probe_draft(Variant::Int4, DecodeBackend::CandleCuda, folder);
    std::fs::write(folder.join(CONFIG), DraftTier::Int4.config()).unwrap();
    assert!(probe().is_err());
    std::fs::write(folder.join(INDEX), INT4_INDEX).unwrap();
    let quant = folder.join("packed_quant_config.json");
    std::fs::write(&quant, vec![b' '; INT4_QUANT.len()]).unwrap();
    assert!(probe()
        .unwrap_err()
        .to_string()
        .contains("wrong Glimmer draft file digest"));
    std::fs::write(&quant, INT4_QUANT).unwrap();
    assert!(probe().is_err());
    std::fs::write(folder.join(WEIGHTS), b"short").unwrap();
    assert!(probe()
        .unwrap_err()
        .to_string()
        .contains("wrong Glimmer draft file size"));
}

#[test]
fn immutable_hub_sources_and_metadata_seals_reject_wrong_files() {
    use DraftTier::*;
    let expected = [
        (
            Bf16,
            "meta-models/Muse-Glimmer-1.5-30B-assistant",
            "f8417c127ef82fd30337acd210ea2a89c9f9f65c",
        ),
        (
            Int4,
            "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
            "1966a87abdb368b106ae19d1382667ecf6d0b928",
        ),
        (
            Nvfp4,
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant",
            "29586efd3008f8df8f0c6fd573ec283e3cd85e43",
        ),
    ];
    assert_eq!(OFFICIAL.drafts.len(), expected.len());
    let dir = tempfile::tempdir().unwrap();
    for (tier, repository, revision) in expected {
        let a = tier.artifact();
        assert_eq!(a.repository, repository);
        assert_eq!(a.revision, revision);
        assert_eq!(a.license, "apache-2.0");
        assert_eq!(
            a.license_and_usage_files
                .iter()
                .map(|f| f.path.as_str())
                .collect::<Vec<_>>(),
            ["LICENSE", "USAGE_POLICY.md"]
        );
        let folder = dir
            .path()
            .join(format!("models--{}", repository.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&folder).unwrap();
        verify_folder_identity(&folder, a).unwrap();
        let foreign = folder.parent().unwrap().join("foreign-revision");
        std::fs::create_dir_all(&foreign).unwrap();
        assert!(verify_folder_identity(&foreign, a).is_err());
        std::fs::write(folder.join("extra.safetensors"), b"foreign").unwrap();
        assert!(verify_folder_identity(&folder, a).is_err());
        std::fs::remove_file(folder.join("extra.safetensors")).unwrap();

        let path = folder.join(CONFIG);
        let identity = a.files.iter().find(|f| f.path == CONFIG).unwrap();
        let load = LoadSpec::dense("unused");
        let bytes = tier.config().as_bytes();
        std::fs::write(&path, bytes).unwrap();
        let seal = verify_file(&folder, identity, Some(&load)).unwrap();
        seal.ensure_unchanged().unwrap();
        std::fs::write(&path, b"short").unwrap();
        assert!(seal.ensure_unchanged().is_err());
        assert!(verify_file(&folder, identity, Some(&load)).is_err());
        let mut changed = bytes.to_vec();
        changed[0] = b'[';
        std::fs::write(&path, changed).unwrap();
        assert!(verify_file(&folder, identity, Some(&load)).is_err());
    }
}

#[test]
fn physical_load_groups_cover_every_tensor_and_full_noncausal_workspace() {
    for tier in [DraftTier::Bf16, DraftTier::Int4, DraftTier::Nvfp4] {
        let p = plan(tier);
        let mut tensors = p.tensors();
        let groups = p.load_groups();
        assert_eq!(groups.len(), 6);
        for (i, group) in groups.iter().enumerate() {
            let bytes: u64 = group
                .tensors
                .iter()
                .map(|name| {
                    if i < 5 {
                        assert!(name.starts_with(&format!("layers.{i}.")));
                    } else {
                        assert!(!name.starts_with("layers."));
                    }
                    let (dtype, shape) =
                        tensors.remove(name).expect("one physical load per tensor");
                    tensor_bytes(dtype, &shape)
                })
                .sum();
            assert_eq!(bytes, group.window);
        }
        assert!(tensors.is_empty());
        assert_eq!(
            p.payload_bytes(),
            groups.iter().map(|g| g.window).sum::<u64>()
        );
        assert!(p.load_bytes() > p.payload_bytes());
        // A short requested depth cannot shrink a trained noncausal block;
        // only the remaining generation budget does. Large budgets price the same 16 rows.
        let full = p.request_bytes(15).unwrap();
        assert_eq!(full, p.request_bytes(1024).unwrap());
        assert!(full > p.request_bytes(1).unwrap());
        assert!(full >= p.config().request_bytes(2047, 15, 15, 2).unwrap());
        assert_eq!(
            p.packed_matrices().len(),
            if tier == DraftTier::Bf16 { 0 } else { 36 }
        );
    }
}

#[test]
fn official_body_shapes_and_absolute_context_ceiling_fail_closed() {
    let p = plan(DraftTier::Bf16);
    let cfg = p.config();
    assert!(check_context_input(cfg, 0, &[1, 16385, 33280]).is_ok());
    assert!(check_block_input(cfg, 16385, &[1, 16, 6656]).is_ok());
    assert!(check_block_input(cfg, 16385, &[1, 2, 6656]).is_ok());
    for shape in [[1, 17, 6656], [1, 1, 6656], [2, 16, 6656], [1, 16, 33280]] {
        assert!(check_block_input(cfg, 0, &shape).is_err());
    }
    assert!(check_context_input(cfg, 0, &[1, 3, 6656]).is_err());
    assert!(check_context_input(cfg, -1, &[1, 3, 33280]).is_err());
    assert!(check_context_input(cfg, 1_048_576, &[1, 0, 33280]).is_ok());
    assert!(check_block_input(cfg, 1_048_560, &[1, 16, 6656]).is_ok());
    assert!(check_block_input(cfg, 1_048_561, &[1, 16, 6656]).is_err());
}
