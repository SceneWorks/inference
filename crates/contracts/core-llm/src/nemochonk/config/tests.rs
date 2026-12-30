use super::*;
use serde_json::json;
use sha2::{Digest, Sha256};

const PARAMS: &[u8] = include_bytes!("params.json");

#[test]
fn dispatch_requires_exact_parameters_for_admission() {
    let value: Value = serde_json::from_slice(PARAMS).unwrap();
    assert!(Config::recognizes(&value));
    assert_eq!(
        Config::from_value(&value).unwrap(),
        Config::parse(PARAMS).unwrap()
    );
    assert!(!Config::recognizes(&json!({"moe": {}, "dsa": {}})));
    let mut short = value.clone();
    short.as_object_mut().unwrap().remove("norm_eps");
    assert!(Config::recognizes(&short));
    assert!(Config::from_value(&short).is_err());
    let mut changed = value;
    changed["mtp"]["dsa"]["fp8_kv_cache"] = json!(true);
    assert!(Config::from_value(&changed).is_err());
    assert!(Config::parse(&[PARAMS, b" "].concat()).is_err());
}

#[test]
fn hybrid_schedule_and_packed_geometry_match_publisher() {
    let config = Config::parse(PARAMS).unwrap();
    let attention: Vec<_> = config
        .layers()
        .iter()
        .enumerate()
        .filter_map(|(i, op)| (*op == Layer::SparseAttention).then_some(i))
        .collect();
    assert_eq!(attention, [5, 12, 21, 30, 39, 48, 57, 64]);
    let tensors = config.tensors();
    let expert = &tensors["layers.5.experts.511.w1.weight"];
    assert_eq!(expert.shape, [4096, 384]);
    assert_eq!(expert.logical_shape(), [4096, 768]);
    assert_eq!(
        tensors["layers.5.experts.511.w1.weight_scale"].logical_shape(),
        [4096, 24]
    );
    assert_eq!(
        tensors["mtp_layers.0.experts.511.w2.weight"].logical_shape(),
        [768, 4096]
    );
    assert!(!tensors.contains_key("mtp_layers.1.ffn_norm.weight"));
    assert!(!tensors.contains_key("layers.6.gate.weight"));
    assert_eq!(tensors["mtp_linear.qscale_weight"].shape, [3072, 192]);
    assert_eq!(tensors["layers.0.attention.wk.weight"].shape, [9216, 3072]);
    assert_eq!(
        tensors["vision_encoder.patch_conv.weight"].shape,
        [2048, 3, 14, 14]
    );
    // Independent digest of all four publisher header ranges. Sort by key and
    // hash each name, physical dtype and compact JSON shape as a TSV record.
    let mut digest = Sha256::new();
    for (name, spec) in &tensors {
        digest.update(format!(
            "{name}\t{}\t{}\n",
            spec.dtype,
            serde_json::to_string(&spec.shape).unwrap()
        ));
    }
    assert_eq!(tensors.len(), 60861);
    assert_eq!(
        format!("{:x}", digest.finalize()),
        "addd730de92f8698c5caaeac9064a9a97b851fac95d36ed34da439bacd2f0afe"
    );
}
