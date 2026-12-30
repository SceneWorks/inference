//! Shape and storage admission only. These tests allocate no MLX arrays.
use super::{check_layout, dispatch_rows, precision::check_blocks};
use core_llm::nemochonk::Config;
use mlx_rs::Dtype;

#[test]
fn packed_banks_reject_expanded_rows_and_offload_layout_changes() {
    let config = Config::parse(include_bytes!(
        "../../../../../../contracts/core-llm/src/nemochonk/config/params.json"
    ))
    .unwrap();
    let spec = config.tensors();
    let key = "layers.5.experts.511.w1.weight";
    let packed = &spec[key];
    check_layout(key, packed, Dtype::Uint8, &[4096, 384]).unwrap();
    assert!(check_layout(key, packed, Dtype::Uint8, &[4096, 768]).is_err());
    assert!(check_layout(key, packed, Dtype::Bfloat16, &[4096, 384]).is_err());
    assert!(check_layout(key, packed, Dtype::Uint8, &[384, 4096]).is_err());
    let key = "layers.5.experts.511.w1.weight_scale";
    check_layout(key, &spec[key], Dtype::Uint8, &[4096, 24]).unwrap();
    assert!(check_layout(key, &spec[key], Dtype::Float32, &[4096, 24]).is_err());
    let key = "layers.5.attention.wq.qscale_weight";
    check_layout(key, &spec[key], Dtype::Float32, &[4096, 96]).unwrap();
    assert!(check_layout(key, &spec[key], Dtype::Uint8, &[4096, 96]).is_err());
}

#[test]
fn expert_dispatch_rejects_wrong_fanout_and_unbounded_tiles() {
    for t in [1, 128] {
        assert_eq!(dispatch_rows(&[t, 768], &[t, 10]).unwrap(), t);
    }
    for (x, ids) in [
        ([0, 768], [0, 10]),
        ([129, 768], [129, 10]),
        ([2, 3072], [2, 10]),
        ([2, 768], [1, 10]),
        ([2, 768], [2, 9]),
    ] {
        assert!(dispatch_rows(&x, &ids).is_err());
    }
}

#[test]
fn activation_groups_never_cross_rows() {
    check_blocks(&[2, 10, 4096], 32).unwrap();
    check_blocks(&[32, 4, 128], 128).unwrap();
    // Total elements divide by 32 but two rows would share each exponent.
    assert!(check_blocks(&[2, 16], 32).is_err());
    assert!(check_blocks(&[32], 0).is_err());
    assert!(check_blocks(&[], 32).is_err());
    assert!(check_blocks(&[1, 0], 32).is_err());
}
