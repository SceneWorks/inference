//! Adapter key normalization onto the Wan and VACE module spellings, backed by pure-data
//! `gen_core::adapter_routing::families` alias tables (`WGT-3`, `SW-6994`).

use std::collections::BTreeMap;

use mlx_gen::gen_core::adapter_routing::{families, AdapterResolution};

/// Normalize a LoRA module path to the Wan checkpoint's naming (`wan_mlx_native_alias_table`).
///
/// Public so a Wan-family host whose DiT reuses [`crate::WanTransformer`] verbatim can normalize
/// LoRA keys through it before delegating to the inner Wan host (Krea Realtime did, sc-15015, until
/// its SW-F407 retirement).
pub fn normalize_wan_key(key: &str) -> String {
    let table = families::wan_mlx_native_alias_table();
    match table.resolve_stem(key, &BTreeMap::new()) {
        AdapterResolution::Matched(mut targets) if targets.len() == 1 => {
            targets.pop().unwrap().canonical_module
        }
        _ => key.to_string(),
    }
}

/// Normalize a LoRA module path to the **diffusers** Wan-VACE checkpoint's naming
/// (`wan_diffusers_alias_table`, sc-3439).
pub(crate) fn normalize_vace_key(key: &str) -> String {
    let table = families::wan_diffusers_alias_table();
    match table.resolve_stem(key, &BTreeMap::new()) {
        AdapterResolution::Matched(mut targets) if targets.len() == 1 => {
            targets.pop().unwrap().canonical_module
        }
        _ => key.to_string(),
    }
}

/// Canonical [`AdapterSurface`] for `wan_vace` (`REG-1`, `WGT-3`).
pub(crate) fn vace_adapter_surface() -> mlx_gen::gen_core::AdapterSurface {
    mlx_gen::gen_core::AdapterSurface::lora_and_lokr(
        mlx_gen::gen_core::AdapterInstallPolicy::FusedMerge,
    )
    .with_routing(mlx_gen::gen_core::CanonicalAdapterRouting::new(
        "wan-vace-mlx",
        "transformer",
        families::wan_diffusers_alias_table(),
        false,
    ))
}
