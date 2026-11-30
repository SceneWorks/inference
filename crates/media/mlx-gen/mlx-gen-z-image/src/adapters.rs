//! Z-Image adapter consumption (sc-2602). The model-specific piece is the key→module map (the
//! top-level `AdaptableHost for ZImageTransformer`, the Rust analog of the fork's `ZImageLoRAMapping`,
//! in `transformer.rs`); everything else — per-file LoKr/LoRA dispatch, LoRA-prefix detection,
//! stacking + mixed, and the strict no-silent-drop policy — is the shared core seam (sc-2534).

use mlx_gen::adapters::loader::{apply_adapters_with_policy, ApplyReport};
use mlx_gen::adapters::AdaptableHost;
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::Result;

/// Apply every adapter in `specs` onto a Z-Image transformer `host` (stacked, mixed LoRA/LoKr/DoRA/BoRA),
/// enforcing the Z-Image route's [`mlx_gen::gen_core::AdapterSurface`] install policy and deterministic
/// ordered fold (`WGT-3`, `DEC-13`).
pub fn apply_z_image_adapters(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    let surface = crate::model::route_turbo().structure.adapters;
    let (_plan, report) = apply_adapters_with_policy(host, &surface, "z_image", specs, false)?;
    Ok(report)
}
