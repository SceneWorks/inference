//! FLUX.2-klein adapter consumption (sc-2646). The model-specific piece is the key→module map (the
//! `AdaptableHost for Flux2Transformer` + block/attention/feed-forward/modulation hosts in
//! `transformer.rs`, the Rust analog of the fork's `Flux2LoRAMapping`); per-file LoKr/LoRA dispatch,
//! LoRA-prefix detection, stacking + mixed, and the strict no-silent-drop policy are the shared core
//! seam (sc-2534), exactly as Qwen (sc-2528) and Z-Image (sc-2602) use it. LoRA/LoKr are
//! **transformer-only** for FLUX.2 (the VAE + Qwen3 text encoder are not adapter targets); the same
//! `Flux2Transformer` serves both the txt2img and edit variants, so this serves both.

use mlx_gen::adapters::loader::{apply_adapters_with_policy, ApplyReport};
use mlx_gen::adapters::AdaptableHost;
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::Result;

/// Apply every adapter in `specs` onto a FLUX.2 transformer `host` (stacked, mixed LoRA/LoKr/DoRA/BoRA),
/// enforcing the FLUX.2 route's [`mlx_gen::gen_core::AdapterSurface`] install policy and deterministic
/// ordered fold (`WGT-3`, `DEC-13`).
pub fn apply_flux2_adapters(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    let surface = crate::config::Flux2Variant::Klein9b
        .route_record()
        .structure
        .adapters;
    let (_plan, report) =
        apply_adapters_with_policy(host, &surface, "flux2_klein_9b", specs, false)?;
    Ok(report)
}
