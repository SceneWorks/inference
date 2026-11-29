//! FLUX.1 (schnell + dev) adapter consumption (sc-2657). The model-specific piece is the key→module
//! map (the `AdaptableHost for FluxTransformer` + block/attention/feed-forward hosts in
//! `transformer.rs`, the Rust analog of the fork's `FluxLoRAMapping`); per-file LoKr/LoRA dispatch,
//! LoRA-prefix detection, kohya flattening (sc-2618), BFL/ComfyUI fused→split (sc-2743), stacking +
//! mixed, and the strict no-silent-drop policy are the shared core seam (sc-2534), exactly as Z-Image
//! (sc-2602), Qwen (sc-2528), and FLUX.2 (sc-2646) use it. LoRA/LoKr are **transformer-only** for
//! FLUX.1 (the VAE + T5/CLIP text encoders are not adapter targets); the same `FluxTransformer` serves
//! both schnell and dev, so this serves both variants.

use mlx_gen::adapters::loader::{apply_adapters_with_policy, ApplyReport};
use mlx_gen::adapters::AdaptableHost;
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::Result;

/// Apply every adapter in `specs` onto a FLUX.1 transformer `host` (stacked, mixed LoRA/LoKr/DoRA/BoRA),
/// enforcing the FLUX.1 route's [`mlx_gen::gen_core::AdapterSurface`] install policy and deterministic
/// ordered fold (`WGT-3`, `DEC-13`).
pub fn apply_flux_adapters(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    let surface = crate::config::FluxVariant::Dev
        .route_record()
        .structure
        .adapters;
    let (_plan, report) = apply_adapters_with_policy(host, &surface, "flux1", specs, false)?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::adapters::AdaptableLinear;
    use mlx_gen::runtime::AdapterKind;
    use mlx_gen::Error;
    use mlx_rs::Array;
    use std::collections::HashMap;

    struct MiniFluxHost {
        q: AdaptableLinear,
    }
    impl MiniFluxHost {
        fn new() -> Self {
            Self {
                q: AdaptableLinear::dense(
                    Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]),
                    None,
                ),
            }
        }
    }
    impl AdaptableHost for MiniFluxHost {
        fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
            match path {
                ["transformer_blocks", "0", "attn", "to_q"] => Some(&mut self.q),
                _ => None,
            }
        }
        fn adaptable_paths(&self) -> Vec<String> {
            vec!["transformer_blocks.0.attn.to_q".into()]
        }
    }

    #[test]
    fn production_apply_flux_adapters_refuses_phased_dora_and_executes_ordered_fold() {
        let tmp = tempfile::tempdir().unwrap();
        let dora_path = tmp.path().join("flux_dora.safetensors");
        let tensors = HashMap::from([
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_down.weight",
                Array::from_slice(&[0.5f32, -0.25], &[1, 2]),
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_up.weight",
                Array::from_slice(&[0.5f32, 0.75], &[2, 1]),
            ),
            (
                "transformer.transformer_blocks.0.attn.to_q.lora_magnitude_vector",
                Array::from_slice(&[3.0f32, 5.0], &[2]),
            ),
        ]);
        Array::save_safetensors(tensors, None, &dora_path).unwrap();

        let phased = AdapterSpec::new(dora_path.clone(), 1.0, AdapterKind::Lora)
            .with_pass_scales(vec![1.0, 0.5]);
        let mut h = MiniFluxHost::new();
        let err = apply_flux_adapters(&mut h, &[phased]).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(_)),
            "production apply_flux_adapters must refuse phased DoRA (DEC-13), got {err:?}"
        );

        let uniform = AdapterSpec::new(dora_path, 1.0, AdapterKind::Lora);
        let mut h2 = MiniFluxHost::new();
        let rep = apply_flux_adapters(&mut h2, &[uniform]).unwrap();
        assert_eq!(rep.applied, 1);
    }
}
