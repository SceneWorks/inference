//! Normalized Attention Guidance on the MLX Wan routes (SW-7522).
//!
//! The routes declare NAG through [`gen_core_family::wan_nag`]: the text cross-attention of every
//! block reads the positive caption followed by the request's negative caption, and only the
//! generated video tokens are guided ([`crate::transformer::WanCrossNag`]). CFG is off while NAG is
//! active. Capability, request validation, the NAG workspace and the execution receipt all derive
//! from the declared capability.

use mlx_gen::gen_core::{self, ModelDescriptor};
use mlx_gen::GenerationRequest;

/// NAG on the TI2V-5B route: the shared route declaration both backends make.
pub fn ti2v_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_ti2v_5b_nag_capability()
}

/// NAG on the T2V-A14B route: each expert projects the negative prompt itself and holds its own
/// negative K/V only while it runs.
pub fn a14b_t2v_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_a14b_t2v_nag_capability()
}

/// NAG on the I2V-A14B route.
pub fn a14b_i2v_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_a14b_i2v_nag_capability()
}

/// NAG on the Wan-VACE route: the base stack is a 14B Wan DiT.
pub fn vace_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_vace_nag_capability()
}

/// NAG on the VACE-Fun A14B route: the experts never hold their negative context at the same time.
pub fn vace_fun_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_vace_fun_nag_capability()
}

/// The extra denoise bytes an active NAG request needs on a Wan route: the route's declared
/// workspace (the negative text K/V every block keeps, the packed branch outputs and the reducer)
/// at the canvas and generated clip length the denoise runs. 0 without active NAG. The fit gate
/// ([`crate::pipeline::preflight_denoise_memory_guard`]) and the admission estimate add it to the
/// NAG-off denoise peak, so a guided request is priced before any weight loads.
pub(crate) fn denoise_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    width: u32,
    height: u32,
    generated_frames: usize,
) -> gen_core::Result<u64> {
    Ok(wan_nag_workspace_bytes(descriptor, req, width, height, generated_frames)?.unwrap_or(0))
}

/// The route's declared NAG workspace for `req` at the canvas and generated clip length the
/// denoise runs; `None` without active NAG. The one pricing core behind both the fit gate
/// ([`denoise_nag_workspace_bytes`]) and every MLX Wan provider's
/// `Generator::request_nag_workspace_bytes`, so the admitted price and the gated price cannot
/// drift.
pub(crate) fn wan_nag_workspace_bytes(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    width: u32,
    height: u32,
    generated_frames: usize,
) -> gen_core::Result<Option<u64>> {
    let frames = u32::try_from(generated_frames).unwrap_or(u32::MAX);
    gen_core::nag_request_workspace_bytes(
        &descriptor.capabilities,
        req,
        gen_core::NagRequestShape::of(req)
            .with_canvas(width, height)
            .with_frames(frames),
    )
}

/// The NAG receipt of a finished Wan render: the resolved controls and the executed steps.
pub(crate) fn nag_execution_report(
    descriptor: &ModelDescriptor,
    req: &GenerationRequest,
    steps: usize,
) -> gen_core::Result<Option<gen_core::NagExecutionReport>> {
    Ok(descriptor
        .capabilities
        .resolve_nag(req)?
        .filter(|_| steps > 0)
        .map(|config| config.execution_report(steps as u32)))
}

/// The patched grid frames of `pins` (latent frame, strength) that carry clean conditioning: those
/// rows stay unguided.
pub(crate) fn pinned_grid_frames(pins: &[(usize, f32)], temporal_patch: usize) -> Vec<usize> {
    let mut frames: Vec<usize> = pins
        .iter()
        .filter(|(_, strength)| *strength > 0.0)
        .map(|&(latent, _)| latent / temporal_patch.max(1))
        .collect();
    frames.sort_unstable();
    frames.dedup();
    frames
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core::nag::NagSpan;

    fn nag_request(guidance: Option<f32>) -> GenerationRequest {
        GenerationRequest {
            prompt: "a cat walking across a sunny garden".into(),
            guidance,
            steps: Some(2),
            features: gen_core::FeatureParams {
                nag: Some(gen_core::NagConfig {
                    negative_prompt: "blurry, distorted".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    /// SW-7522: every MLX Wan route declares NAG through its denoiser binding with the shared route
    /// declaration (the same one the Candle provider of the route declares): the route's own
    /// default guidance and a workspace that counts every token frame; requests resolve it only with CFG off, PAG is refused, phi 0 or alpha 0 is a
    /// bypass, and the receipt reports the executed steps.
    #[test]
    fn wan_routes_declare_nag_and_refuse_cfg_and_pag() {
        use gen_core_family::wan_nag;
        for (route, capability) in [
            (
                crate::model::route_ti2v(),
                wan_nag::wan_ti2v_5b_nag_capability(),
            ),
            (
                crate::model::route_t2v_14b(),
                wan_nag::wan_a14b_t2v_nag_capability(),
            ),
            (
                crate::model::route_i2v_14b(),
                wan_nag::wan_a14b_i2v_nag_capability(),
            ),
            (
                crate::model_vace::route_vace(),
                wan_nag::wan_vace_nag_capability(),
            ),
            (
                crate::model_vace::route_vace_fun(),
                wan_nag::wan_vace_fun_nag_capability(),
            ),
        ] {
            let route_default = route.defaults.guidance;
            let descriptor = route.compute_descriptor();
            let id = descriptor.id;
            let capabilities = &descriptor.capabilities;
            assert_eq!(capabilities.nag, Some(capability), "{id}");
            assert_eq!(
                Some(capability.default_guidance),
                route_default,
                "{id}: the declared default is the route default"
            );
            assert!(
                capabilities.nag.unwrap().workspace.is_some(),
                "{id} prices the NAG workspace"
            );
            assert_eq!(
                capability.video,
                Some(wan_nag::WAN_VIDEO_ROWS),
                "{id} counts every token frame"
            );
            let on = nag_request(Some(1.0));
            assert!(capabilities.resolve_nag(&on).unwrap().is_some(), "{id}");
            assert!(
                capabilities.resolve_nag(&nag_request(Some(4.0))).is_err(),
                "{id}: NAG with CFG on is refused"
            );
            assert!(
                capabilities.resolve_nag(&nag_request(None)).is_err(),
                "{id}: the route default is CFG"
            );
            let mut pag = nag_request(Some(1.0));
            pag.features.pag = Some(gen_core::PagConfig {
                scale: 1.5,
                ..Default::default()
            });
            assert!(capabilities.resolve_nag(&pag).is_err(), "{id}");
            for off in [
                |config: &mut gen_core::NagConfig| config.phi = 0.0,
                |config: &mut gen_core::NagConfig| config.alpha = 0.0,
            ] {
                let mut request = nag_request(Some(1.0));
                off(request.features.nag.as_mut().unwrap());
                assert!(
                    capabilities.resolve_nag(&request).unwrap().is_none(),
                    "{id}"
                );
            }
            let plain = GenerationRequest {
                features: gen_core::FeatureParams::default(),
                ..nag_request(Some(4.0))
            };
            assert!(capabilities.resolve_nag(&plain).unwrap().is_none(), "{id}");
            assert_eq!(
                nag_execution_report(&descriptor, &on, 2)
                    .unwrap()
                    .map(|report| report.active_steps),
                Some(2),
                "{id} reports the executed NAG steps"
            );
            assert!(nag_execution_report(&descriptor, &plain, 2)
                .unwrap()
                .is_none());
        }
    }

    /// SW-7522: the TI2V-5B pins with a non-zero strength become unguided grid frames; the rest of
    /// the video is guided.
    #[test]
    fn ti2v_pins_leave_their_frames_unguided() {
        assert_eq!(pinned_grid_frames(&[], 1), Vec::<usize>::new());
        assert_eq!(pinned_grid_frames(&[(0, 1.0)], 1), vec![0]);
        assert_eq!(
            pinned_grid_frames(&[(2, 0.5), (0, 1.0), (1, 0.0)], 1),
            vec![0, 2],
            "a zero-strength pin conditions nothing and stays guided"
        );
        let frames = pinned_grid_frames(&[(0, 1.0), (2, 1.0)], 1);
        assert_eq!(
            gen_core_family::wan_nag::video_query_spans(3, 4, |f| frames.contains(&f)),
            vec![NagSpan::shared(4), NagSpan::target(4), NagSpan::shared(4)]
        );
    }
}
