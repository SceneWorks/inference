//! Normalized Attention Guidance on the MLX Wan routes (SW-7522).
//!
//! The routes declare NAG through [`gen_core_family::wan_nag`]: the text cross-attention of every
//! block reads the positive caption followed by the request's negative caption, and only the
//! generated video tokens are guided ([`crate::transformer::WanCrossNag`]). CFG is off while NAG is
//! active. Capability, request validation, the NAG workspace and the execution receipt all derive
//! from the declared capability.

use mlx_gen::gen_core::{self, ModelDescriptor};
use mlx_gen::GenerationRequest;

/// Route default guidance of the TI2V-5B (`RouteDefaults::guidance`).
pub const TI2V_DEFAULT_GUIDANCE: f32 = 5.0;
/// Route default guidance of the T2V-A14B.
pub const T2V_14B_DEFAULT_GUIDANCE: f32 = 4.0;
/// Route default guidance of the I2V-A14B.
pub const I2V_14B_DEFAULT_GUIDANCE: f32 = 3.5;
/// Route default guidance of Wan-VACE and VACE-Fun A14B.
pub const VACE_DEFAULT_GUIDANCE: f32 = 5.0;

/// NAG on the TI2V-5B route.
pub fn ti2v_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_nag_capability(
        TI2V_DEFAULT_GUIDANCE,
        gen_core_family::wan_nag::WAN_TI2V_5B_NAG_WORKSPACE,
    )
}

/// NAG on an A14B (dual-expert) route: each expert projects the negative prompt itself and holds
/// its own negative K/V only while it runs.
pub fn a14b_nag_capability(default_guidance: f32) -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_nag_capability(
        default_guidance,
        gen_core_family::wan_nag::WAN_14B_NAG_WORKSPACE,
    )
}

/// NAG on a VACE route: the base stack is a 14B Wan DiT; the A14B VACE-Fun experts never hold
/// their negative context at the same time.
pub fn vace_nag_capability() -> gen_core::NagCapability {
    gen_core_family::wan_nag::wan_nag_capability(
        VACE_DEFAULT_GUIDANCE,
        gen_core_family::wan_nag::WAN_14B_NAG_WORKSPACE,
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

    /// SW-7522: every MLX Wan route declares NAG through its denoiser binding, with a priced
    /// workspace; requests resolve it only with CFG off, PAG is refused, phi 0 or alpha 0 is a
    /// bypass, and the receipt reports the executed steps.
    #[test]
    fn wan_routes_declare_nag_and_refuse_cfg_and_pag() {
        for (descriptor, capability) in [
            (crate::model::descriptor(), ti2v_nag_capability()),
            (
                crate::model::descriptor_t2v_14b(),
                a14b_nag_capability(T2V_14B_DEFAULT_GUIDANCE),
            ),
            (
                crate::model::descriptor_i2v_14b(),
                a14b_nag_capability(I2V_14B_DEFAULT_GUIDANCE),
            ),
            (crate::model_vace::descriptor_vace(), vace_nag_capability()),
            (
                crate::model_vace::descriptor_vace_fun(),
                vace_nag_capability(),
            ),
        ] {
            let id = descriptor.id;
            let capabilities = &descriptor.capabilities;
            assert_eq!(capabilities.nag, Some(capability), "{id}");
            assert!(
                capabilities.nag.unwrap().workspace.is_some(),
                "{id} prices the NAG workspace"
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
