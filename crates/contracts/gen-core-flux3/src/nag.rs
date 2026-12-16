//! Request pricing of FLUX 3 Image Klein NAG on both backends (SW-7522).
//!
//! The default [`gen_core::nag_request_workspace_bytes`] reads `req.width x req.height` and prices
//! every reference at that canvas. FLUX 3 renders neither: a request with references denoises at
//! [`references::request_plan`]'s output canvas (which `reference_output` may derive from the
//! first reference), and packs each reference at its own padded canvas, up to
//! [`references::MATCH_MAX_PIXELS`]. A 512x512 output with one 2048x2048 reference packs sixteen
//! times the rows the default prices. [`request_nag_workspace_bytes`] prices the same plan the
//! generate path resolves, so the admitted figure never falls short of the forward that runs.

use gen_core::{Capabilities, GenerationRequest, NagRequestShape, Result};

use crate::references;

/// Extra live bytes an active NAG request adds on FLUX 3 Image Klein, on either backend.
///
/// `Ok(None)` without an active NAG (absent, `phi` 0 or `alpha` 0), before any reference work. An
/// active request is priced at the canvas [`crate::GenerationParams::resolve`] denoises at (the
/// reference plan's output canvas, else the request's own) and the plan's exact packed reference
/// rows ([`references::ReferencePlan::conditioning_tokens`]). A request the provider refuses
/// (its NAG policy, its references, its layout) returns that refusal.
pub fn request_nag_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
) -> Result<Option<u64>> {
    if !capabilities
        .resolve_nag(req)?
        .is_some_and(|config| config.is_active())
    {
        return Ok(None);
    }
    gen_core::nag_request_workspace_bytes(capabilities, req, request_nag_shape(req)?)
}

/// The geometry one guided FLUX 3 forward runs at: the resolved canvas and the exact packed
/// reference rows of [`references::request_plan`], the plan the generate path renders.
pub fn request_nag_shape(req: &GenerationRequest) -> Result<NagRequestShape> {
    let (canvas, reference_tokens) = match references::request_plan(req)? {
        Some(plan) => (plan.output.canvas, plan.conditioning_tokens),
        None => ((req.width, req.height), 0),
    };
    Ok(NagRequestShape::of(req)
        .with_canvas(canvas.0, canvas.1)
        .with_reference_tokens(reference_tokens))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{flux3_nag_capability, FLUX3_NAG_WORKSPACE};
    use gen_core::{Conditioning, FamilyExtensions, Flux3Extension, Image, NagConfig};

    fn caps(flow_map: bool) -> Capabilities {
        Capabilities {
            nag: Some(flux3_nag_capability(flow_map)),
            ..Capabilities::default()
        }
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn reference(width: u32, height: u32) -> Conditioning {
        Conditioning::Reference {
            image: Image {
                width,
                height,
                pixels: vec![0; width as usize * height as usize * 3],
            },
            strength: None,
        }
    }

    fn request(nag: Option<NagConfig>, conditioning: Vec<Conditioning>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "a fox".into(),
            width: 512,
            height: 512,
            count: 1,
            conditioning,
            ..Default::default()
        };
        req.features.nag = nag;
        req
    }

    fn workspace(width: u32, height: u32, references: u64) -> u64 {
        workspace_batch(width, height, 1, references)
    }

    fn workspace_batch(width: u32, height: u32, batch: u32, references: u64) -> u64 {
        FLUX3_NAG_WORKSPACE.incremental_workspace_bytes(
            width,
            height,
            batch,
            u64::from(FLUX3_NAG_WORKSPACE.max_edit_text_tokens),
            u64::from(FLUX3_NAG_WORKSPACE.max_text_tokens),
            references,
        )
    }

    /// A small output with one large reference packs the reference at its own 2048x2048 canvas:
    /// 16384 rows, sixteen times the one-reference-at-the-canvas bound the default prices.
    ///
    /// *Mutation that reds this:* pricing through `NagRequestShape::of(req)` (no exact rows).
    #[test]
    fn a_large_reference_on_a_small_output_prices_its_own_packed_rows() {
        let caps = caps(true);
        let req = request(Some(active()), vec![reference(2048, 2048)]);
        let plan = references::request_plan(&req).unwrap().unwrap();
        assert_eq!(plan.output.canvas, (512, 512));
        assert_eq!(plan.conditioning_tokens, 128 * 128);

        let price = request_nag_workspace_bytes(&caps, &req).unwrap().unwrap();
        assert_eq!(price, workspace(512, 512, 128 * 128));
        let default = gen_core::nag_request_workspace_bytes(&caps, &req, NagRequestShape::of(&req))
            .unwrap()
            .unwrap();
        assert_eq!(default, workspace(512, 512, 32 * 32));
        assert!(price > default, "{price} must exceed the default {default}");
    }

    /// `reference_output` with neither side set derives the canvas from the first reference;
    /// several references each pack at their own crop.
    ///
    /// *Mutation that reds this:* pricing at `req.width x req.height` instead of the plan canvas.
    #[test]
    fn a_reference_derived_canvas_prices_the_rendered_canvas_and_every_reference() {
        let caps = caps(true);
        let mut req = request(Some(active()), vec![reference(1000, 600)]);
        req.extensions = FamilyExtensions {
            flux3: Some(Flux3Extension {
                reference_output: Some(references::ReferenceOutputSize {
                    width: None,
                    height: None,
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let plan = references::request_plan(&req).unwrap().unwrap();
        assert_eq!(plan.output.canvas, (1008, 608));
        assert_ne!(plan.output.canvas, (req.width, req.height));
        assert_eq!(
            request_nag_workspace_bytes(&caps, &req).unwrap(),
            Some(workspace(1008, 608, (1008 / 16) * (608 / 16)))
        );

        // Two references: each packs at its own 16px crop of a <=1MP fit, priced exactly.
        req.conditioning.push(reference(256, 512));
        let plan = references::request_plan(&req).unwrap().unwrap();
        let rows = plan.conditioning_tokens;
        assert_eq!(rows, plan.memory_resources().unwrap().conditioning_tokens);
        assert_eq!(
            request_nag_workspace_bytes(&caps, &req).unwrap(),
            Some(workspace(plan.output.canvas.0, plan.output.canvas.1, rows))
        );
        // `count` is priced as the batch.
        req.count = 3;
        assert_eq!(
            request_nag_workspace_bytes(&caps, &req).unwrap(),
            Some(workspace_batch(
                plan.output.canvas.0,
                plan.output.canvas.1,
                3,
                rows
            ))
        );
    }

    /// Text-to-image prices the request canvas with no reference rows, as the default does.
    #[test]
    fn text_to_image_prices_the_request_canvas() {
        let caps = caps(true);
        let req = request(Some(active()), Vec::new());
        let price = request_nag_workspace_bytes(&caps, &req).unwrap();
        assert_eq!(
            price,
            Some(FLUX3_NAG_WORKSPACE.incremental_workspace_bytes(
                512,
                512,
                1,
                u64::from(FLUX3_NAG_WORKSPACE.max_text_tokens),
                u64::from(FLUX3_NAG_WORKSPACE.max_text_tokens),
                0,
            ))
        );
        assert_eq!(
            price,
            gen_core::nag_request_workspace_bytes(&caps, &req, NagRequestShape::of(&req)).unwrap()
        );
    }

    /// Absent, `phi` 0 and `alpha` 0 cost nothing, before any reference work: a malformed
    /// reference buffer the plan would refuse is never read.
    #[test]
    fn inactive_nag_is_none_before_any_reference_work() {
        let broken = Conditioning::Reference {
            image: Image {
                width: 64,
                height: 64,
                pixels: vec![0; 3],
            },
            strength: None,
        };
        assert!(references::request_plan(&request(None, vec![broken.clone()])).is_err());
        for flow_map in [true, false] {
            for nag in [
                None,
                Some(NagConfig {
                    phi: 0.0,
                    ..active()
                }),
                Some(NagConfig {
                    alpha: 0.0,
                    ..active()
                }),
            ] {
                let mut req = request(nag, vec![broken.clone()]);
                req.guidance = (!flow_map).then_some(1.0);
                assert_eq!(
                    request_nag_workspace_bytes(&caps(flow_map), &req).unwrap(),
                    None
                );
            }
        }
        // Active NAG on the broken reference surfaces the plan's refusal instead of a price.
        assert!(
            request_nag_workspace_bytes(&caps(true), &request(Some(active()), vec![broken]))
                .is_err()
        );
    }

    /// The base checkpoint's NAG policy (CFG must be off) is the refusal it would render with.
    #[test]
    fn base_with_cfg_on_refuses_active_nag() {
        let base = caps(false);
        let req = request(Some(active()), vec![reference(64, 64)]);
        assert!(request_nag_workspace_bytes(&base, &req).is_err());
        let mut cfg_off = req;
        cfg_off.guidance = Some(1.0);
        assert!(request_nag_workspace_bytes(&base, &cfg_off)
            .unwrap()
            .is_some());
    }
}
