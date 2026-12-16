//! The memory an active NAG request adds above the route's NAG-off peak, priced once from the
//! route's declared [`crate::NagCapability`] (SW-7522).
//!
//! Every memory figure a route admits with (memory evidence, a provider's own estimate, the
//! worker's reservation) is measured or derived with NAG off. An active NAG request adds the
//! negative text K/V the guided attention keeps, the packed branch outputs and the reducer; the
//! route declares that law as its [`crate::NagWorkspace`]. [`nag_request_workspace_bytes`] is the
//! one place a request is priced against it, so the shared admission check of every loaded
//! provider, a provider's own fit gate and the worker's reservation all read the same number.

use super::*;

/// The geometry a NAG request is priced at. [`Self::of`] reads the request; a caller that resolved
/// the geometry it actually renders (a rounded canvas, a defaulted clip length, an exact reference
/// row count) overrides it so the price matches the forward that runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NagRequestShape {
    pub width: u32,
    pub height: u32,
    /// Output frames on a video route; ignored on an image route. `None` prices one frame.
    pub frames: Option<u32>,
    /// Exact reference rows one guided forward packs beside the target. `None` derives an upper
    /// bound from the request: every memory reference at the canvas, plus the guided token frames
    /// of every packed reference clip on a video route.
    pub reference_tokens: Option<u64>,
    /// Rows of the positive caption the guided attention reads. `None` prices the declared cap:
    /// [`crate::NagWorkspace::max_edit_text_tokens`] when the request carries references, else
    /// [`crate::NagWorkspace::max_text_tokens`].
    pub positive_tokens: Option<u64>,
    /// Rows of the negative caption whose K/V the guided attention keeps. `None` prices
    /// [`crate::NagWorkspace::max_text_tokens`]. A route whose negative also carries image rows
    /// (vision pads of a grounded caption, or a negative prefix holding the references) sets it.
    pub negative_tokens: Option<u64>,
}

impl NagRequestShape {
    /// The request's own geometry.
    pub fn of(req: &GenerationRequest) -> Self {
        Self {
            width: req.width,
            height: req.height,
            frames: req.frames,
            reference_tokens: None,
            positive_tokens: None,
            negative_tokens: None,
        }
    }

    /// The canvas the route actually renders.
    pub fn with_canvas(mut self, width: u32, height: u32) -> Self {
        self.width = width;
        self.height = height;
        self
    }

    /// The clip length the route actually renders.
    pub fn with_frames(mut self, frames: u32) -> Self {
        self.frames = Some(frames);
        self
    }

    /// The exact reference rows, for example
    /// [`crate::MemoryReferenceResourceFacts::conditioning_tokens`].
    pub fn with_reference_tokens(mut self, tokens: u64) -> Self {
        self.reference_tokens = Some(tokens);
        self
    }

    /// The rows the positive caption actually carries, when the route knows them exactly or they
    /// exceed the declared cap.
    pub fn with_positive_tokens(mut self, tokens: u64) -> Self {
        self.positive_tokens = Some(tokens);
        self
    }

    /// The rows the negative caption actually carries, for a route whose negative holds more than
    /// the text cap (image pads, reference rows).
    pub fn with_negative_tokens(mut self, tokens: u64) -> Self {
        self.negative_tokens = Some(tokens);
        self
    }
}

/// Extra live bytes `req` needs for its active NAG at `shape`, above the route's NAG-off peak.
///
/// `Ok(None)` when the request carries no active NAG (absent, `phi` 0 or `alpha` 0) or the route
/// declares no workspace. A request the route's NAG policy refuses returns that typed error.
///
/// Caption rows default to the declared caps: the positive caption at the edit cap when the request
/// carries references, the negative at the text cap, so the bound never falls short of a caption
/// the route accepts. A route whose captions carry image rows beyond those caps (a grounded negative
/// with vision pads, a negative prefix holding the references) sets them on the shape. `req.count` multiplies the price. A video route needs `shape.frames`: an
/// unset clip length is refused rather than priced as one frame.
pub fn nag_request_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
    shape: NagRequestShape,
) -> Result<Option<u64>> {
    let Some(config) = capabilities.resolve_nag(req)? else {
        return Ok(None);
    };
    if !config.is_active() {
        return Ok(None);
    }
    let Some(capability) = capabilities.nag else {
        return Ok(None);
    };
    let Some(workspace) = capability.workspace else {
        return Ok(None);
    };
    // A video route's target rows grow with its clip, and a route's default clip is the
    // provider's: pricing an unset length as one frame would fall short, so refuse it.
    if capability.video.is_some() && shape.frames.is_none() {
        return Err(Error::Msg(
            "a NAG video request is priced at its clip length: set frames, or price it through \
             the provider's own request_nag_workspace_bytes"
                .to_owned(),
        ));
    }
    let reference_tokens = shape.reference_tokens.unwrap_or_else(|| {
        request_reference_rows(&capability, &workspace, req, shape.width, shape.height)
    });
    let positive_tokens = shape.positive_tokens.unwrap_or_else(|| {
        u64::from(
            if req.memory_reference_count() > 0 || reference_tokens > 0 {
                workspace.max_edit_text_tokens
            } else {
                workspace.max_text_tokens
            },
        )
    });
    let negative_tokens = shape
        .negative_tokens
        .unwrap_or(u64::from(workspace.max_text_tokens));
    Ok(capability.incremental_workspace_bytes(
        shape.width,
        shape.height,
        shape.frames,
        req.count.max(1),
        positive_tokens,
        negative_tokens,
        reference_tokens,
    ))
}

/// Upper bound on the reference rows one guided forward packs beside the target: each memory
/// reference at the canvas and, on a video route, each packed reference clip's guided token frames.
fn request_reference_rows(
    capability: &crate::NagCapability,
    workspace: &crate::NagWorkspace,
    req: &GenerationRequest,
    width: u32,
    height: u32,
) -> u64 {
    let frame_rows = workspace.frame_target_rows(width, height);
    let images = u64::from(req.memory_reference_count()).saturating_mul(frame_rows);
    let clips = capability.video.map_or(0, |video| {
        req.conditioning
            .iter()
            .map(|conditioning| match conditioning {
                Conditioning::VideoClip { frames, .. }
                | Conditioning::ReferenceVideo { frames, .. } => video
                    .guided_token_frames(u32::try_from(frames.len()).unwrap_or(u32::MAX))
                    .saturating_mul(frame_rows),
                _ => 0,
            })
            .fold(0u64, u64::saturating_add)
    });
    images.saturating_add(clips)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NagCapability, NagConfig, NagVideoRows, NagWorkspace};

    const WORKSPACE: NagWorkspace = NagWorkspace {
        hidden_size: 64,
        intermediate_size: 128,
        text_embedding_width: 32,
        max_text_tokens: 16,
        max_edit_text_tokens: 24,
        activation_element_bytes: 2,
        image_patch_edge: 16,
    };

    fn capabilities(video: Option<NagVideoRows>) -> Capabilities {
        let mut capability = NagCapability::new(1.0, 1.0).with_workspace(WORKSPACE);
        if let Some(video) = video {
            capability = capability.with_video_rows(video);
        }
        Capabilities {
            nag: Some(capability),
            ..Capabilities::default()
        }
    }

    fn request(nag: Option<NagConfig>) -> GenerationRequest {
        let mut req = GenerationRequest {
            width: 64,
            height: 64,
            count: 1,
            guidance: Some(1.0),
            ..Default::default()
        };
        req.features.nag = nag;
        req
    }

    fn active() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        }
    }

    fn price(caps: &Capabilities, req: &GenerationRequest) -> Option<u64> {
        nag_request_workspace_bytes(caps, req, NagRequestShape::of(req)).unwrap()
    }

    #[test]
    fn active_nag_prices_the_declared_workspace() {
        let caps = capabilities(None);
        let bytes = price(&caps, &request(Some(active()))).expect("active NAG is priced");
        assert_eq!(
            bytes,
            WORKSPACE.incremental_workspace_bytes(64, 64, 1, 16, 16, 0)
        );
        assert!(bytes > 0);
    }

    #[test]
    fn nag_off_absent_or_undeclared_costs_nothing() {
        let caps = capabilities(None);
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
            assert_eq!(price(&caps, &request(nag)), None);
        }
        let undeclared = Capabilities {
            nag: Some(NagCapability::new(1.0, 1.0)),
            ..Capabilities::default()
        };
        assert_eq!(price(&undeclared, &request(Some(active()))), None);
    }

    #[test]
    fn a_route_without_nag_refuses_an_active_request() {
        let req = request(Some(active()));
        assert!(matches!(
            nag_request_workspace_bytes(&Capabilities::default(), &req, NagRequestShape::of(&req)),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn references_price_their_rows_and_the_edit_caption() {
        let caps = capabilities(None);
        let mut req = request(Some(active()));
        req.conditioning.push(Conditioning::Reference {
            image: crate::media::Image {
                width: 64,
                height: 64,
                pixels: vec![0; 64 * 64 * 3],
            },
            strength: None,
        });
        let rows = WORKSPACE.frame_target_rows(64, 64);
        assert_eq!(
            price(&caps, &req),
            Some(WORKSPACE.incremental_workspace_bytes(64, 64, 1, 24, 16, rows))
        );
        // An exact reference count from the caller replaces the derived bound.
        let exact = nag_request_workspace_bytes(
            &caps,
            &req,
            NagRequestShape::of(&req).with_reference_tokens(3),
        )
        .unwrap();
        assert_eq!(
            exact,
            Some(WORKSPACE.incremental_workspace_bytes(64, 64, 1, 24, 16, 3))
        );
    }

    #[test]
    fn the_resolved_canvas_replaces_the_request_geometry() {
        let caps = capabilities(None);
        let req = request(Some(active()));
        let larger = nag_request_workspace_bytes(
            &caps,
            &req,
            NagRequestShape::of(&req).with_canvas(128, 128),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            larger,
            WORKSPACE.incremental_workspace_bytes(128, 128, 1, 16, 16, 0)
        );
        assert!(larger > price(&caps, &req).unwrap());
    }

    /// A route whose captions carry image rows prices them exactly: the negative grows linearly with
    /// its rows, and the positive can be set below or above the declared cap.
    #[test]
    fn caption_rows_override_the_declared_caps() {
        let caps = capabilities(None);
        let req = request(Some(active()));
        let at = |shape: NagRequestShape| {
            nag_request_workspace_bytes(&caps, &req, shape)
                .unwrap()
                .unwrap()
        };
        let base = at(NagRequestShape::of(&req));
        assert_eq!(
            base,
            at(NagRequestShape::of(&req)
                .with_negative_tokens(u64::from(WORKSPACE.max_text_tokens)))
        );
        let negative = at(NagRequestShape::of(&req).with_negative_tokens(64));
        assert_eq!(
            negative,
            WORKSPACE.incremental_workspace_bytes(64, 64, 1, 16, 64, 0)
        );
        assert!(negative > base);
        let positive = at(NagRequestShape::of(&req).with_positive_tokens(40));
        assert_eq!(
            positive,
            WORKSPACE.incremental_workspace_bytes(64, 64, 1, 40, 16, 0)
        );
        assert_eq!(
            nag_request_workspace_bytes(
                &caps,
                &request(None),
                NagRequestShape::of(&req).with_negative_tokens(64)
            )
            .unwrap(),
            None
        );
    }

    #[test]
    fn video_routes_grow_with_the_clip_and_count() {
        let caps = capabilities(Some(NagVideoRows::new(4, 1)));
        let mut req = request(Some(active()));
        // No clip length: refused, never priced as one frame. NAG off still costs nothing.
        assert!(matches!(
            nag_request_workspace_bytes(&caps, &req, NagRequestShape::of(&req)),
            Err(Error::Msg(_))
        ));
        assert_eq!(price(&caps, &request(None)), None);
        req.frames = Some(17);
        let clip = price(&caps, &req).unwrap();
        let one_frame =
            nag_request_workspace_bytes(&caps, &req, NagRequestShape::of(&req).with_frames(1))
                .unwrap()
                .unwrap();
        assert!(clip > one_frame, "more guided token frames cost more");
        req.count = 2;
        assert_eq!(price(&caps, &req), Some(2 * clip));
    }
}
