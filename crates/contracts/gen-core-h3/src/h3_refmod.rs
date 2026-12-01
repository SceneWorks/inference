//! **MiniMax-H3 RefMods on the H3 request path** (SW-6056), shared by both engines and the
//! admission pricers.
//!
//! The format, latent type, arithmetic and extractor contract live in [`gen_core::refmod`]
//! (re-exported as [`crate::refmod`]). This module owns the two H3-specific halves:
//!
//! * **request resolution** — [`request_refmods`] turns a request's
//!   [`Conditioning::RefModLatent`] stack plus its request-level
//!   [`RefModComposition`] (SW-6059: copies, signed axes, retention, scramble, frame curves) into the
//!   validated [`RefModReference`] blocks the engines pack and the pricers count, dropping zero
//!   contribution and refusing a combination this engine does not implement; [`request_step_curve`]
//!   is the denoising-step curve both engines re-mix condition rows by;
//! * **extraction source preparation** — [`prepare_encode_sources`] resizes the ordered source
//!   images exactly as upstream's `encode` mode does before the VAE sees them (it needs the `image`
//!   crate, which gen-core deliberately does not depend on).
//!
//! # Task resolution
//!
//! A request carrying a non-zero-strength RefMod is a **`ref2va`** request and renders on the
//! reference checkpoint (upstream's fixture workflow uses the Ref2VA checkpoint). A RefMod at
//! strength 0 is removed — it injects no tokens, so a request whose only conditioning is
//! zero-strength RefMods renders exactly as without them (`t2va`).
//!
//! RefMods together with `fl2va` first/last-frame keyframes are **refused**, not silently re-tasked:
//! upstream applies RefMods on the fl2va checkpoint too, but that packing (keyframe anchor rows plus
//! reference rows on `transformer/`) is not implemented by this engine.

use gen_core::refmod::{
    resolve_composition, RefModComposition, RefModEntryOptions, RefModLatentTensor,
    RefModResolution, RefModStackEntry, REFMOD_LATENT_CHANNELS,
};
use gen_core::{Conditioning, Error, GenerationRequest, Image, Result};

pub use crate::h3_reference::RefModReference;

/// Every `(latent, strength, options)` stack row the request carries, in request order,
/// regardless of strength.
pub fn request_refmod_entries(
    conditioning: &[Conditioning],
) -> impl Iterator<Item = (&RefModLatentTensor, f32, &RefModEntryOptions)> {
    conditioning.iter().filter_map(|c| match c {
        Conditioning::RefModLatent {
            latent,
            strength,
            options,
        } => Some((latent, *strength, options)),
        _ => None,
    })
}

/// Whether the request carries any RefMod at all (zero strength included).
pub fn has_refmods(conditioning: &[Conditioning]) -> bool {
    request_refmod_entries(conditioning).next().is_some()
}

/// The request-level RefMod composition a [`GenerationRequest`] carries
/// (`extensions.h3.refmods`), if any.
pub fn request_composition(req: &GenerationRequest) -> Option<&RefModComposition> {
    req.extensions
        .h3
        .as_ref()
        .and_then(|h3| h3.refmods.as_ref())
}

/// The request's resolved composition ([`gen_core::refmod::resolve_composition`]): the effective
/// blocks in packed order (copies expanded, axis sides selected, scramble applied, retention and
/// strength combined, zero contribution removed) and their expanded token total. Every latent is
/// checked against the H3 geometry and RefMods beside keyframes are refused with an actionable
/// error. `composition` is the request-level half (`None` = identity).
pub fn request_refmod_resolution(
    conditioning: &[Conditioning],
    composition: Option<&RefModComposition>,
) -> Result<RefModResolution> {
    let has_keyframes = conditioning
        .iter()
        .any(|c| matches!(c, Conditioning::Keyframe { .. }));
    let mut entries = Vec::new();
    for (i, (latent, strength, options)) in request_refmod_entries(conditioning).enumerate() {
        if has_keyframes {
            return Err(Error::Unsupported(
                "minimax-h3: RefMods cannot be combined with first/last-frame keyframes yet — \
                 keyframes run the fl2va task and RefMods are packed as ref2va reference rows; \
                 remove the keyframes or the RefMods"
                    .into(),
            ));
        }
        if latent.channels() != REFMOD_LATENT_CHANNELS {
            return Err(Error::Msg(format!(
                "minimax-h3: RefMod {i} has {} latent channels; the H3 video VAE has {}",
                latent.channels(),
                REFMOD_LATENT_CHANNELS
            )));
        }
        entries.push(RefModStackEntry::for_latent(latent, strength, options));
    }
    let identity = RefModComposition::default();
    // The resolver enforces the row, copy and strength limits, so its blocks always satisfy
    // `Ref2VaReferences::validate_refmods` (at most 16 rows x 10 copies, strengths in (0, 1]).
    Ok(resolve_composition(
        &entries,
        composition.unwrap_or(&identity),
    )?)
}

/// The request's effective RefMod blocks, in packed order — one [`RefModReference`] per resolved
/// block (see [`request_refmod_resolution`]). This is what both engines pack and every pricer
/// counts, so admission charges exactly the expanded tokens a render injects.
pub fn request_refmods(
    conditioning: &[Conditioning],
    composition: Option<&RefModComposition>,
) -> Result<Vec<RefModReference>> {
    let resolution = request_refmod_resolution(conditioning, composition)?;
    let latents: Vec<&RefModLatentTensor> = request_refmod_entries(conditioning)
        .map(|(latent, _, _)| latent)
        .collect();
    Ok(resolution
        .blocks
        .into_iter()
        .map(|b| RefModReference {
            latent: latents[b.entry].clone(),
            strength: b.strength,
            mix: b.mix,
        })
        .collect())
}

/// The request's denoising-step curve (SW-6059), when one is set: every condition latent of the
/// render — native references, RefMods and fl2va keyframes alike, as upstream's step-curve wrapper
/// re-mixes all of `cond_video_latents` — is mixed toward its blur per denoising evaluation by
/// [`gen_core::refmod::step_curve_mix`]. A flat curve (`constant + linear + 1.0`) is the same as
/// none and returns `None`.
pub fn request_step_curve(
    req: &GenerationRequest,
) -> Option<gen_core::refmod::RefModCurveEnvelope> {
    composition_step_curve(request_composition(req))
}

/// [`request_step_curve`] for a request-level composition alone (the pricers' borrowed view).
pub fn composition_step_curve(
    composition: Option<&RefModComposition>,
) -> Option<gen_core::refmod::RefModCurveEnvelope> {
    composition
        .and_then(|c| c.step_curve)
        .filter(|c| *c != gen_core::refmod::RefModCurveEnvelope::FLAT)
}

/// Whether the request carries conditioning that is **encoded from media** (keyframes or native
/// references through the vision tower and the video/audio VAE). RefMods are stored latents and
/// encode nothing, so a RefMod-only request prices and holds no encoder.
pub fn encodes_media(conditioning: &[Conditioning]) -> bool {
    conditioning
        .iter()
        .any(|c| !matches!(c, Conditioning::RefModLatent { .. }))
}

/// Check that every RefMod's latent patches cleanly at the DiT's spatial patch — the ref2va rows
/// are `patchify`d at the task's own patch, so `H` and `W` must divide by it.
pub fn check_refmod_patch(
    blocks: &[RefModReference],
    patch_h: usize,
    patch_w: usize,
) -> Result<()> {
    for (i, b) in blocks.iter().enumerate() {
        let (h, w) = (b.latent.height(), b.latent.width());
        if patch_h == 0 || patch_w == 0 || !h.is_multiple_of(patch_h) || !w.is_multiple_of(patch_w)
        {
            return Err(Error::Msg(format!(
                "minimax-h3: RefMod {i} is a {h}x{w} latent, which this checkpoint's \
                 {patch_h}x{patch_w} DiT patch does not divide — re-extract it for this checkpoint"
            )));
        }
    }
    Ok(())
}

/// ComfyUI `common_upscale(..., crop="center")`'s crop: trim the source to the target aspect,
/// centred (Python `round`, half to even), before resizing.
fn center_crop_to_aspect(image: &Image, width: u32, height: u32) -> Result<Image> {
    let (ow, oh) = (f64::from(image.width), f64::from(image.height));
    let old_aspect = ow / oh;
    let new_aspect = f64::from(width) / f64::from(height);
    let (mut x, mut y) = (0u32, 0u32);
    if old_aspect > new_aspect {
        x = ((ow - ow * (new_aspect / old_aspect)) / 2.0).round_ties_even() as u32;
    } else if old_aspect < new_aspect {
        y = ((oh - oh * (old_aspect / new_aspect)) / 2.0).round_ties_even() as u32;
    }
    if x == 0 && y == 0 {
        return Ok(image.clone());
    }
    let (cw, ch) = (
        image.width.saturating_sub(2 * x).max(1),
        image.height.saturating_sub(2 * y).max(1),
    );
    let mut pixels = Vec::with_capacity((cw * ch * 3) as usize);
    for row in y..y + ch {
        let start = ((row * image.width + x) * 3) as usize;
        pixels.extend_from_slice(&image.pixels[start..start + (cw * 3) as usize]);
    }
    Ok(Image {
        width: cw,
        height: ch,
        pixels,
    })
}

fn lanczos_to(image: &Image, width: u32, height: u32) -> Result<Image> {
    crate::h3_keyframe::fit_keyframe(
        image,
        width,
        height,
        crate::h3_keyframe::KeyframeFit::Stretch,
    )
}

/// Upstream `encode`-mode source preparation (`nodes:1336-1405`), in source order:
///
/// 1. **Resize** ([`gen_core::refmod::resize_target_short_edge`]): downscale only to `short_edge`,
///    sides onto 32. With more than one source every source is centre-cropped and resized onto
///    **source 0's** canvas, so all latents share `H x W` and stack along time; a single source is
///    resized onto its own target without a crop.
/// 2. **Minimum size** ([`gen_core::refmod::ensure_min_size`], 320): a source smaller than the floor
///    is upscaled so the VAE's tiled encode never sees a sliver tile.
///
/// Lanczos-3 stands in for ComfyUI's PIL Lanczos; pixel-level drift from upstream is expected and
/// accepted (SPEC §2.4).
pub fn prepare_encode_sources(images: &[Image], short_edge: u32) -> Result<Vec<Image>> {
    let canvas = encode_canvas(images, short_edge)?;
    images
        .iter()
        .map(|img| prepare_encode_source(img, canvas, short_edge))
        .collect()
}

/// The shared canvas every source is fitted onto: source 0's resize target when there is more than
/// one source, `None` (each source on its own target) for a single source. Validates that there is
/// at least one source and that none is empty.
pub fn encode_canvas(images: &[Image], short_edge: u32) -> Result<Option<(u32, u32)>> {
    let Some(first) = images.first() else {
        return Err(Error::Msg("refmod: no source images to prepare".into()));
    };
    if images.iter().any(|i| i.width == 0 || i.height == 0) {
        return Err(Error::Msg(
            "refmod: a source image has an empty extent".into(),
        ));
    }
    Ok((images.len() > 1)
        .then(|| gen_core::refmod::resize_target_short_edge(first.width, first.height, short_edge)))
}

/// Prepare **one** source onto `canvas` (from [`encode_canvas`]) — so an extractor can resize,
/// encode and drop each source in turn instead of holding every prepared copy at once.
pub fn prepare_encode_source(
    img: &Image,
    canvas: Option<(u32, u32)>,
    short_edge: u32,
) -> Result<Image> {
    let resized = match canvas {
        Some((cw, ch)) => {
            let cropped = center_crop_to_aspect(img, cw, ch)?;
            lanczos_to(&cropped, cw, ch)?
        }
        None => {
            let (tw, th) =
                gen_core::refmod::resize_target_short_edge(img.width, img.height, short_edge);
            lanczos_to(img, tw, th)?
        }
    };
    let (mw, mh) = gen_core::refmod::ensure_min_size(
        resized.width,
        resized.height,
        gen_core::refmod::REFMOD_MIN_SOURCE_EDGE,
    );
    if (mw, mh) == (resized.width, resized.height) {
        Ok(resized)
    } else {
        lanczos_to(&resized, mw, mh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::refmod::RefModSourceDtype;

    fn latent(t: usize, h: usize, w: usize) -> RefModLatentTensor {
        RefModLatentTensor::new(
            [24, t, h, w],
            (0..24 * t * h * w).map(|i| (i % 7) as f32 * 0.25).collect(),
            RefModSourceDtype::F16,
        )
        .unwrap()
    }

    fn image(w: u32, h: u32) -> Image {
        Image {
            width: w,
            height: h,
            pixels: (0..w * h * 3).map(|i| (i % 251) as u8).collect(),
        }
    }

    #[test]
    fn zero_strength_drops_and_order_is_preserved() {
        let c = vec![
            Conditioning::RefModLatent {
                latent: latent(1, 4, 4),
                strength: 1.0,
                options: Default::default(),
            },
            Conditioning::RefModLatent {
                latent: latent(2, 4, 4),
                strength: 0.0,
                options: Default::default(),
            },
            Conditioning::RefModLatent {
                latent: latent(3, 2, 2),
                strength: 0.5,
                options: Default::default(),
            },
        ];
        let blocks = request_refmods(&c, None).unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(blocks[0].latent.frames(), 1);
        assert_eq!(blocks[1].latent.frames(), 3);
        assert!(has_refmods(&c));
        assert!(!encodes_media(&c), "RefMods encode nothing");
        assert_eq!(blocks[0].kind(), crate::h3_reference::ReferenceKind::Image);
        assert_eq!(blocks[1].kind(), crate::h3_reference::ReferenceKind::Video);
        assert_eq!(blocks[1].token_count(), 3);
        assert_eq!(blocks[0].effective_latent().unwrap(), blocks[0].latent);
        assert_ne!(blocks[1].effective_latent().unwrap(), blocks[1].latent);
    }

    #[test]
    fn keyframes_bad_strengths_and_more_than_sixteen_rows_are_refused() {
        let kf = Conditioning::Keyframe {
            image: image(32, 32),
            frame_idx: 0,
            strength: 1.0,
        };
        let rm = |s| Conditioning::RefModLatent {
            latent: latent(1, 2, 2),
            strength: s,
            options: Default::default(),
        };
        let e = request_refmods(&[kf, rm(1.0)], None).unwrap_err();
        assert!(matches!(e, Error::Unsupported(_)), "{e}");
        assert!(e
            .to_string()
            .contains("remove the keyframes or the RefMods"));
        for bad in [1.5, -0.5, f32::NAN] {
            let e = request_refmods(&[rm(bad)], None).unwrap_err().to_string();
            assert!(e.contains("outside 0..=1"), "{e}");
        }
        // The real request limit is 16 stacked rows (each up to 10 copies).
        let rows = gen_core::refmod::REFMOD_MAX_ENTRIES_PER_REQUEST;
        assert_eq!(
            request_refmods(&vec![rm(1.0); rows], None).unwrap().len(),
            rows
        );
        let e = request_refmods(&vec![rm(1.0); rows + 1], None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("17 RefMods stacked; at most 16"), "{e}");
        assert!(request_refmods(&[], None).unwrap().is_empty());
    }

    /// SW-6059: 16 rows x 10 copies (160 blocks) is the largest request the resolver produces;
    /// a block list built directly is bounded at the same 160.
    #[test]
    fn sixteen_rows_of_ten_copies_is_the_block_ceiling() {
        use gen_core::refmod::{RefModEntryOptions, REFMOD_MAX_BLOCKS_PER_REQUEST};
        let full = Conditioning::RefModLatent {
            latent: latent(1, 2, 2),
            strength: 1.0,
            options: RefModEntryOptions {
                copies: 10,
                ..Default::default()
            },
        };
        let blocks = request_refmods(&vec![full; 16], None).unwrap();
        assert_eq!(blocks.len(), REFMOD_MAX_BLOCKS_PER_REQUEST);
        assert!(
            crate::h3_reference::Ref2VaReferences::with_refmods(Vec::new(), blocks.clone()).is_ok()
        );
        let mut over = blocks;
        over.push(over[0].clone());
        let e = crate::h3_reference::Ref2VaReferences::with_refmods(Vec::new(), over)
            .unwrap_err()
            .to_string();
        assert!(e.contains("at most 160 RefMod blocks"), "{e}");
    }

    /// SW-6059: the shared resolver expands copies, applies retention and per-frame curves, and the
    /// step curve is read from the request (a flat one is none).
    #[test]
    fn composition_resolves_copies_retention_and_curves() {
        use gen_core::refmod::{
            RefModBlockMix, RefModComposition, RefModCurveEnvelope, RefModEntryOptions,
        };
        let c = vec![
            Conditioning::RefModLatent {
                latent: latent(3, 4, 4),
                strength: 0.8,
                options: RefModEntryOptions {
                    copies: 2,
                    frame_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT.into()),
                    ..Default::default()
                },
            },
            Conditioning::RefModLatent {
                latent: latent(1, 2, 2),
                strength: 1.0,
                options: Default::default(),
            },
        ];
        let comp = RefModComposition {
            retention: 0.5,
            step_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT),
            ..Default::default()
        };
        let r = request_refmod_resolution(&c, Some(&comp)).unwrap();
        assert_eq!(r.total_tokens, 3 * 4 * 2 + 1);
        let blocks = request_refmods(&c, Some(&comp)).unwrap();
        assert_eq!(blocks.len(), 3);
        assert!((blocks[0].strength - 0.4).abs() < 1e-7);
        match &blocks[0].mix {
            RefModBlockMix::PerFrame(st) => {
                assert_eq!(st.len(), 3);
                assert!((st[0] - 0.4).abs() < 1e-7 && st[2] == 0.0, "{st:?}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(blocks[2].mix, RefModBlockMix::Uniform(0.5));
        assert_eq!(
            blocks[0].latent, blocks[1].latent,
            "copies share the stored latent"
        );
        // Host work runs once per distinct (stored latent, mix): copies share the blend and blur.
        let host = RefModReference::host_latents(&blocks, true).unwrap();
        assert!(std::sync::Arc::ptr_eq(
            &host[0].effective,
            &host[1].effective
        ));
        assert!(std::sync::Arc::ptr_eq(
            host[0].blurred.as_ref().unwrap(),
            host[1].blurred.as_ref().unwrap()
        ));
        assert!(!std::sync::Arc::ptr_eq(
            &host[0].effective,
            &host[2].effective
        ));
        assert_eq!(*host[0].effective, blocks[0].effective_latent().unwrap());
        assert!(RefModReference::host_latents(&blocks, false).unwrap()[0]
            .blurred
            .is_none());
        let mut req = GenerationRequest {
            conditioning: c,
            ..Default::default()
        };
        assert_eq!(request_step_curve(&req), None);
        req.extensions.h3_mut().refmods = Some(comp);
        assert_eq!(
            request_step_curve(&req),
            Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT)
        );
        req.extensions.h3_mut().refmods.as_mut().unwrap().step_curve =
            Some(RefModCurveEnvelope::FLAT);
        assert_eq!(request_step_curve(&req), None, "flat == no step curve");
    }

    #[test]
    fn patch_divisibility_is_checked() {
        let blocks = request_refmods(
            &[Conditioning::RefModLatent {
                latent: latent(1, 6, 4),
                strength: 1.0,
                options: Default::default(),
            }],
            None,
        )
        .unwrap();
        check_refmod_patch(&blocks, 2, 2).unwrap();
        assert!(check_refmod_patch(&blocks, 4, 4)
            .unwrap_err()
            .to_string()
            .contains("re-extract"));
    }

    #[test]
    fn source_preparation_follows_upstream_encode_geometry() {
        // One source: downscale-only onto its own /32 target, no crop.
        let one = prepare_encode_sources(&[image(1920, 1080)], 1024).unwrap();
        assert_eq!((one[0].width, one[0].height), (1824, 1024));
        // Small sources are never upscaled by the resize, only by the 320 floor.
        let small = prepare_encode_sources(&[image(200, 100)], 1024).unwrap();
        assert_eq!((small[0].width, small[0].height), (640, 320));
        // Several sources share source 0's canvas (cover-cropped), so their latents stack.
        let many = prepare_encode_sources(
            &[image(1024, 1536), image(2000, 1000), image(512, 512)],
            1024,
        )
        .unwrap();
        for m in &many {
            assert_eq!((m.width, m.height), (1024, 1536));
            assert_eq!(m.pixels.len(), 1024 * 1536 * 3);
        }
        assert!(prepare_encode_sources(&[], 1024).is_err());
    }

    #[test]
    fn center_crop_matches_comfyui_arithmetic() {
        // 2000x1000 onto a 1:1 canvas: x = round((2000 - 2000·0.5)/2) = 500.
        let c = center_crop_to_aspect(&image(2000, 1000), 64, 64).unwrap();
        assert_eq!((c.width, c.height), (1000, 1000));
        let src = image(2000, 1000);
        assert_eq!(c.pixels[..3], src.pixels[500 * 3..500 * 3 + 3]);
        // A taller source crops rows instead.
        let r = center_crop_to_aspect(&image(100, 300), 64, 64).unwrap();
        assert_eq!((r.width, r.height), (100, 100));
        // Same aspect: untouched.
        assert_eq!(
            center_crop_to_aspect(&image(64, 32), 128, 64).unwrap(),
            image(64, 32)
        );
    }
}
