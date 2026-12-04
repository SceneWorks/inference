//! **MiniMax-H3 RefMods on the H3 request path** (SW-6056), shared by both engines and the
//! admission pricers.
//!
//! The format, latent type, arithmetic and extractor contract live in [`gen_core::refmod`]
//! (re-exported as [`crate::refmod`]). This module owns the H3-specific parts:
//!
//! * **request resolution** — [`request_refmods`] turns a request's
//!   [`Conditioning::RefModLatent`] stack plus its request-level
//!   [`RefModComposition`] (SW-6059: copies, signed axes, retention, scramble, frame curves) into the
//!   validated [`RefModReference`] blocks the engines pack and the pricers count, dropping zero
//!   contribution and refusing a combination this engine does not implement; [`request_step_curve`]
//!   is the denoising-step curve both engines re-mix condition rows by;
//! * **extraction source preparation** — [`prepare_planned_frames`] executes the pixel half of an
//!   extraction plan (frame selection, centre crop, resize, minimum size) for one source before the
//!   VAE sees it; every decision itself is made by [`gen_core::refmod::plan_extraction`];
//!   [`refmod_vae_folder`] picks the folder of a snapshot the extractor reads its encoder from.
//!
//! # Task resolution
//!
//! [`crate::h3_task`] owns it (SW-6060). A RefMod never moves a request off the checkpoint its
//! other conditioning (or its explicit `checkpoint`) selects: RefMods alone default to the
//! reference checkpoint (upstream's reference RefMod workflow), and beside first/last keyframes or
//! guide clips they compose on the base checkpoint those anchors are trained on, packed after the
//! anchors exactly as upstream's `PackedLayout` packs `minimax_refs` after `minimax_keyframes`. A
//! RefMod at strength 0 is removed — it injects no tokens, so a request whose only conditioning is
//! zero-strength RefMods renders exactly as without them (`t2va`).

use gen_core::refmod::{
    resolve_composition, RefModComposition, RefModCropBox, RefModEntryOptions, RefModLatentTensor,
    RefModPlannedSource, RefModResolution, RefModSource, RefModStackEntry, REFMOD_LATENT_CHANNELS,
};
use gen_core::{Conditioning, Error, GenerationRequest, Image, Result};

pub use crate::h3_reference::RefModReference;

/// The snapshot folder a RefMod extractor reads the H3 VAE's encode half from.
///
/// MiniMax-H3 and MiniMax-H3-Image ship the same encoder: all 118 `encoder.*` / `quant_conv.*`
/// tensors (721,351,552 bytes, F32) are byte-identical between `MiniMaxAI/MiniMax-H3@939557dc`
/// `vae/` and `MiniMaxAI/MiniMax-H3-Image@492fd8c4` `vae_diffusers/`, and so are the latent
/// statistics and every encoder field of the two configs (SW-7370). A RefMod is the same whichever
/// folder encoded it, so the folder is not part of its metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RefModVaeFolder {
    /// MiniMax-H3's `vae/` (`AutoencoderKLMiniMaxH3`).
    Video,
    /// MiniMax-H3-Image's `vae_diffusers/` (`AutoencoderKLMiniMaxH3Image`).
    Image,
}

impl RefModVaeFolder {
    /// The folder's name under the snapshot root.
    pub fn name(self) -> &'static str {
        match self {
            Self::Video => "vae",
            Self::Image => "vae_diffusers",
        }
    }
}

/// Which folder of snapshot `root` holds the H3 VAE a RefMod extractor loads: `vae_diffusers/` when
/// it exists, else `vae/`, each recognised by its `config.json`.
///
/// Only MiniMax-H3-Image has a `vae_diffusers/`. A complete download of that repository also has a
/// `vae/`, but in MiniMax's native layout (`MiniMaxH3ImageVAE`), which no loader here reads, so
/// `vae/` must not win there. MiniMax-H3 itself has only `vae/`.
pub fn refmod_vae_folder(root: &std::path::Path) -> Result<RefModVaeFolder> {
    [RefModVaeFolder::Image, RefModVaeFolder::Video]
        .into_iter()
        .find(|folder| root.join(folder.name()).join("config.json").is_file())
        .ok_or_else(|| {
            Error::Msg(format!(
                "RefMod extraction needs the MiniMax-H3 VAE encoder: {} holds neither \
                 vae/config.json (MiniMax-H3) nor vae_diffusers/config.json (MiniMax-H3-Image)",
                root.display()
            ))
        })
}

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
/// checked against the H3 geometry. `composition` is the request-level half (`None` = identity).
pub fn request_refmod_resolution(
    conditioning: &[Conditioning],
    composition: Option<&RefModComposition>,
) -> Result<RefModResolution> {
    let identity = RefModComposition::default();
    // The resolver enforces the row, copy and strength limits, so its blocks always satisfy
    // `Ref2VaReferences::validate_refmods` (at most 16 rows x 10 copies, strengths in (0, 1]).
    Ok(resolve_composition(
        &request_stack_entries(conditioning)?,
        composition.unwrap_or(&identity),
    )?)
}

/// The request's RefMods as the resolver's stack entries, each checked to hold an H3 latent.
pub fn request_stack_entries(conditioning: &[Conditioning]) -> Result<Vec<RefModStackEntry<'_>>> {
    let mut entries = Vec::new();
    for (i, (latent, strength, options)) in request_refmod_entries(conditioning).enumerate() {
        if latent.channels() != REFMOD_LATENT_CHANNELS {
            return Err(Error::Msg(format!(
                "minimax-h3: RefMod {i} has {} latent channels; the H3 video VAE has {}",
                latent.channels(),
                REFMOD_LATENT_CHANNELS
            )));
        }
        entries.push(RefModStackEntry::for_latent(latent, strength, options));
    }
    Ok(entries)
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

/// Cut `crop` (source pixels) out of `image`.
fn crop_to(image: &Image, crop: RefModCropBox) -> Result<Image> {
    // usize throughout: a u32 `width · height · 3` overflows above ~1.4 G pixels.
    let (iw, ih) = (image.width as usize, image.height as usize);
    let (x, y, cw, ch) = (
        crop.x as usize,
        crop.y as usize,
        crop.width as usize,
        crop.height as usize,
    );
    if x + cw > iw || y + ch > ih || image.pixels.len() != iw * ih * 3 {
        return Err(Error::Msg(format!(
            "refmod: crop {crop:?} lies outside a {}x{} source",
            image.width, image.height
        )));
    }
    let mut pixels = Vec::with_capacity(cw * ch * 3);
    for row in y..y + ch {
        let start = (row * iw + x) * 3;
        pixels.extend_from_slice(&image.pixels[start..start + cw * 3]);
    }
    Ok(Image {
        width: crop.width,
        height: crop.height,
        pixels,
    })
}

/// Resize with the bit-exact PIL Lanczos upstream uses (ComfyUI `common_upscale(.., "lanczos")`).
/// The H3 video VAE amplifies a one-level resampling difference on a detailed still into a 4%
/// latent difference, so a RefMod resized by another Lanczos stores a measurably different identity.
fn lanczos_to(image: &Image, width: u32, height: u32) -> Result<Image> {
    if (image.width, image.height) == (width, height) {
        return Ok(image.clone());
    }
    let pixels = gen_core::imageops::resize_lanczos_u8(
        &image.pixels,
        image.height as usize,
        image.width as usize,
        height as usize,
        width as usize,
    )?;
    Ok(Image {
        width,
        height,
        // Integer-valued in 0..=255 by construction.
        pixels: pixels.into_iter().map(|v| v as u8).collect(),
    })
}

/// Execute a plan's pixel decisions for positions `positions` of one source's planned frames
/// ([`gen_core::refmod::plan_extraction`], `nodes:1377-1405`): take those planned frames in order,
/// centre-crop each when the plan crops, resize it onto the planned target, then onto the 320 px
/// floor when the plan upscales. Each result is exactly `planned.pixel_width x
/// planned.pixel_height`. Extractors prepare one encoder clip
/// ([`gen_core::refmod::RefModEncoderGeometry::clip_spans`]) at a time, so a long video never has
/// more than one clip of prepared frames in memory.
///
/// The resize is PIL's Lanczos bit for bit, so a still's prepared pixels are upstream's.
pub fn prepare_planned_frames(
    source: &RefModSource,
    planned: &RefModPlannedSource,
    positions: std::ops::Range<usize>,
) -> Result<Vec<Image>> {
    let frames = source.frames();
    let Some(first) = frames.first() else {
        return Err(Error::Msg(format!(
            "refmod: source {:?} has no frames",
            source.label
        )));
    };
    if (first.width, first.height, frames.len())
        != (
            planned.source_width,
            planned.source_height,
            planned.source_frames,
        )
    {
        return Err(Error::Msg(format!(
            "refmod: source {:?} is {}x{} with {} frames but was planned as {}x{} with {} — plan \
             the decoded media you extract",
            source.label,
            first.width,
            first.height,
            frames.len(),
            planned.source_width,
            planned.source_height,
            planned.source_frames
        )));
    }
    let Some(selected) = planned.frame_indices.get(positions.clone()) else {
        return Err(Error::Msg(format!(
            "refmod: planned frame positions {positions:?} lie beyond source {:?}'s {} planned \
             frames",
            source.label,
            planned.frame_indices.len()
        )));
    };
    selected
        .iter()
        .map(|&i| {
            let frame = frames.get(i).ok_or_else(|| {
                Error::Msg(format!(
                    "refmod: planned frame {i} is beyond source {:?}'s {} frames",
                    source.label,
                    frames.len()
                ))
            })?;
            let cropped;
            let base = match planned.crop {
                Some(c) => {
                    cropped = crop_to(frame, c)?;
                    &cropped
                }
                None => frame,
            };
            let resized = lanczos_to(base, planned.resize_width, planned.resize_height)?;
            if planned.min_size_upscaled {
                lanczos_to(&resized, planned.pixel_width, planned.pixel_height)
            } else {
                Ok(resized)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::refmod::{
        center_crop_box, RefModEncoderGeometry, RefModExtractRequest, RefModPlan, RefModRecipe,
        RefModSourceDtype,
    };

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

    /// SW-7370: a MiniMax-H3 snapshot encodes from `vae/`, a MiniMax-H3-Image one from
    /// `vae_diffusers/` — also when the complete repository's native-layout `vae/` sits beside it —
    /// and a root with neither names both.
    #[test]
    fn the_vae_folder_follows_the_snapshot() {
        let write = |root: &std::path::Path, folder: &str| {
            std::fs::create_dir_all(root.join(folder)).unwrap();
            std::fs::write(root.join(folder).join("config.json"), "{}").unwrap();
        };
        for (folders, want) in [
            (&["vae"][..], RefModVaeFolder::Video),
            (&["vae_diffusers"], RefModVaeFolder::Image),
            (&["vae", "vae_diffusers"], RefModVaeFolder::Image),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            folders.iter().for_each(|folder| write(tmp.path(), folder));
            assert_eq!(refmod_vae_folder(tmp.path()).unwrap(), want, "{folders:?}");
        }
        let tmp = tempfile::tempdir().unwrap();
        // A folder without its config is an unfinished download, not a source.
        std::fs::create_dir_all(tmp.path().join("vae_diffusers")).unwrap();
        let e = refmod_vae_folder(tmp.path()).unwrap_err().to_string();
        assert!(e.contains("vae/config.json"), "{e}");
        assert!(e.contains("vae_diffusers/config.json"), "{e}");
        write(tmp.path(), "vae");
        assert_eq!(
            refmod_vae_folder(tmp.path()).unwrap(),
            RefModVaeFolder::Video
        );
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
    fn keyframes_compose_and_bad_strengths_and_more_than_sixteen_rows_are_refused() {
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
        // SW-6060: RefMods compose beside keyframes; the keyframe is not a RefMod block.
        assert_eq!(request_refmods(&[kf, rm(1.0)], None).unwrap().len(), 1);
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

    /// SW-6062 (E7): the shared expanded-token ceiling is exactly the native reference envelope
    /// the H3 planner prices — the video-reference cap x the longest output's latent frames x the
    /// full canvas's patch tokens — and every engine and pricer reaches it through
    /// `request_refmods`.
    #[test]
    fn the_expanded_token_ceiling_is_the_native_reference_video_envelope() {
        use gen_core::refmod::{RefModEntryOptions, REFMOD_MAX_EXPANDED_TOKENS};
        let longest = crate::h3_memory::MAX_FRAMES as usize;
        let latent_frames = (longest - 5) / 17 * 5 + 2;
        let canvas_tokens = crate::h3_memory::CANVAS_MAX_PIXELS as usize / (32 * 32);
        assert_eq!(
            REFMOD_MAX_EXPANDED_TOKENS,
            crate::h3_reference::MAX_VIDEO_REFERENCES * latent_frames * canvas_tokens
        );
        // 7 copies of a 65 536-token RefMod are refused with the total and the limit.
        let big = Conditioning::RefModLatent {
            latent: latent(16, 128, 128),
            strength: 1.0,
            options: RefModEntryOptions {
                copies: 7,
                ..Default::default()
            },
        };
        let e = request_refmods(&[big], None).unwrap_err().to_string();
        assert!(
            e.contains("458752 tokens") && e.contains("429408-token ceiling"),
            "{e}"
        );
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

    fn plan_for(sources: &[RefModSource], recipe: RefModRecipe) -> RefModPlan {
        RefModExtractRequest {
            sources: sources.to_vec(),
            mask: None,
            recipe,
            cancel: Default::default(),
        }
        .plan(RefModEncoderGeometry::MINIMAX_H3)
        .unwrap()
    }

    fn flat(w: u32, h: u32, v: u8) -> Image {
        Image {
            width: w,
            height: h,
            pixels: vec![v; (w * h * 3) as usize],
        }
    }

    #[test]
    fn resized_pixels_are_pillows() {
        use sha2::{Digest, Sha256};
        let detailed = |w: u32, h: u32| Image {
            width: w,
            height: h,
            pixels: (0..h)
                .flat_map(|y| (0..w).map(move |x| (x, y)))
                .flat_map(|(x, y)| {
                    let blue = if (x / 3 + y / 5) % 2 == 1 {
                        255
                    } else {
                        x * 11 % 40
                    };
                    [
                        (x * 37 + y * 91 + x * y % 53) % 256,
                        (x * x + y * 7) % 256,
                        blue,
                    ]
                })
                .map(|v| v as u8)
                .collect(),
        };
        // Pillow 13.0.0: `Image.fromarray(src).resize((W, H), Image.LANCZOS).tobytes()`.
        for ((w, h), (tw, th), want) in [
            (
                (96, 64),
                (64, 32),
                "584e598bcd08daf64034f87da956af32b6fafd8dbd0bc043c510692508d41f76",
            ),
            (
                (200, 120),
                (128, 64),
                "d8d833ca6a609b85201b653e25a5f87b5c836ae4e143305f2dbfa0da5feb6c99",
            ),
            (
                (2000, 2000),
                (1024, 1024),
                "b40e14b3070d1d2641643e17b7e8f5f71b8aaf776ab32ff546fa4f39528d1cd0",
            ),
        ] {
            let out = lanczos_to(&detailed(w, h), tw, th).unwrap();
            let got: String = Sha256::digest(&out.pixels)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(got, want, "{w}x{h} -> {tw}x{th}");
        }
    }

    #[test]
    fn planned_frames_follow_upstream_encode_geometry() {
        // One source: downscale-only onto its own /32 target, no crop.
        let one = RefModSource::image("one", image(1920, 1080));
        let p = plan_for(std::slice::from_ref(&one), RefModRecipe::identity("x"));
        let f = prepare_planned_frames(&one, &p.sources[0], 0..1).unwrap();
        assert_eq!((f.len(), f[0].width, f[0].height), (1, 1824, 1024));
        // Small sources are never upscaled by the resize, only by the 320 floor.
        let small = RefModSource::image("small", image(200, 100));
        let p = plan_for(std::slice::from_ref(&small), RefModRecipe::identity("x"));
        let f = prepare_planned_frames(&small, &p.sources[0], 0..1).unwrap();
        assert_eq!((f[0].width, f[0].height), (640, 320));
        // Several sources share source 0's canvas (cover-cropped), so their latents stack.
        let many = [
            RefModSource::image("a", image(1024, 1536)),
            RefModSource::image("b", image(2000, 1000)),
            RefModSource::image("c", image(512, 512)),
        ];
        let p = plan_for(&many, RefModRecipe::identity("x"));
        for (s, ps) in many.iter().zip(&p.sources) {
            let f = prepare_planned_frames(s, ps, 0..1).unwrap();
            assert_eq!((f[0].width, f[0].height), (1024, 1536));
            assert_eq!(f[0].pixels.len(), 1024 * 1536 * 3);
            assert_eq!((ps.pixel_width, ps.pixel_height), (1024, 1536));
        }
    }

    #[test]
    fn planned_video_frames_are_the_sampled_and_snapped_frames_in_order() {
        // 30 frames whose value is their index: encode mode samples 16, the 4k+1 snap keeps 13.
        let frames: Vec<Image> = (0..30).map(|i| flat(64, 48, i as u8 * 8)).collect();
        let video = RefModSource::video("clip", frames, 24.0);
        let p = plan_for(std::slice::from_ref(&video), RefModRecipe::identity("v"));
        let ps = &p.sources[0];
        assert_eq!(
            ps.frame_indices,
            vec![0, 2, 4, 6, 8, 10, 12, 14, 15, 17, 19, 21, 23]
        );
        let f = prepare_planned_frames(&video, ps, 0..ps.frame_indices.len()).unwrap();
        assert_eq!(f.len(), 13);
        // A clip's worth at a time selects the same frames.
        let tail = prepare_planned_frames(&video, ps, 10..13).unwrap();
        assert_eq!(tail, f[10..13].to_vec());
        assert!(prepare_planned_frames(&video, ps, 12..14).is_err());
        for (img, &i) in f.iter().zip(&ps.frame_indices) {
            assert_eq!((img.width, img.height), (ps.pixel_width, ps.pixel_height));
            let want = i as i32 * 8;
            assert!(
                img.pixels.iter().all(|&v| (i32::from(v) - want).abs() <= 1),
                "frame {i} carries its own content"
            );
        }
    }

    #[test]
    fn the_planned_crop_box_is_cut_from_the_source() {
        // 2000x1000 onto a 1:1 canvas: x = round((2000 - 2000·0.5)/2) = 500.
        let src = image(2000, 1000);
        let b = center_crop_box(2000, 1000, 64, 64).unwrap();
        assert_eq!(
            b,
            RefModCropBox {
                x: 500,
                y: 0,
                width: 1000,
                height: 1000
            }
        );
        let c = crop_to(&src, b).unwrap();
        assert_eq!((c.width, c.height), (1000, 1000));
        assert_eq!(c.pixels[..3], src.pixels[500 * 3..500 * 3 + 3]);
        assert!(crop_to(
            &image(10, 10),
            RefModCropBox {
                x: 5,
                y: 0,
                width: 6,
                height: 2
            }
        )
        .is_err());
    }

    #[test]
    fn media_that_disagrees_with_its_plan_is_refused() {
        let a = RefModSource::image("a", image(64, 64));
        let p = plan_for(std::slice::from_ref(&a), RefModRecipe::identity("x"));
        let b = RefModSource::image("b", image(96, 64));
        let e = prepare_planned_frames(&b, &p.sources[0], 0..1).unwrap_err();
        assert!(e.to_string().contains("planned as 64x64"), "{e}");
    }
}
