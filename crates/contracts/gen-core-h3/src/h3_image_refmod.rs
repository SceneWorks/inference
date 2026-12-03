//! **RefMods on MiniMax-H3-Image** (SW-7366): the one place both engines, the request validators
//! and the admission pricers learn which reference slots a request packs.
//!
//! H3-Image's edit layout is `[text | reference slots | generated rows]`. A native reference image
//! takes one slot (through the vision tower and the image VAE); a RefMod takes **one slot per latent
//! frame per copy**, in stored frame order, whatever its source was. RefMod slots follow every
//! native slot, use the stored latent without re-encoding, and reach neither the text encoder nor
//! the vision tower. From there a RefMod slot is a reference slot like any other: the same
//! [`REFERENCE_NOISE_AUG`](gen_core::h3_image::REFERENCE_NOISE_AUG) augmentation, row class, rotary
//! time slot on its own grid, and PAG conditioning prefix.
//!
//! Strength, retention, axes, copies, scramble and the per-frame curve resolve through
//! [`crate::h3_refmod`], exactly as on H3 video, with two differences:
//!
//! * a RefMod whose per-frame curve is zero on every frame is removed (H3 video keeps its blurred
//!   copy), so a request whose RefMods contribute nothing renders exactly as without them. That
//!   includes a one-frame RefMod, where H3 video ignores every curve: a curve that is zero at any
//!   frame count removes it, and any other curve leaves it at its strength;
//! * a non-flat denoising-step curve is refused.

use gen_core::h3_image::{
    edit_reference_images, reference_noise_seed, H3ImageRefusal, MAX_REFERENCES,
    REFERENCE_AUG_STREAM,
};
use gen_core::refmod::{
    RefModBlockMix, RefModComposition, RefModEntryOptions, RefModFrameCurve, RefModLatentTensor,
};
use gen_core::{Conditioning, GenerationRequest, Result};

use crate::h3_refmod::{
    composition_step_curve, request_composition, request_refmod_entries, request_refmod_resolution,
    RefModReference,
};

/// One RefMod latent frame in one reference slot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct H3ImageRefModSlot {
    /// Which RefMod of the request, counting from 0 in request order.
    pub refmod: usize,
    /// Which copy of that RefMod.
    pub copy: u32,
    /// Which stored latent frame.
    pub frame: usize,
    /// The frame's latent `(height, width)`.
    pub grid: (usize, usize),
    /// The strength this frame is mixed at.
    pub strength: f32,
    /// The index into [`H3ImageSlots`]'s blocks this slot's frame comes from.
    block: usize,
}

/// The reference slots of one H3-Image request: `native` image references, then the RefMod slots.
#[derive(Clone, Debug)]
pub struct H3ImageSlots {
    native: usize,
    refmods: Vec<H3ImageRefModSlot>,
    blocks: Vec<RefModReference>,
}

/// Resolve and check a request's reference slots. See [`image_slots`].
pub fn request_image_slots(req: &GenerationRequest) -> Result<H3ImageSlots> {
    image_slots(&req.conditioning, request_composition(req))
}

/// Resolve the reference slots `conditioning` and its request-level `composition` pack, refusing a
/// non-flat denoising-step curve and more than [`MAX_REFERENCES`] combined slots. The refusal names
/// the RefMod that went over. Reads geometry only; the latents are mixed by
/// [`H3ImageSlots::refmod_latents`].
pub fn image_slots(
    conditioning: &[Conditioning],
    composition: Option<&RefModComposition>,
) -> Result<H3ImageSlots> {
    if composition_step_curve(composition).is_some() {
        return Err(H3ImageRefusal::RefModStepCurve.into());
    }
    let native = edit_reference_images(conditioning)?.len();
    let entries: Vec<_> = request_refmod_entries(conditioning).collect();
    let mut refmods = Vec::new();
    let mut blocks = Vec::new();
    for b in request_refmod_resolution(conditioning, composition)?.blocks {
        let (latent, _, options) = entries[b.entry];
        let strengths = match &b.mix {
            RefModBlockMix::Uniform(s) => vec![*s; latent.frames()],
            RefModBlockMix::PerFrame(s) => s.clone(),
        };
        if strengths.iter().all(|&s| s == 0.0) || curve_is_zero_everywhere(options) {
            continue;
        }
        let used = native + refmods.len();
        if used + latent.frames() > MAX_REFERENCES {
            return Err(H3ImageRefusal::RefModSlots {
                refmod: b.entry,
                needed: latent.frames(),
                used,
                native,
            }
            .into());
        }
        refmods.extend(strengths.into_iter().enumerate().map(|(frame, strength)| {
            H3ImageRefModSlot {
                refmod: b.entry,
                copy: b.copy,
                frame,
                grid: (latent.height(), latent.width()),
                strength,
                block: blocks.len(),
            }
        }));
        blocks.push(RefModReference {
            latent: latent.clone(),
            strength: b.strength,
            mix: b.mix,
        });
    }
    Ok(H3ImageSlots {
        native,
        refmods,
        blocks,
    })
}

/// Whether the RefMod's frame curve is zero at every frame of a RefMod of any length. A ramp that
/// only starts or ends at zero is not. Values below zero count as zero, as the strength clamp
/// [`gen_core::refmod::resolve_composition`] applies makes them.
fn curve_is_zero_everywhere(options: &RefModEntryOptions) -> bool {
    match &options.frame_curve {
        None => false,
        // `value` scales every direction and shape.
        Some(RefModFrameCurve::Envelope { value, .. }) => *value <= 0.0,
        Some(RefModFrameCurve::ControlPoints { points }) => points.iter().all(|p| p[1] <= 0.0),
        Some(RefModFrameCurve::PerFrame { values }) => values.iter().all(|&v| v <= 0.0),
    }
}

impl H3ImageSlots {
    /// How many native image references lead the slots.
    pub fn native(&self) -> usize {
        self.native
    }

    /// The RefMod slots, in packed order after the native ones.
    pub fn refmods(&self) -> &[H3ImageRefModSlot] {
        &self.refmods
    }

    /// Native plus RefMod slots.
    pub fn len(&self) -> usize {
        self.native + self.refmods.len()
    }

    /// No reference slot at all: the request renders as text-to-image.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Each RefMod slot's latent `(height, width)`, in packed order.
    pub fn refmod_grids(&self) -> Vec<(usize, usize)> {
        self.refmods.iter().map(|s| s.grid).collect()
    }

    /// DiT rows the RefMod slots add: `(H / 2) * (W / 2)` each.
    pub fn refmod_tokens(&self) -> usize {
        self.refmods
            .iter()
            .map(|s| (s.grid.0 / 2) * (s.grid.1 / 2))
            .sum()
    }

    /// Each RefMod slot's latent, `[24, 1, H, W]` in packed order: the stored latent unchanged at
    /// strength 1, otherwise mixed toward its blur. A RefMod is mixed once, however many copies.
    pub fn refmod_latents(&self) -> Result<Vec<RefModLatentTensor>> {
        let mixed = RefModReference::host_latents(&self.blocks, false)?;
        self.refmods
            .iter()
            .map(|s| Ok(mixed[s.block].effective.select_frames(&[s.frame])?))
            .collect()
    }

    /// The execution-report value both backends record as `h3_image_reference_slots`: every slot in
    /// packed order, and per rendered image the seed of every slot's augmentation noise
    /// ([`reference_noise_seed`]; RefMod slots continue the native references' index).
    pub fn execution_fact(&self, image_seeds: &[u64]) -> serde_json::Value {
        let native = (0..self.native).map(|i| serde_json::json!({ "source": "image", "index": i }));
        let refmods = self.refmods.iter().map(|s| {
            serde_json::json!({
                "source": "refmod",
                "index": s.refmod,
                "copy": s.copy,
                "frame": s.frame,
                "latent": [s.grid.0, s.grid.1],
                "strength_bits": s.strength.to_bits(),
            })
        });
        let seeds: Vec<Vec<u64>> = image_seeds
            .iter()
            .map(|&seed| {
                (0..self.len())
                    .map(|i| reference_noise_seed(seed, REFERENCE_AUG_STREAM, i))
                    .collect()
            })
            .collect();
        serde_json::json!({
            "slots": native.chain(refmods).collect::<Vec<_>>(),
            "augmentation_seeds": seeds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::refmod::{
        RefModAxis, RefModAxisMembership, RefModAxisSide, RefModCurveDirection,
        RefModCurveEnvelope, RefModCurveShape, RefModSourceDtype,
    };
    use gen_core::Image;

    /// A latent whose every value names its frame and channel.
    fn latent(t: usize, h: usize, w: usize) -> RefModLatentTensor {
        let data = (0..24 * t * h * w)
            .map(|i| ((i / (h * w)) % t) as f32 + (i % 5) as f32 * 0.125)
            .collect();
        RefModLatentTensor::new([24, t, h, w], data, RefModSourceDtype::F16).unwrap()
    }

    fn refmod(t: usize, strength: f32, options: RefModEntryOptions) -> Conditioning {
        Conditioning::RefModLatent {
            latent: latent(t, 4, 6),
            strength,
            options,
        }
    }

    fn images(n: usize) -> Conditioning {
        Conditioning::MultiReference {
            images: vec![
                Image {
                    width: 64,
                    height: 64,
                    pixels: vec![0; 64 * 64 * 3],
                };
                n
            ],
        }
    }

    fn copies(copies: u32) -> RefModEntryOptions {
        RefModEntryOptions {
            copies,
            ..Default::default()
        }
    }

    fn curve(values: Vec<f32>) -> RefModEntryOptions {
        RefModEntryOptions {
            frame_curve: Some(RefModFrameCurve::PerFrame { values }),
            ..Default::default()
        }
    }

    fn order(s: &H3ImageSlots) -> Vec<(usize, u32, usize)> {
        s.refmods()
            .iter()
            .map(|r| (r.refmod, r.copy, r.frame))
            .collect()
    }

    /// Every latent frame of every copy takes one slot, in stored order, after the native slots,
    /// wherever the native references stand in the request.
    #[test]
    fn each_latent_frame_of_each_copy_takes_one_slot_after_the_natives() {
        let c = [
            refmod(3, 1.0, copies(2)),
            images(2),
            refmod(1, 0.5, copies(1)),
        ];
        let s = image_slots(&c, None).unwrap();
        assert_eq!((s.native(), s.len()), (2, 9));
        assert_eq!(
            order(&s),
            [
                (0, 0, 0),
                (0, 0, 1),
                (0, 0, 2),
                (0, 1, 0),
                (0, 1, 1),
                (0, 1, 2),
                (1, 0, 0)
            ]
        );
        assert_eq!(s.refmod_grids(), vec![(4, 6); 7]);
        assert_eq!(s.refmod_tokens(), 7 * 6);
        let l = s.refmod_latents().unwrap();
        assert!(l.iter().all(|l| l.shape() == [24, 1, 4, 6]));
        // Strength 1 and retention 1 leave the stored frames unchanged; 0.5 does not.
        let stored = latent(3, 4, 6);
        for (slot, frame) in [(0, 0), (1, 1), (2, 2), (3, 0), (4, 1), (5, 2)] {
            assert_eq!(
                l[slot],
                stored.select_frames(&[frame]).unwrap(),
                "slot {slot}"
            );
        }
        assert_ne!(l[6], latent(1, 4, 6));
    }

    #[test]
    fn the_composition_controls_apply() {
        let side = |side| RefModEntryOptions {
            axis: Some(RefModAxisMembership {
                axis: "age".into(),
                side,
            }),
            ..Default::default()
        };
        let c = [
            refmod(1, 1.0, side(RefModAxisSide::A)),
            refmod(1, 1.0, side(RefModAxisSide::B)),
            refmod(2, 1.0, curve(vec![1.0, 0.0])),
        ];
        let comp = RefModComposition {
            retention: 0.5,
            axes: vec![RefModAxis {
                id: "age".into(),
                value: 0.5,
            }],
            ..Default::default()
        };
        let s = image_slots(&c, Some(&comp)).unwrap();
        assert_eq!(order(&s), [(1, 0, 0), (2, 0, 0), (2, 0, 1)]);
        let strengths: Vec<f32> = s.refmods().iter().map(|r| r.strength).collect();
        // One zero frame beside a non-zero one keeps its slot (the blurred frame).
        assert_eq!(strengths, [0.25, 0.5, 0.0]);
        // The scramble permutes the copies exactly as the shared resolver does.
        let c = [refmod(1, 1.0, copies(3)), refmod(1, 1.0, copies(3))];
        let comp = RefModComposition {
            scramble_seed: Some(7),
            ..Default::default()
        };
        let want: Vec<_> = request_refmod_resolution(&c, Some(&comp))
            .unwrap()
            .blocks
            .iter()
            .map(|b| (b.entry, b.copy, 0))
            .collect();
        assert_eq!(order(&image_slots(&c, Some(&comp)).unwrap()), want);
    }

    #[test]
    fn nothing_contributed_is_text_to_image() {
        for c in [
            refmod(2, 0.0, Default::default()),
            refmod(2, 1.0, curve(vec![0.0, 0.0])),
        ] {
            let s = image_slots(&[c], None).unwrap();
            assert!(s.is_empty() && s.refmod_latents().unwrap().is_empty());
        }
        let off = RefModComposition {
            retention: 0.0,
            ..Default::default()
        };
        assert!(image_slots(&[refmod(1, 1.0, copies(10))], Some(&off))
            .unwrap()
            .is_empty());
        // Beside native references, the edit is the same edit without the RefMod.
        let s = image_slots(&[images(2), refmod(1, 0.0, copies(1))], None).unwrap();
        assert_eq!((s.native(), s.len()), (2, 2));
    }

    /// A one-frame RefMod has no timeline, so its curve is never evaluated: a curve that is zero at
    /// every frame count removes it, and one that only starts or ends at zero leaves it at full
    /// strength.
    #[test]
    fn a_one_frame_refmod_is_removed_only_by_a_curve_that_is_zero_everywhere() {
        let envelope = |direction, shape, value| RefModFrameCurve::Envelope {
            direction,
            shape,
            value,
        };
        let points = |points: &[[f32; 2]]| RefModFrameCurve::ControlPoints {
            points: points.to_vec(),
        };
        let slots = |frame_curve: &RefModFrameCurve| {
            let options = RefModEntryOptions {
                frame_curve: Some(frame_curve.clone()),
                ..Default::default()
            };
            let s = image_slots(&[refmod(1, 1.0, options)], None).unwrap();
            s.refmods().iter().map(|s| s.strength).collect::<Vec<_>>()
        };
        let mut zero = vec![
            RefModFrameCurve::PerFrame { values: vec![0.0] },
            RefModFrameCurve::PerFrame { values: vec![-0.5] },
            points(&[[0.0, 0.0]]),
            points(&[[0.0, 0.0], [1.0, 0.0]]),
        ];
        let mut kept = vec![
            RefModFrameCurve::PerFrame { values: vec![0.5] },
            points(&[[0.0, 0.0], [1.0, 1.0]]),
            points(&[[0.0, 1.0], [1.0, 0.0]]),
        ];
        for direction in RefModCurveDirection::ALL {
            for shape in RefModCurveShape::ALL {
                zero.push(envelope(direction, shape, 0.0));
                kept.push(envelope(direction, shape, 1.0));
            }
        }
        for c in &zero {
            assert!(slots(c).is_empty(), "{c:?}");
        }
        for c in &kept {
            assert_eq!(slots(c), [1.0], "{c:?}");
        }
    }

    #[test]
    fn seventeen_slots_are_refused_naming_the_refmod_that_went_over() {
        let fits = [
            images(4),
            refmod(4, 1.0, copies(2)),
            refmod(4, 1.0, copies(1)),
        ];
        assert_eq!(image_slots(&fits, None).unwrap().len(), 16);
        let over = [
            images(4),
            refmod(4, 1.0, copies(2)),
            refmod(1, 0.0, copies(1)),
            refmod(5, 1.0, copies(1)),
        ];
        let e = image_slots(&over, None).unwrap_err();
        assert!(matches!(e, gen_core::Error::Unsupported(_)));
        let e = e.to_string();
        assert!(e.contains("RefMod 2 ") && e.contains("needs 5"), "{e}");
        assert!(
            e.contains("12 of") && e.contains("4 reference image"),
            "{e}"
        );
        // A copy that does not fit names its RefMod too.
        let e = image_slots(&[refmod(2, 1.0, copies(9))], None)
            .unwrap_err()
            .to_string();
        assert!(e.contains("RefMod 0 ") && e.contains("16 of"), "{e}");
        // Native references alone keep their own refusal.
        let e = image_slots(&[images(17)], None).unwrap_err().to_string();
        assert!(e.contains("17 reference images refused"), "{e}");
    }

    #[test]
    fn a_denoising_step_curve_is_refused_and_a_flat_one_is_none() {
        let mut comp = RefModComposition {
            step_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT),
            ..Default::default()
        };
        // Refused with native references alone, too: on H3 the curve mixes them as well.
        for c in [
            images(1),
            refmod(1, 1.0, copies(1)),
            refmod(1, 0.0, copies(1)),
        ] {
            let e = image_slots(&[c], Some(&comp)).unwrap_err().to_string();
            assert!(e.contains("denoising-step curve"), "{e}");
        }
        comp.step_curve = Some(RefModCurveEnvelope::FLAT);
        assert_eq!(
            image_slots(&[refmod(1, 1.0, copies(1))], Some(&comp))
                .unwrap()
                .len(),
            1
        );
    }

    /// RefMod slots continue the native references' noise index, and the report lists every slot's
    /// seed for every rendered image.
    #[test]
    fn the_report_lists_every_slot_and_its_seed() {
        let s = image_slots(&[refmod(2, 1.0, copies(1)), images(1)], None).unwrap();
        let fact = s.execution_fact(&[7, 8]);
        assert_eq!(fact["slots"].as_array().unwrap().len(), 3);
        assert_eq!(fact["slots"][0]["source"], "image");
        assert_eq!(fact["slots"][2]["source"], "refmod");
        assert_eq!(fact["slots"][2]["frame"], 1);
        for (image, seed) in [7u64, 8].into_iter().enumerate() {
            for slot in 0..3 {
                assert_eq!(
                    fact["augmentation_seeds"][image][slot],
                    reference_noise_seed(seed, 1, slot)
                );
            }
        }
        assert_eq!(
            reference_noise_seed(7, 1, 2),
            7u64.wrapping_mul(0x9E37_79B9_7F4A_7C15) + (1 << 32) + 3
        );
    }

    /// The pre-load plan both engines' validators build counts the RefMod slots.
    #[test]
    fn the_render_plan_counts_refmod_slots_and_refuses_what_does_not_fit() {
        use crate::h3_plan::{H3BudgetDomainKey, H3EnvelopeSpec, H3RenderPlan, H3RouteKind};
        let plan = |conditioning: Vec<Conditioning>| {
            H3RenderPlan::from_image_generation_request(
                &GenerationRequest {
                    prompt: "a lighthouse".into(),
                    width: 2048,
                    height: 2048,
                    conditioning,
                    ..Default::default()
                },
                H3BudgetDomainKey::UnifiedMemory,
                H3EnvelopeSpec::m5_24gib(),
            )
        };
        let only = plan(vec![refmod(3, 1.0, copies(1))]).unwrap();
        assert_eq!(only.route, H3RouteKind::ImageEdit);
        assert_eq!((only.reference_count, only.condition_video_tokens), (3, 18));
        let off = plan(vec![refmod(3, 0.0, copies(1))]).unwrap();
        assert_eq!(off, plan(Vec::new()).unwrap());
        assert_eq!(off.route, H3RouteKind::ImageT2i);
        assert!(plan(vec![refmod(3, 1.0, copies(6))])
            .unwrap_err()
            .to_string()
            .contains("RefMod 0"));
    }
}
