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
//! [`crate::h3_refmod`], exactly as on H3 video, with one difference: a RefMod whose per-frame curve
//! is zero on every frame is removed (H3 video keeps its blurred copy), so a request whose RefMods
//! contribute nothing renders exactly as without them. That includes a one-frame RefMod, where H3
//! video ignores every curve: a curve that is zero at any frame count removes it, and any other
//! curve leaves it at its strength.
//!
//! # The denoising-step curve (SW-7368)
//!
//! H3 video's rule, unchanged. The request has one curve. At each denoising step it gives one mix
//! `s` ([`step_curve_mix`] at `t = 1 − σ` of that step), and **every** reference slot of the step,
//! native images and RefMods alike, is packed as `s · rows + (1 − s) · rows of the blurred latent`,
//! both noised with the slot's one augmentation draw. `s = 1` packs the unchanged rows. The curve
//! applies to native references without any RefMod, and it never removes a slot: at `s = 0`, at one
//! step or at all of them, the slots hold the fully blurred latents. A flat curve is no curve.
//!
//! [`H3ImageSlots::step_mixes`] is the one place the mixes come from: both engines, the execution
//! report and a preview without a model read it, and [`H3ImageStepRows`] decides when an engine
//! rebuilds its rows.

use gen_core::h3_image::{
    edit_reference_images, reference_noise_seed, reference_vae_size, H3ImageRefusal,
    MAX_REFERENCES, REFERENCE_AUG_STREAM, SIZE_STRIDE,
};
use gen_core::refmod::{
    resolve_composition, step_curve_mix, RefModBlockMix, RefModComposition, RefModCurveEnvelope,
    RefModEntryOptions, RefModFrameCurve, RefModLatentTensor, RefModStackEntry,
    ResolvedRefModBlock,
};
use gen_core::{Conditioning, Error, GenerationRequest, Result};

use crate::h3_refmod::{
    composition_step_curve, request_composition, request_refmod_entries, request_stack_entries,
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
/// Geometry and strengths only, so it needs no latent values ([`plan_image_slots`]).
#[derive(Clone, Debug)]
pub struct H3ImageSlots {
    native: usize,
    refmods: Vec<H3ImageRefModSlot>,
    blocks: Vec<ResolvedRefModBlock>,
    step_curve: Option<RefModCurveEnvelope>,
}

/// Resolve and check a request's reference slots. See [`image_slots`].
pub fn request_image_slots(req: &GenerationRequest) -> Result<H3ImageSlots> {
    image_slots(&req.conditioning, request_composition(req))
}

/// Resolve the reference slots `conditioning` and its request-level `composition` pack
/// ([`plan_image_slots`]), checking the native references and every RefMod's channels first. Reads
/// geometry only; the latents are mixed by [`H3ImageSlots::refmod_latents`].
pub fn image_slots(
    conditioning: &[Conditioning],
    composition: Option<&RefModComposition>,
) -> Result<H3ImageSlots> {
    let native = edit_reference_images(conditioning)?.len();
    plan_image_slots(native, &request_stack_entries(conditioning)?, composition)
}

/// The slots `native` image references and the RefMod stack `entries` take under `composition`,
/// from latent geometry alone: what a composition preview asks without a model or latent values.
/// More than [`MAX_REFERENCES`] combined slots are refused, naming the RefMod that went over.
pub fn plan_image_slots(
    native: usize,
    entries: &[RefModStackEntry<'_>],
    composition: Option<&RefModComposition>,
) -> Result<H3ImageSlots> {
    if native > MAX_REFERENCES {
        return Err(H3ImageRefusal::TooManyReferences { count: native }.into());
    }
    let identity = RefModComposition::default();
    let resolution = resolve_composition(entries, composition.unwrap_or(&identity))?;
    let mut refmods = Vec::new();
    let mut blocks = Vec::new();
    for b in resolution.blocks {
        let entry = &entries[b.entry];
        let strengths = match &b.mix {
            RefModBlockMix::Uniform(s) => vec![*s; entry.frames],
            RefModBlockMix::PerFrame(s) => s.clone(),
        };
        if strengths.iter().all(|&s| s == 0.0) || curve_is_zero_everywhere(entry.options) {
            continue;
        }
        let used = native + refmods.len();
        if used + entry.frames > MAX_REFERENCES {
            return Err(H3ImageRefusal::RefModSlots {
                refmod: b.entry,
                needed: entry.frames,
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
                grid: (entry.height, entry.width),
                strength,
                block: blocks.len(),
            }
        }));
        blocks.push(b);
    }
    Ok(H3ImageSlots {
        // Without a slot there is nothing to re-mix: the request is text-to-image.
        step_curve: composition_step_curve(composition).filter(|_| native + refmods.len() > 0),
        native,
        refmods,
        blocks,
    })
}

/// DiT rows one native reference image of `width x height` takes: one per 32 px cell of its VAE copy.
pub fn native_reference_tokens(width: u32, height: u32) -> usize {
    let (w, h) = reference_vae_size(width, height);
    ((w / SIZE_STRIDE).max(1) as usize) * ((h / SIZE_STRIDE).max(1) as usize)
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

    /// The request's denoising-step curve, when it has a slot to re-mix and the curve is not flat.
    pub fn step_curve(&self) -> Option<RefModCurveEnvelope> {
        self.step_curve
    }

    /// The mix every reference slot, native and RefMod, is packed at on each denoising step, given
    /// the steps' `t = 1 − σ` ([`SigmaSchedule::timesteps`](crate::h3_schedule::SigmaSchedule)):
    /// `1` packs the unchanged latent, `0` its blur. All `1` without a step curve.
    pub fn step_mixes(&self, timesteps: &[f32]) -> Vec<f32> {
        timesteps
            .iter()
            .map(|&t| {
                self.step_curve
                    .and_then(|curve| step_curve_mix(&curve, t))
                    .unwrap_or(1.0)
            })
            .collect()
    }

    /// [`Self::step_mixes`] when any step needs the blurred rows; `None` when every step packs the
    /// unchanged ones, so the render builds nothing extra.
    pub fn remixed_steps(&self, timesteps: &[f32]) -> Option<Vec<f32>> {
        Some(self.step_mixes(timesteps)).filter(|m| m.iter().any(|&s| s < 1.0))
    }

    /// The RefMod slots' latents out of `conditioning`, the request these slots were resolved from.
    /// A RefMod is mixed (and blurred) once, however many copies. `blur` adds what the
    /// denoising-step curve mixes toward: the blur of the mixed latent, as H3 video does.
    pub fn refmod_latents(
        &self,
        conditioning: &[Conditioning],
        blur: bool,
    ) -> Result<H3ImageRefModLatents> {
        let entries: Vec<_> = request_refmod_entries(conditioning).collect();
        let blocks = self
            .blocks
            .iter()
            .map(|b| {
                let (latent, _, _) = entries.get(b.entry).ok_or_else(|| {
                    Error::Msg(format!(
                        "minimax-h3-image: the request has no RefMod {}",
                        b.entry
                    ))
                })?;
                Ok(RefModReference {
                    latent: (*latent).clone(),
                    strength: b.strength,
                    mix: b.mix.clone(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mixed = RefModReference::host_latents(&blocks, blur)?;
        let clean = self
            .refmods
            .iter()
            .map(|s| Ok(mixed[s.block].effective.select_frames(&[s.frame])?))
            .collect::<Result<Vec<_>>>()?;
        let blurred = blur
            .then(|| {
                let blocks = mixed
                    .iter()
                    .map(|m| {
                        let values = m.blurred.as_deref().ok_or_else(|| {
                            Error::Msg("minimax-h3-image: a RefMod was not blurred".into())
                        })?;
                        Ok(RefModLatentTensor::new(
                            m.effective.shape(),
                            values.to_vec(),
                            m.effective.source_dtype(),
                        )?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.refmods
                    .iter()
                    .map(|s| Ok(blocks[s.block].select_frames(&[s.frame])?))
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        Ok(H3ImageRefModLatents { clean, blurred })
    }

    /// The execution-report value both backends record as `h3_image_reference_slots`: every slot in
    /// packed order, and per rendered image the seed of every slot's augmentation noise
    /// ([`reference_noise_seed`]; RefMod slots continue the native references' index).
    /// `step_mix_bits` is [`Self::step_mixes`] at the render's `timesteps`, one `f32` bit pattern per
    /// step for every slot at once.
    pub fn execution_fact(&self, image_seeds: &[u64], timesteps: &[f32]) -> serde_json::Value {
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
            "step_mix_bits": self
                .step_mixes(timesteps)
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>(),
        })
    }
}

/// Each RefMod slot's latent, `[24, 1, H, W]` in packed order.
#[derive(Clone, Debug)]
pub struct H3ImageRefModLatents {
    /// The stored latent unchanged at strength 1, otherwise mixed toward its blur.
    pub clean: Vec<RefModLatentTensor>,
    /// The blur of each `clean`, when asked for.
    pub blurred: Option<Vec<RefModLatentTensor>>,
}

/// One image's reference rows under a denoising-step curve: the unchanged rows, the blurred rows
/// (same slots, same augmentation noise) and the rows of the step last asked for. Rows are rebuilt
/// only when the mix differs from the previous step's, so a second pass over one step and
/// consecutive steps at one mix share them.
#[derive(Debug)]
pub struct H3ImageStepRows<T> {
    clean: T,
    blurred: T,
    mixes: Vec<f32>,
    current: Option<(f32, T)>,
}

impl<T> H3ImageStepRows<T> {
    /// `mixes` is [`H3ImageSlots::remixed_steps`] over the render's timesteps.
    pub fn new(clean: T, blurred: T, mixes: Vec<f32>) -> Self {
        Self {
            clean,
            blurred,
            mixes,
            current: None,
        }
    }

    /// The reference rows of denoising step `step`: `None` when it packs the unchanged rows, else
    /// `mix(clean, blurred, s)`, the engine's `s · clean + (1 − s) · blurred`.
    pub fn at<E: From<Error>>(
        &mut self,
        step: usize,
        mix: impl FnOnce(&T, &T, f32) -> std::result::Result<T, E>,
    ) -> std::result::Result<Option<&T>, E> {
        let s = *self.mixes.get(step).ok_or_else(|| {
            Error::Msg(format!(
                "minimax-h3-image step curve: step {step} is outside its {} steps",
                self.mixes.len()
            ))
        })?;
        if s >= 1.0 {
            self.current = None;
        } else if self.current.as_ref().map(|(held, _)| *held) != Some(s) {
            self.current = None;
            self.current = Some((s, mix(&self.clean, &self.blurred, s)?));
        }
        Ok(self.current.as_ref().map(|(_, rows)| rows))
    }
}

/// Device bytes a denoising-step curve adds to a render of `reference_rows` slot rows and
/// `image_rows` generated rows of `features` values. Four `f32` copies of the reference rows are live
/// at once: the clean rows, the blurred rows, the mixed rows, and those in the re-assembled packed
/// rows of one evaluation, which also copy the generated rows. `holds_blurred_latents` adds a fifth
/// for a backend that keeps the blurred latents through the denoise.
pub fn image_step_curve_bytes(
    reference_rows: u64,
    image_rows: u64,
    features: u64,
    holds_blurred_latents: bool,
) -> u64 {
    reference_rows
        .saturating_mul(4 + u64::from(holds_blurred_latents))
        .saturating_add(image_rows)
        .saturating_mul(features)
        .saturating_mul(4)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h3_schedule::SigmaSchedule;
    use gen_core::h3_image::H3ImageScheduler;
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
        let l = s.refmod_latents(&c, false).unwrap();
        assert!(l.blurred.is_none());
        let l = l.clean;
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
        let want: Vec<_> = crate::h3_refmod::request_refmod_resolution(&c, Some(&comp))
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
            let c = [c];
            let s = image_slots(&c, None).unwrap();
            assert!(s.is_empty() && s.refmod_latents(&c, false).unwrap().clean.is_empty());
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

    fn step_curve(
        direction: RefModCurveDirection,
        shape: RefModCurveShape,
        value: f32,
    ) -> RefModComposition {
        RefModComposition {
            step_curve: Some(RefModCurveEnvelope {
                direction,
                shape,
                value,
            }),
            ..Default::default()
        }
    }

    fn timesteps(scheduler: H3ImageScheduler) -> Vec<f32> {
        SigmaSchedule::h3_image(scheduler)
            .unwrap()
            .timesteps()
            .to_vec()
    }

    /// One mix per step, H3 video's, on every scheduler's own steps, whatever slots the request
    /// packs. Without any RefMod the native references are re-mixed all the same.
    #[test]
    fn every_slot_follows_h3_video_s_mix_at_the_render_s_own_steps() {
        for scheduler in [
            H3ImageScheduler::Published,
            H3ImageScheduler::from_name("beta").unwrap(),
            H3ImageScheduler::from_name("normal").unwrap(),
        ] {
            let t = timesteps(scheduler);
            for direction in RefModCurveDirection::ALL {
                for shape in RefModCurveShape::ALL {
                    let comp = step_curve(direction, shape, 0.8);
                    let envelope = comp.step_curve.unwrap();
                    let want: Vec<f32> = t
                        .iter()
                        .map(|&t| step_curve_mix(&envelope, t).unwrap_or(1.0))
                        .collect();
                    for c in [
                        vec![images(1)],
                        vec![refmod(1, 1.0, copies(2))],
                        vec![refmod(2, 0.5, copies(1)), images(2)],
                    ] {
                        let s = image_slots(&c, Some(&comp)).unwrap();
                        assert_eq!(s.step_curve(), Some(envelope));
                        assert_eq!(s.step_mixes(&t), want, "{direction:?} {shape:?}");
                    }
                }
            }
        }
        // A straight fade is sigma itself on the published grid, and its mirror is 1 - sigma.
        let t = timesteps(H3ImageScheduler::Published);
        let c = [refmod(1, 1.0, copies(1))];
        let mixes = |direction| {
            let comp = step_curve(direction, RefModCurveShape::Linear, 1.0);
            image_slots(&c, Some(&comp)).unwrap().step_mixes(&t)
        };
        let fade_out = mixes(RefModCurveDirection::ConceptAtEnd);
        let fade_in = mixes(RefModCurveDirection::ConceptAtStart);
        assert_eq!((fade_out.len(), fade_out[0], fade_in[0]), (6, 1.0, 0.0));
        for (i, sigma) in gen_core::h3_image::SIGMAS[..6].iter().enumerate() {
            assert!((fade_out[i] - sigma).abs() < 1e-6, "step {i}");
            assert!((fade_in[i] - (1.0 - sigma)).abs() < 1e-6, "step {i}");
        }
        // Any step count: the mixes follow the timesteps given.
        let comp = step_curve(
            RefModCurveDirection::ConceptAtEnd,
            RefModCurveShape::Linear,
            1.0,
        );
        let s = image_slots(&c, Some(&comp)).unwrap();
        assert_eq!(s.step_mixes(&[0.0, 0.25]), [1.0, 0.75]);
    }

    /// A flat curve, or none, re-mixes nothing. So does any curve on a request without a slot: it
    /// is text-to-image.
    #[test]
    fn a_flat_curve_is_no_curve_and_text_to_image_has_none() {
        let t = timesteps(H3ImageScheduler::Published);
        let flat = RefModComposition {
            step_curve: Some(RefModCurveEnvelope::FLAT),
            ..Default::default()
        };
        let fade = RefModComposition {
            step_curve: Some(RefModCurveEnvelope::UPSTREAM_NODE_DEFAULT),
            ..Default::default()
        };
        let one = || vec![refmod(1, 1.0, copies(1))];
        let dropped = || vec![refmod(1, 0.0, copies(1))];
        for (c, comp) in [
            (one(), None),
            (one(), Some(&flat)),
            (vec![images(1)], Some(&flat)),
            (dropped(), Some(&fade)),
            (Vec::new(), Some(&fade)),
        ] {
            let s = image_slots(&c, comp).unwrap();
            assert_eq!(s.step_curve(), None);
            assert_eq!(s.remixed_steps(&t), None);
            assert_eq!(s.step_mixes(&t), [1.0; 6]);
        }
        assert!(image_slots(&dropped(), Some(&fade)).unwrap().is_empty());
        // Beside a native reference the dropped RefMod leaves the curve to the native one.
        let mut c = dropped();
        c.push(images(1));
        let s = image_slots(&c, Some(&fade)).unwrap();
        assert_eq!(s.len(), 1);
        assert!(s.remixed_steps(&t).is_some());
    }

    /// Zero at every step keeps every slot, fully blurred: H3 video's rule. Only a strength, a
    /// retention or a frame curve of zero removes a slot.
    #[test]
    fn a_step_curve_of_zero_keeps_every_slot_blurred() {
        let zero = step_curve(
            RefModCurveDirection::Constant,
            RefModCurveShape::Linear,
            0.0,
        );
        let s = image_slots(&[images(1), refmod(2, 1.0, copies(2))], Some(&zero)).unwrap();
        assert_eq!((s.native(), s.len()), (1, 5));
        let t = timesteps(H3ImageScheduler::Published);
        assert_eq!(s.remixed_steps(&t), Some(vec![0.0; 6]));
        let bad = step_curve(
            RefModCurveDirection::Constant,
            RefModCurveShape::Linear,
            1.5,
        );
        assert!(image_slots(&[images(1)], Some(&bad)).is_err());
    }

    /// What a step mixes toward is the blur of the slot's own mixed latent, per copy and frame.
    #[test]
    fn the_blurred_latents_are_the_blur_of_the_mixed_ones() {
        let c = [
            refmod(3, 1.0, copies(2)),
            refmod(2, 1.0, curve(vec![1.0, 0.5])),
            refmod(1, 0.5, copies(1)),
        ];
        let l = image_slots(&c, None)
            .unwrap()
            .refmod_latents(&c, true)
            .unwrap();
        let blurred = l.blurred.unwrap();
        assert_eq!((l.clean.len(), blurred.len()), (9, 9));
        for (slot, (clean, blurred)) in l.clean.iter().zip(&blurred).enumerate() {
            assert_eq!(
                blurred.data(),
                gen_core::refmod::blur_latent(clean.data(), clean.shape()),
                "slot {slot}"
            );
            assert_ne!(clean.data(), blurred.data(), "slot {slot}");
        }
    }

    /// Rows are rebuilt on the steps whose mix changed and on no other, and a step at 1 uses the
    /// unchanged ones.
    #[test]
    fn rows_are_rebuilt_only_when_the_mix_changes() {
        let mut rows = H3ImageStepRows::new(10.0f32, 2.0, vec![1.0, 0.5, 0.5, 0.0, 1.0, 0.0]);
        let mut built = Vec::new();
        let mut seen = Vec::new();
        for step in 0..6 {
            // Twice per step: the conditional pass, then the perturbed one.
            for _ in 0..2 {
                let got = rows
                    .at(step, |clean, blurred, s| -> Result<f32> {
                        built.push(step);
                        Ok(s * clean + (1.0 - s) * blurred)
                    })
                    .unwrap()
                    .copied();
                seen.push(got);
            }
        }
        assert_eq!(built, [1, 3, 5]);
        let want = [None, Some(6.0), Some(6.0), Some(2.0), None, Some(2.0)];
        for (step, want) in want.into_iter().enumerate() {
            assert_eq!(seen[2 * step..2 * step + 2], [want, want], "step {step}");
        }
        assert!(rows.at(6, |c, _, _| -> Result<f32> { Ok(*c) }).is_err());
    }

    /// The geometry-only plan a preview asks for is the plan a render packs.
    #[test]
    fn the_geometry_plan_matches_the_request_s() {
        let options = copies(2);
        let comp = RefModComposition {
            retention: 0.5,
            ..step_curve(
                RefModCurveDirection::ConceptAtEnd,
                RefModCurveShape::Linear,
                1.0,
            )
        };
        let c = [images(2), refmod(3, 0.8, options.clone())];
        let entry = |frames| RefModStackEntry {
            frames,
            height: 4,
            width: 6,
            strength: 0.8,
            options: &options,
        };
        let plan = plan_image_slots(2, &[entry(3)], Some(&comp)).unwrap();
        let render = image_slots(&c, Some(&comp)).unwrap();
        assert_eq!(plan.refmods(), render.refmods());
        assert_eq!((plan.len(), plan.refmod_tokens()), (8, 6 * 6));
        assert_eq!(plan.step_curve(), render.step_curve());
        let e = plan_image_slots(11, &[entry(3)], None).unwrap_err();
        assert!(e.to_string().contains("RefMod 0 "), "{e}");
        assert!(plan_image_slots(17, &[], None).is_err());
        assert_eq!(native_reference_tokens(4096, 3000), 87 * 64);
        assert_eq!(native_reference_tokens(1024, 1024), 32 * 32);
        // The latents come from the request the slots were resolved from.
        assert!(plan.refmod_latents(&[images(1)], false).is_err());
    }

    /// RefMod slots continue the native references' noise index, and the report lists every slot's
    /// seed for every rendered image.
    #[test]
    fn the_report_lists_every_slot_and_its_seed() {
        let s = image_slots(&[refmod(2, 1.0, copies(1)), images(1)], None).unwrap();
        let fact = s.execution_fact(&[7, 8], &[0.0, 0.5]);
        assert_eq!(fact["slots"].as_array().unwrap().len(), 3);
        let full = 1.0f32.to_bits();
        assert_eq!(fact["step_mix_bits"], serde_json::json!([full, full]));
        let comp = step_curve(
            RefModCurveDirection::ConceptAtEnd,
            RefModCurveShape::Linear,
            1.0,
        );
        let curved = image_slots(&[images(1)], Some(&comp)).unwrap();
        assert_eq!(
            curved.execution_fact(&[7], &[0.0, 0.5])["step_mix_bits"],
            serde_json::json!([full, 0.5f32.to_bits()])
        );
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
