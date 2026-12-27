//! Finishing a Krea 2 edit on the region it changes (SW-7695), the Candle twin of
//! `mlx-gen-krea::edit_region`. The first steps run on the whole frame;
//! [`gen_core_family::krea_edit_region`] reads where the edit is going from the model's clean
//! prediction; the remaining steps run on that region's crop, which is pasted back into the source.
//! With no region, or one that covers too much of the frame, the same trajectory simply continues on
//! the whole frame, so the result is the ordinary edit.

use std::cell::{Cell, RefCell};

use candle_gen::candle_core::{DType, Tensor};
use candle_gen::gen_core::imageops::resize_bicubic_u8;
use candle_gen::gen_core::sampling::{
    canonical_solver_or_euler, step_index_for_eval, ModelSampling, SolverRunState,
    TimestepConvention,
};
use candle_gen::gen_core::{
    CancelFlag, EditRegionReport, EditRegionSpec, Image, PreviewSink, Progress, WholeFrameReason,
};
use candle_gen::preview::PreviewHook;
use candle_gen::{check_cancel, CandleError, CandleLatentOps, Result};
use gen_core_family::krea_edit_region::{
    crop_image, find_edit_region, fit_reference, fit_source, paste_edit_region, unit_pixels,
    EditRegion, RegionBox,
};

/// Pixels per latent cell.
const LATENT_SCALE: usize = 8;

/// The model work of a region edit. `C` is the conditioning for finishing on a crop.
#[allow(clippy::type_complexity)]
pub(crate) struct RegionModel<'a, C> {
    /// Encode a picture whose sides are multiples of 16 to its clean latent.
    pub(crate) encode: &'a dyn Fn(&Image) -> Result<Tensor>,
    /// Decode a clean latent at its own size.
    pub(crate) decode: &'a dyn Fn(&Tensor) -> Result<Image>,
    /// The conditioning for a `(width, height)` crop and its references' clean latents.
    pub(crate) condition: &'a dyn Fn((u32, u32), &[Tensor]) -> Result<C>,
    /// The velocity at a sigma and step, on the whole frame or on the crop conditioned by `C`.
    pub(crate) velocity: &'a dyn Fn(&Tensor, f32, usize, Option<&C>) -> Result<Tensor>,
}

/// One image's inputs to [`render_region`].
pub(crate) struct RegionRender<'a> {
    pub(crate) sources: &'a [Image],
    /// The first source's clean latent on the whole frame.
    pub(crate) source_latent: &'a Tensor,
    pub(crate) size: (u32, u32),
    pub(crate) spec: EditRegionSpec,
    /// Whole-frame steps before the region is read; `1..steps`.
    pub(crate) read_step: usize,
    pub(crate) sigmas: &'a [f32],
    pub(crate) noise: Tensor,
    pub(crate) seed: u64,
    pub(crate) sampler: Option<&'a str>,
    pub(crate) cancel: &'a CancelFlag,
    pub(crate) preview: &'a PreviewSink,
}

/// The crop the remaining steps run on.
struct ActiveRegion<C> {
    region: EditRegion,
    source: Image,
    conditioning: C,
}

/// The step to read the region after, or why this edit runs whole-frame from the start.
pub(crate) fn splittable(
    decoder_changes_size: bool,
    read_step: Option<usize>,
) -> std::result::Result<usize, WholeFrameReason> {
    if decoder_changes_size {
        return Err(WholeFrameReason::DecoderChangesSize);
    }
    read_step.ok_or(WholeFrameReason::TooFewSteps)
}

pub(crate) fn render_region<C>(
    render: RegionRender<'_>,
    model: RegionModel<'_, C>,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<(Image, EditRegionReport)> {
    let RegionRender {
        sources,
        source_latent,
        size: (width, height),
        spec,
        read_step,
        sigmas,
        noise,
        seed,
        sampler,
        cancel,
        preview,
    } = render;
    let total_steps = sigmas.len().saturating_sub(1);
    if read_step == 0 || read_step >= total_steps {
        return Err(CandleError::Msg(format!(
            "krea edit region: cannot read the region after step {read_step} of {total_steps}"
        )));
    }
    let (scene, others) = sources
        .split_first()
        .ok_or_else(|| CandleError::Msg("krea edit region: a source image is required".into()))?;
    let source = fit_source(scene, width, height, resize_bicubic_u8)?;
    let solver = canonical_solver_or_euler(sampler);

    let prediction: RefCell<Option<Tensor>> = RefCell::new(None);
    let active: RefCell<Option<ActiveRegion<C>>> = RefCell::new(None);
    let share = Cell::new(None);
    let mut evaluations = 0usize;

    let predict = |x: &Tensor, sigma: f32| -> Result<Tensor> {
        let step = step_index_for_eval(solver, evaluations, total_steps);
        evaluations += 1;
        let active = active.borrow();
        let crop = active.as_ref().map(|active| &active.conditioning);
        let velocity = (model.velocity)(x, sigma, step, crop)?;
        // The last evaluation at the last whole-frame step's own sigma is that step's prediction;
        // a Heun corrector of the step before evaluates there first.
        if active.is_none() && sigma == sigmas[read_step - 1] {
            let clean = (x.to_dtype(DType::F32)? - (&velocity * f64::from(sigma))?)?;
            prediction.replace(Some(clean));
        }
        Ok(velocity)
    };

    // The region found in the prediction, when it is worth finishing on its own.
    let read_region = || -> Result<Option<EditRegion>> {
        let clean = prediction.take().ok_or_else(|| {
            CandleError::Msg("krea edit region: the sampler made no prediction to read".into())
        })?;
        check_cancel(cancel)?;
        let picture = (model.decode)(&clean)?;
        check_cancel(cancel)?;
        let found = find_edit_region(&unit_pixels(&picture), &source)?;
        if let (Some(dir), Ok(name)) = (
            std::env::var_os("MODEL_PROOF_OUTPUT_DIR"),
            std::env::var("KREA_DIAG_NAME"),
        ) {
            let round = (model.decode)(&source_latent.to_dtype(DType::F32)?)?;
            for (kind, image) in [("early", &picture), ("vae", &round)] {
                std::fs::write(
                    std::path::Path::new(&dir).join(format!("{name}-{kind}.rgb")),
                    &image.pixels,
                )
                .unwrap();
                let share = find_edit_region(&unit_pixels(image), &source)?.map(|r| {
                    (
                        r.bounds,
                        r.bounds.frame_share(width as usize, height as usize),
                    )
                });
                println!("DIAG {name} {kind}: {share:?}");
            }
        }
        check_cancel(cancel)?;
        Ok(found.filter(|region| {
            let covers = region.bounds.frame_share(width as usize, height as usize) as f32;
            share.set(Some(covers));
            covers <= spec.max_share
        }))
    };
    let encode = |image: &Image| -> Result<Tensor> {
        let latent = (model.encode)(image)?;
        check_cancel(cancel)?;
        Ok(latent)
    };
    let mut at_boundary = |_phase: usize,
                           step: usize,
                           _ops: &CandleLatentOps,
                           _sampling: &dyn ModelSampling,
                           latents: &Tensor,
                           state: &mut SolverRunState<CandleLatentOps>|
     -> Result<Tensor> {
        let Some(region) = read_region()? else {
            return Ok(latents.clone());
        };
        let crop = crop_image(&source, &region.bounds)?;
        let mut references = vec![encode(&crop)?];
        for other in others {
            references.push(encode(&fit_reference(
                other,
                crop.width,
                crop.height,
                resize_bicubic_u8,
            )?)?);
        }
        let latent = crop_latent(latents, &region.bounds)?;
        let conditioning = (model.condition)((crop.width, crop.height), &references)?;
        active.replace(Some(ActiveRegion {
            region,
            source: crop,
            conditioning,
        }));
        // What a multistep solver or the step cache remembers belongs to the whole frame.
        *state = SolverRunState::new_at_step(solver, sigmas, step);
        candle_gen::step_cache::reset_cache();
        Ok(latent)
    };

    // Around the crop the finished picture is the source, so the preview shows it there.
    let previews = PreviewHook::new(preview, |latents| match active.borrow().as_ref() {
        Some(active) => crate::preview::project(&place_latent(
            source_latent,
            latents,
            &active.region.bounds,
        )?),
        None => crate::preview::project(latents),
    });
    let latent = candle_gen::run_flow_sampler_with_phase_transition_spans(
        sampler,
        TimestepConvention::Sigma,
        sigmas,
        &[0..read_step, read_step..total_steps],
        None,
        false,
        noise,
        seed,
        cancel,
        on_progress,
        Some(&previews),
        predict,
        Some(&mut at_boundary),
    )?;
    drop(previews);

    on_progress(Progress::Decoding);
    let decoded = (model.decode)(&latent)?;
    let Some(ActiveRegion {
        region,
        source: crop,
        ..
    }) = active.into_inner()
    else {
        let frame_share = share.get();
        let reason = match frame_share {
            Some(_) => WholeFrameReason::RegionTooLarge,
            None => WholeFrameReason::NoRegionFound,
        };
        return Ok((
            decoded,
            EditRegionReport::WholeFrame {
                reason,
                frame_share,
            },
        ));
    };
    check_cancel(cancel)?;
    if (decoded.width, decoded.height) != (crop.width, crop.height) {
        return Err(CandleError::Msg(format!(
            "krea edit region: the decoder returned {}x{} for a {}x{} region",
            decoded.width, decoded.height, crop.width, crop.height
        )));
    }
    let image = paste_edit_region(&source, &unit_pixels(&decoded), &region)?;
    let report = EditRegionReport::Region {
        x: region.bounds.x0 as u32,
        y: region.bounds.y0 as u32,
        width: crop.width,
        height: crop.height,
        frame_share: share.get().unwrap_or_default(),
        read_after_steps: read_step as u32,
    };
    Ok((image, report))
}

/// `(top, left, height, width)` of pixel `bounds` on the latent grid.
fn latent_bounds(bounds: &RegionBox) -> (usize, usize, usize, usize) {
    (
        bounds.y0 / LATENT_SCALE,
        bounds.x0 / LATENT_SCALE,
        bounds.height() / LATENT_SCALE,
        bounds.width() / LATENT_SCALE,
    )
}

fn crop_latent(latent: &Tensor, bounds: &RegionBox) -> Result<Tensor> {
    let (top, left, height, width) = latent_bounds(bounds);
    Ok(latent
        .narrow(2, top, height)?
        .narrow(3, left, width)?
        .contiguous()?)
}

/// `frame` with `crop` in place of the latents under `bounds`.
fn place_latent(frame: &Tensor, crop: &Tensor, bounds: &RegionBox) -> Result<Tensor> {
    let (top, left, height, width) = latent_bounds(bounds);
    let (batch, channels, _, _) = frame.dims4()?;
    Ok(frame.slice_assign(
        &[0..batch, 0..channels, top..top + height, left..left + width],
        &crop.to_dtype(frame.dtype())?,
    )?)
}

#[cfg(test)]
mod tests;
