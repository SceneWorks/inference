//! Finishing a Krea 2 edit on the region it changes (SW-7694). The first steps run on the whole
//! frame; [`gen_core_family::krea_edit_region`] reads where the edit is going from the model's clean
//! prediction; the remaining steps run on that region's crop, which is pasted back into the source.
//! With no region, or one that covers too much of the frame, the same trajectory simply continues on
//! the whole frame and is read once more; failing that too, the result is the ordinary edit.
//!
//! Memory: the ordinary edit's estimate covers this one. Its references are encoded and its result is
//! decoded at the whole frame while the transformer is loaded; the reads and the region's references
//! repeat that work, one at a time, at the same size or smaller and with the same decode tiling. What
//! a region keeps besides is its latents and its references' embedded tokens.

use std::cell::{Cell, RefCell};

use gen_core_family::krea_edit_region::{
    crop_image, find_edit_region, fit_reference, fit_source, paste_edit_region, unit_pixels,
    EditRegion, RegionBox,
};
use mlx_gen::attention::slice_axis;
use mlx_gen::exec_policy::{materialize, materialize_all};
use mlx_gen::gen_core::imageops::resize_lanczos_u8;
use mlx_gen::gen_core::sampling::{
    canonical_solver_or_euler, step_index_for_eval, SolverRunState, TimestepConvention,
};
use mlx_gen::gen_core::{EditRegionReport, EditRegionSpec, PreviewSink, WholeFrameReason};
use mlx_gen::media::Image;
use mlx_gen::sampler::{run_flow_sampler_with_phase_transition_spans, SamplerRun};
use mlx_gen::{CancelFlag, Error, LatentDecoder, Progress, Result};
use mlx_rs::ops::{concatenate_axis, multiply, subtract};
use mlx_rs::{Array, Dtype};

use crate::pipeline::{EditPlan, KreaHeavy, KreaPreview, PagStep, TurboOptions};
use crate::vae::VAE_COMPRESSION;

/// The model work of a region edit. `C` is the conditioning for finishing on a crop.
#[allow(clippy::type_complexity)]
pub(crate) struct RegionModel<'a, C> {
    /// Encode a picture whose sides are multiples of 16 to its clean latent.
    pub(crate) encode: &'a dyn Fn(&Image) -> Result<Array>,
    /// Decode the early prediction, at the output size.
    pub(crate) decode_prediction: &'a dyn Fn(&Array) -> Result<Image>,
    /// Decode the finished latent.
    pub(crate) decode_final: &'a dyn Fn(&Array) -> Result<Image>,
    /// The conditioning for finishing on a cropped latent with its references' clean latents.
    pub(crate) condition: &'a dyn Fn(&Array, &[Array]) -> Result<C>,
    /// The velocity at a sigma and step, on the whole frame or on the crop conditioned by `C`.
    pub(crate) velocity: &'a dyn Fn(&Array, f32, usize, Option<&C>) -> Result<Array>,
}

/// One image's inputs to [`render_region`].
pub(crate) struct RegionRender<'a> {
    pub(crate) sources: &'a [&'a Image],
    /// The first source's clean latent on the whole frame.
    pub(crate) source_latent: &'a Array,
    pub(crate) size: (u32, u32),
    pub(crate) spec: EditRegionSpec,
    /// Whole-frame steps before the region is first read; `1..steps`.
    pub(crate) read_step: usize,
    pub(crate) sigmas: &'a [f32],
    pub(crate) noise: Array,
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
    read_after_steps: usize,
}

impl KreaHeavy {
    /// [`render_edit_from`](Self::render_edit_from) with `spec`: finish on the changed region when
    /// there is one. Requests it cannot split render whole-frame and say why.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn render_edit_region_from(
        &self,
        plan: &EditPlan,
        sources: &[&Image],
        spec: EditRegionSpec,
        guidance: f32,
        distilled: bool,
        opts: &TurboOptions,
        decoder: Option<&dyn LatentDecoder>,
        keep: usize,
        cancel: &CancelFlag,
        preview: &PreviewSink,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Image, EditRegionReport)> {
        let full = plan.schedule(distilled, opts);
        let sigmas = &full[..keep.min(full.len())];
        let read_step = spec.read_step(sigmas.len().saturating_sub(1));
        let changes_size = decoder.is_some_and(LatentDecoder::is_pid_override);
        let read_step = match splittable(changes_size, read_step) {
            Ok(read_step) => read_step,
            Err(reason) => {
                let image = self.render_edit_from(
                    plan,
                    guidance,
                    distilled,
                    opts,
                    decoder,
                    keep,
                    cancel,
                    preview,
                    on_progress,
                )?;
                return Ok((
                    image,
                    EditRegionReport::WholeFrame {
                        reason,
                        frame_share: None,
                    },
                ));
            }
        };
        let tiling = opts.decode_tiling(false)?;
        let total_steps = sigmas.len().saturating_sub(1);
        let dit = self.dit();
        let block_window = dit.block_window(opts.transformer_window_size, cancel)?;
        let attention = opts.attention_plan(cancel);
        render_region(
            RegionRender {
                sources,
                source_latent: plan.source_latent(),
                size: (opts.width, opts.height),
                spec,
                read_step,
                sigmas,
                noise: crate::pipeline::init_noise(opts.height, opts.width, opts.seed)?,
                seed: opts.seed,
                sampler: opts.sampler.as_deref(),
                cancel,
                preview,
            },
            RegionModel {
                encode: &|image| self.encode_reference(image, image.width, image.height),
                decode_prediction: &|latent| {
                    self.decode_latents_with_tiling(latent, None, tiling.as_ref(), cancel)
                },
                decode_final: &|latent| self.decode_latents(latent, decoder, opts, cancel),
                condition: &|latent, references| plan.for_region(dit, latent, references),
                velocity: &|x, sigma, step, region| {
                    Self::edit_velocity_budgeted(
                        dit,
                        x,
                        &Array::from_slice(&[sigma], &[1]),
                        region.unwrap_or(plan),
                        guidance,
                        PagStep::for_step(plan.pag.as_ref(), step, total_steps),
                        block_window,
                        attention,
                    )
                },
            },
            on_progress,
        )
    }
}

/// The step to read the region after, or why this edit runs whole-frame from the start.
fn splittable(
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
        return Err(Error::Msg(format!(
            "krea edit region: cannot read the region after step {read_step} of {total_steps}"
        )));
    }
    let (scene, others) = sources
        .split_first()
        .ok_or_else(|| Error::Msg("krea edit region: a source image is required".into()))?;
    let source = fit_source(scene, width, height, resize_lanczos_u8)?;
    let solver = canonical_solver_or_euler(sampler);
    let second_read = EditRegionSpec::second_read_step(read_step, total_steps);
    let next_read = Cell::new(read_step);
    let previews = KreaPreview::new(preview, sigmas);

    let prediction: RefCell<Option<Array>> = RefCell::new(None);
    let active: RefCell<Option<ActiveRegion<C>>> = RefCell::new(None);
    let share = Cell::new(None);
    let mut evaluations = 0usize;

    let mut predict = |x: &Array, sigma: f32| -> Result<Array> {
        let step = step_index_for_eval(solver, evaluations, total_steps);
        evaluations += 1;
        let active = active.borrow();
        let crop = active.as_ref().map(|active| &active.conditioning);
        let velocity = (model.velocity)(x, sigma, step, crop)?.as_dtype(Dtype::Float32)?;
        // The last evaluation at the last step before the read, at its own sigma, is its prediction;
        // a Heun corrector of the step before evaluates there first.
        if active.is_none() && sigma == sigmas[next_read.get() - 1] {
            let clean = subtract(x, &multiply(&velocity, Array::from_slice(&[sigma], &[1]))?)?;
            prediction.replace(Some(clean));
        }
        Ok(velocity)
    };

    let check_cancel = || {
        if cancel.is_cancelled() {
            Err(Error::Canceled)
        } else {
            Ok(())
        }
    };
    // The region found in the prediction, when it is worth finishing on its own.
    let read_region = |latents: &Array| -> Result<Option<EditRegion>> {
        let clean = prediction.take().ok_or_else(|| {
            Error::Msg("krea edit region: the sampler made no prediction to read".into())
        })?;
        // MLX is lazy: run the last whole-frame step here, so a cancel during it skips the decode.
        materialize_all([&clean, latents])?;
        check_cancel()?;
        let picture = (model.decode_prediction)(&clean)?;
        check_cancel()?;
        let found = find_edit_region(&unit_pixels(&picture), &source)?;
        check_cancel()?;
        share.set(None);
        Ok(found.filter(|region| {
            let covers = region.bounds.frame_share(width as usize, height as usize) as f32;
            share.set(Some(covers));
            covers <= spec.max_share
        }))
    };
    let encode = |image: &Image| -> Result<Array> {
        let latent = (model.encode)(image)?;
        materialize(&latent)?;
        check_cancel()?;
        Ok(latent)
    };
    let edges: Vec<usize> = std::iter::once(0)
        .chain([read_step])
        .chain(second_read)
        .chain([total_steps])
        .collect();
    let spans: Vec<_> = edges.windows(2).map(|edge| edge[0]..edge[1]).collect();
    let mut at_boundary = |_phase: usize,
                           step: usize,
                           _ops: &mlx_gen::sampler::MlxLatentOps,
                           _sampling: &dyn mlx_gen::gen_core::sampling::ModelSampling,
                           latents: &Array,
                           state: &mut SolverRunState<mlx_gen::sampler::MlxLatentOps>|
     -> Result<Array> {
        if active.borrow().is_some() {
            return Ok(latents.clone());
        }
        let Some(region) = read_region(latents)? else {
            next_read.set(second_read.unwrap_or(read_step));
            return Ok(latents.clone());
        };
        let crop = crop_image(&source, &region.bounds)?;
        let mut references = vec![encode(&crop)?];
        for other in others {
            references.push(encode(&fit_reference(
                other,
                crop.width,
                crop.height,
                resize_lanczos_u8,
            )?)?);
        }
        let latent = crop_latent(latents, &region.bounds)?;
        let conditioning = (model.condition)(&latent, &references)?;
        active.replace(Some(ActiveRegion {
            region,
            source: crop,
            conditioning,
            read_after_steps: step,
        }));
        // What a multistep solver or the step cache remembers belongs to the whole frame.
        *state = SolverRunState::new_at_step(solver, sigmas, step);
        mlx_gen::step_cache::reset_cache();
        Ok(latent)
    };

    let latent = {
        let _compile_glue = mlx_gen::nn::CompileGlueGuard::enable();
        run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name: sampler,
                sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            noise,
            &spans,
            None,
            |x, sigma| {
                if !preview.is_active() {
                    return;
                }
                // Around the crop the finished picture is the source, so the preview shows it there.
                let framed = active
                    .borrow()
                    .as_ref()
                    .map(|active| place_latent(source_latent, x, &active.region.bounds));
                match framed {
                    Some(Ok(framed)) => previews.emit(sigma, &framed),
                    Some(Err(_)) => {}
                    None => previews.emit(sigma, x),
                }
            },
            &mut predict,
            Some(&mut at_boundary),
        )?
    };

    on_progress(Progress::Decoding);
    let decoded = (model.decode_final)(&latent)?;
    let Some(ActiveRegion {
        region,
        source: crop,
        read_after_steps,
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
    check_cancel()?;
    if (decoded.width, decoded.height) != (crop.width, crop.height) {
        return Err(Error::Msg(format!(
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
        read_after_steps: read_after_steps as u32,
    };
    Ok((image, report))
}

/// `(top, left, height, width)` of pixel `bounds` on the latent grid.
fn latent_bounds(bounds: &RegionBox) -> (i32, i32, i32, i32) {
    let scale = VAE_COMPRESSION as usize;
    (
        (bounds.y0 / scale) as i32,
        (bounds.x0 / scale) as i32,
        (bounds.height() / scale) as i32,
        (bounds.width() / scale) as i32,
    )
}

fn crop_latent(latent: &Array, bounds: &RegionBox) -> Result<Array> {
    let (top, left, height, width) = latent_bounds(bounds);
    slice_axis(&slice_axis(latent, 2, top, height)?, 3, left, width)
}

/// `frame` with `crop` in place of the latents under `bounds`.
fn place_latent(frame: &Array, crop: &Array, bounds: &RegionBox) -> Result<Array> {
    let (top, left, height, width) = latent_bounds(bounds);
    let around = |latent: &Array, inner: &Array, axis: i32, start: i32, length: i32| {
        let end = start + length;
        let limit = latent.shape()[axis as usize];
        let mut parts = Vec::with_capacity(3);
        if start > 0 {
            parts.push(slice_axis(latent, axis, 0, start)?);
        }
        parts.push(inner.clone());
        if end < limit {
            parts.push(slice_axis(latent, axis, end, limit - end)?);
        }
        Result::Ok(concatenate_axis(&parts.iter().collect::<Vec<_>>(), axis)?)
    };
    let rows = slice_axis(frame, 2, top, height)?;
    let band = around(&rows, &crop.as_dtype(frame.dtype())?, 3, left, width)?;
    around(frame, &band, 2, top, height)
}

#[cfg(test)]
mod tests;
