//! Ordered AE reference preparation from frozen `pipeline.py:129..176` and `generate.py:65..77`.
//! Generation references are NOT Qwen vision inputs and never initialize the noisy output state.
//! PUP has a separate multimodal preprocessing policy; do not reuse its white composite/JPEG.
use super::{DOWNSAMPLING_RATIO, MAX_SIDE, MIN_SIDE};
pub use gen_core::flux3::references::ReferenceOutputSize;
use gen_core::{Error, Image, Result};

pub const MAX_REFERENCES: usize = 10;
pub const MATCH_MAX_PIXELS: u64 = 4 * 1024 * 1024;
pub const MULTI_REFERENCE_MAX_PIXELS: u64 = 1024 * 1024;

/// Pixel-coordinate correspondence. Source coordinates refer to the EXIF-oriented RGB input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceGeometry {
    /// Optional caller framing, before this model's own encoder preparation.
    pub input_fit: Option<gen_core::imageops::fit::FitGeometry>,
    pub source_size: (u32, u32),
    pub fitted_size: (u32, u32),
    /// Kept rectangle after model resizing of the optionally caller-fitted frame.
    pub source_region: [u32; 4],
    /// Placement of that rectangle on the conditioning canvas.
    pub canvas_region: [u32; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputGeometry {
    pub canvas: (u32, u32),
    /// Upstream crops a padded single reference's output only if neither side was specified.
    pub crop: Option<[u32; 4]>,
}

/// Allocation-free geometry/token contract for admission before native components are loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferencePlan {
    pub geometry: Vec<ReferenceGeometry>,
    pub canvases: Vec<(u32, u32)>,
    pub output: OutputGeometry,
    /// Sum of H/16 * W/16 AE tokens; base packs this context in BOTH CFG samples.
    pub conditioning_tokens: u64,
}

impl ReferencePlan {
    /// Reference-only admission facts. Keep every actual `(width,height)` canvas
    /// in attachment order: equal areas need not have equal backend workspaces.
    /// The backend evaluates its actual AE precision/tile estimator over ALL of
    /// these shapes; this pure geometry layer makes no peak-memory claim.
    pub fn memory_resources(&self) -> Result<gen_core::MemoryReferenceResourceFacts> {
        if self.canvases.is_empty()
            || self.canvases.len() > MAX_REFERENCES
            || self.canvases.len() != self.geometry.len()
        {
            return Err(invalid("incomplete reference resource plan"));
        }
        let tokens = self
            .canvases
            .iter()
            .try_fold(0_u64, |total, &(width, height)| {
                if width == 0
                    || height == 0
                    || !width.is_multiple_of(16)
                    || !height.is_multiple_of(16)
                {
                    return Err(invalid(
                        "reference resource canvas is not on the source 16px grid",
                    ));
                }
                let tokens = u64::from(width / 16) * u64::from(height / 16);
                total
                    .checked_add(tokens)
                    .ok_or_else(|| invalid("reference token sum overflow"))
            })?;
        if tokens != self.conditioning_tokens {
            return Err(invalid(
                "reference token count disagrees with actual canvases",
            ));
        }
        Ok(gen_core::MemoryReferenceResourceFacts {
            conditioning_tokens: tokens,
            prepared_canvases: self.canvases.clone(),
        })
    }
}

pub struct PreparedReferences {
    pub images: Vec<Image>,
    pub geometry: Vec<ReferenceGeometry>,
    pub output: OutputGeometry,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Unsupported(format!("flux3 references: {}", message.into()))
}

/// The fitted size and padded canvas, including the source's iterative padded-area budget.
pub fn reference_canvas(width: u32, height: u32) -> Result<((u32, u32), (u32, u32))> {
    if width == 0 || height == 0 {
        return Err(invalid("empty image dimensions"));
    }
    let mut scale = 1.0_f64
        .min((MATCH_MAX_PIXELS as f64 / (width as f64 * height as f64)).sqrt())
        .min(MAX_SIDE as f64 / width.max(height) as f64);
    loop {
        let fit = (
            (width as f64 * scale).round_ties_even().max(1.0) as u32,
            (height as f64 * scale).round_ties_even().max(1.0) as u32,
        );
        let canvas = (
            fit.0
                .div_ceil(DOWNSAMPLING_RATIO)
                .saturating_mul(DOWNSAMPLING_RATIO)
                .clamp(MIN_SIDE, MAX_SIDE),
            fit.1
                .div_ceil(DOWNSAMPLING_RATIO)
                .saturating_mul(DOWNSAMPLING_RATIO)
                .clamp(MIN_SIDE, MAX_SIDE),
        );
        if canvas.0 as u64 * canvas.1 as u64 <= MATCH_MAX_PIXELS {
            return Ok((fit, canvas));
        }
        scale *= 0.995;
    }
}

fn geometry(width: u32, height: u32, multi: bool) -> Result<(ReferenceGeometry, (u32, u32))> {
    if width == 0 || height == 0 {
        return Err(invalid("empty image dimensions"));
    }
    if multi {
        let fit = if width as u64 * height as u64 > MULTI_REFERENCE_MAX_PIXELS {
            let scale = (MULTI_REFERENCE_MAX_PIXELS as f64 / (width as f64 * height as f64)).sqrt();
            (
                (width as f64 * scale) as u32,
                (height as f64 * scale) as u32,
            )
        } else {
            (width, height)
        };
        let (w, h) = (fit.0 / 16 * 16, fit.1 / 16 * 16);
        if w == 0 || h == 0 {
            return Err(invalid(format!(
                "multi-reference {width}x{height} becomes empty after the upstream 16px crop; use a less extreme aspect ratio and sides >=16"
            )));
        }
        let (left, top) = ((fit.0 - w) / 2, (fit.1 - h) / 2);
        Ok((
            ReferenceGeometry {
                input_fit: None,
                source_size: (width, height),
                fitted_size: fit,
                source_region: [left, top, left + w, top + h],
                canvas_region: [0, 0, w, h],
            },
            (w, h),
        ))
    } else {
        let (fit, canvas) = reference_canvas(width, height)?;
        let (left, top) = ((canvas.0 - fit.0) / 2, (canvas.1 - fit.1) / 2);
        Ok((
            ReferenceGeometry {
                input_fit: None,
                source_size: (width, height),
                fitted_size: fit,
                source_region: [0, 0, fit.0, fit.1],
                canvas_region: [left, top, left + fit.0, top + fit.1],
            },
            canvas,
        ))
    }
}

fn buffer_valid(image: &Image, index: usize) -> Result<()> {
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|n| n.checked_mul(3));
    if image.width == 0 || image.height == 0 || expected != Some(image.pixels.len()) {
        return Err(invalid(format!(
            "reference {} has invalid RGB dimensions/buffer ({}x{}, {} bytes)",
            index + 1,
            image.width,
            image.height,
            image.pixels.len()
        )));
    }
    Ok(())
}

/// Source-derived canvas and reference-context cost. Dimensions are EXIF-oriented, before resize.
pub fn plan(dimensions: &[(u32, u32)], size: ReferenceOutputSize) -> Result<ReferencePlan> {
    if !(1..=MAX_REFERENCES).contains(&dimensions.len()) {
        return Err(invalid(format!(
            "expected 1–{MAX_REFERENCES} ordered references, got {}",
            dimensions.len()
        )));
    }
    let multi = dimensions.len() > 1;
    let plans = dimensions
        .iter()
        .map(|&(w, h)| geometry(w, h, multi))
        .collect::<Result<Vec<_>>>()?;
    let first = plans[0].1;
    let canvas = (
        size.width.unwrap_or(first.0),
        size.height.unwrap_or(first.1),
    );
    // Frozen generate.py requires positive 16px-grid output sides. MIN_SIDE applies only to
    // prepare_reference's padded SINGLE image, not a multi-reference crop or output canvas.
    // Retain this provider's existing advertised MAX_SIDE envelope (model::MAX_SIZE), rather
    // than silently expanding its allocation contract; UPSTREAM.md records that upper deviation.
    if canvas.0 < DOWNSAMPLING_RATIO
        || canvas.1 < DOWNSAMPLING_RATIO
        || canvas.0 > MAX_SIDE
        || canvas.1 > MAX_SIDE
        || !canvas.0.is_multiple_of(DOWNSAMPLING_RATIO)
        || !canvas.1.is_multiple_of(DOWNSAMPLING_RATIO)
    {
        return Err(invalid(format!(
            "output canvas {}x{} must have positive 16px-grid sides within this provider's 4096px side limit",
            canvas.0, canvas.1
        )));
    }
    let crop = if !multi
        && size.width.is_none()
        && size.height.is_none()
        && plans[0].0.fitted_size != first
    {
        Some(plans[0].0.canvas_region)
    } else {
        None
    };
    let conditioning_tokens = plans
        .iter()
        .map(|(_, (w, h))| (*w as u64 / 16) * (*h as u64 / 16))
        .sum();
    let (geometry, canvases) = plans.into_iter().unzip();
    Ok(ReferencePlan {
        geometry,
        canvases,
        output: OutputGeometry { canvas, crop },
        conditioning_tokens,
    })
}

/// Apply caller framing without changing source identity, authored output axes, or admission.
pub fn plan_with_fit(
    dimensions: &[(u32, u32)],
    size: ReferenceOutputSize,
    mode: Option<gen_core::imageops::fit::FitMode>,
) -> Result<ReferencePlan> {
    let original = plan(dimensions, size)?;
    let Some(mode) = mode else {
        return Ok(original);
    };
    let target = original
        .output
        .crop
        .map(|r| (r[2] - r[0], r[3] - r[1]))
        .unwrap_or(original.output.canvas);
    let fits = dimensions
        .iter()
        .map(|&source| gen_core::imageops::fit::FitGeometry::new(source, target, mode))
        .collect::<Result<Vec<_>>>()?;
    let mut fitted = plan(&vec![target; dimensions.len()], size)?;
    fitted.output = original.output;
    for (geometry, fit) in fitted.geometry.iter_mut().zip(fits) {
        geometry.source_size = fit.source_size;
        geometry.input_fit = Some(fit);
    }
    Ok(fitted)
}

/// Validate the entire set before allocating/resampling conditioning images. The caller resolves
/// owned assets and EXIF orientation before supplying RGB. PUP intentionally sees the originals.
pub fn prepare(images: &[Image], size: ReferenceOutputSize) -> Result<PreparedReferences> {
    prepare_borrowed(&images.iter().collect::<Vec<_>>(), size)
}

/// Borrowed counterpart avoids cloning all original images when preparing a public request.
pub fn prepare_borrowed(
    images: &[&Image],
    size: ReferenceOutputSize,
) -> Result<PreparedReferences> {
    prepare_borrowed_with_fit(images, size, None)
}

fn prepare_borrowed_with_fit(
    images: &[&Image],
    size: ReferenceOutputSize,
    mode: Option<gen_core::imageops::fit::FitMode>,
) -> Result<PreparedReferences> {
    // Count first, then every buffer and geometry, before performing any resize.
    if !(1..=MAX_REFERENCES).contains(&images.len()) {
        return Err(invalid("expected 1–10 ordered references"));
    }
    for (index, image) in images.iter().enumerate() {
        buffer_valid(image, index)?;
    }
    let plan = plan_with_fit(
        &images
            .iter()
            .map(|i| (i.width, i.height))
            .collect::<Vec<_>>(),
        size,
        mode,
    )?;
    let multi = images.len() > 1;
    let mut prepared = Vec::with_capacity(images.len());
    let mut geometries = Vec::with_capacity(images.len());
    for (image, (g, (w, h))) in images
        .iter()
        .zip(plan.geometry.into_iter().zip(plan.canvases))
    {
        let image = match g.input_fit {
            Some(fit) => std::borrow::Cow::Owned(Image {
                width: fit.canvas.0,
                height: fit.canvas.1,
                pixels: fit.apply(&image.pixels, 3)?,
            }),
            None => std::borrow::Cow::Borrowed(*image),
        };
        let fit = g.fitted_size;
        let resized = if fit == (image.width, image.height) {
            image.pixels.clone()
        } else {
            gen_core::imageops::resize_lanczos_u8(
                &image.pixels,
                image.height as usize,
                image.width as usize,
                fit.1 as usize,
                fit.0 as usize,
            )?
            .into_iter()
            .map(|v| v.clamp(0.0, 255.0) as u8)
            .collect()
        };
        let mut pixels = Vec::with_capacity(w as usize * h as usize * 3);
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = if multi {
                    (x + g.source_region[0], y + g.source_region[1])
                } else {
                    let symmetric = fit.0.min(fit.1) <= 16;
                    (
                        pad_index(x as i64 - g.canvas_region[0] as i64, fit.0, symmetric),
                        pad_index(y as i64 - g.canvas_region[1] as i64, fit.1, symmetric),
                    )
                };
                let offset = (sy as usize * fit.0 as usize + sx as usize) * 3;
                pixels.extend_from_slice(&resized[offset..offset + 3]);
            }
        }
        prepared.push(Image {
            width: w,
            height: h,
            pixels,
        });
        geometries.push(g);
    }
    Ok(PreparedReferences {
        images: prepared,
        geometry: geometries,
        output: plan.output,
    })
}

/// Decode a caller-resolved OWNED asset file, applying EXIF once before the AE/PUP fork.
/// This is not an API path carrier: SceneWorks must resolve/authorize asset IDs in its store;
/// never expose this path argument as an untrusted generation-request field.
/// Preserve alpha/hidden RGB until request_images (AE) or upsampler_input (PUP) chooses its policy.
pub fn decode_reference_file(path: &std::path::Path) -> Result<gen_core::Conditioning> {
    use super::image_input::{decode_reference_file as decode_input, DecodedReference};
    Ok(match decode_input(path)? {
        DecodedReference::Rgb(image) => gen_core::Conditioning::Reference {
            image,
            strength: None,
        },
        DecodedReference::Rgba(image) => gen_core::Conditioning::ReferenceRgba {
            image,
            strength: None,
        },
    })
}

enum Input<'a> {
    Rgb(&'a Image),
    Rgba(&'a gen_core::RgbaImage),
}

impl Input<'_> {
    fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Rgb(i) => (i.width, i.height),
            Self::Rgba(i) => (i.width, i.height),
        }
    }
}

// Preserve original RGBA until the AE/PUP fork. Validation/planning do not allocate image copies.
fn ordered_inputs(req: &gen_core::GenerationRequest) -> Result<Vec<Input<'_>>> {
    use gen_core::Conditioning;
    if req.strength.is_some() {
        return Err(invalid(
            "img2img strength is unsupported; remove strength to use reference conditioning",
        ));
    }
    let count: usize = req
        .conditioning
        .iter()
        .map(|c| match c {
            Conditioning::MultiReference { images } => images.len(),
            _ => 1,
        })
        .sum();
    if count > MAX_REFERENCES {
        return Err(invalid(format!(
            "at most {MAX_REFERENCES} ordered references, got {count}"
        )));
    }
    let mut inputs = Vec::with_capacity(count);
    for item in &req.conditioning {
        match item {
            Conditioning::Reference {
                image,
                strength: None,
            } => {
                buffer_valid(image, inputs.len())?;
                inputs.push(Input::Rgb(image));
            }
            Conditioning::ReferenceRgba {
                image,
                strength: None,
            } => {
                let expected = (image.width as usize)
                    .checked_mul(image.height as usize)
                    .and_then(|n| n.checked_mul(4));
                if image.width == 0 || image.height == 0 || expected != Some(image.pixels.len()) {
                    return Err(invalid(format!(
                        "reference {} has invalid RGBA dimensions/buffer ({}x{}, {} bytes)",
                        inputs.len() + 1,
                        image.width,
                        image.height,
                        image.pixels.len()
                    )));
                }
                inputs.push(Input::Rgba(image));
            }
            Conditioning::MultiReference { images } if !images.is_empty() => {
                for image in images {
                    buffer_valid(image, inputs.len())?;
                    inputs.push(Input::Rgb(image));
                }
            }
            Conditioning::Reference {
                strength: Some(_), ..
            }
            | Conditioning::ReferenceRgba {
                strength: Some(_), ..
            } => {
                return Err(invalid(
                    "per-reference strength is unsupported; remove it to use reference conditioning",
                ));
            }
            _ => {
                return Err(invalid(
                    "only ordered Reference/ReferenceRgba/MultiReference conditioning is supported; remove unsupported conditioning",
                ));
            }
        }
    }
    if inputs.is_empty()
        && req
            .extensions
            .flux3
            .as_ref()
            .is_some_and(|f| f.reference_output.is_some() || f.reference_fit.is_some())
    {
        return Err(invalid(
            "reference-output/fit intent requires 1–10 references",
        ));
    }
    Ok(inputs)
}

/// Ordered AE RGB inputs: Pillow `convert("RGB")` drops alpha and preserves hidden RGB, it does
/// NOT premultiply or composite white. RGB buffers stay borrowed; RGBA converts only at this fork.
pub fn request_images(
    req: &gen_core::GenerationRequest,
) -> Result<Vec<std::borrow::Cow<'_, Image>>> {
    use std::borrow::Cow;
    Ok(ordered_inputs(req)?
        .into_iter()
        .map(|input| match input {
            Input::Rgb(image) => Cow::Borrowed(image),
            Input::Rgba(image) => Cow::Owned(Image {
                width: image.width,
                height: image.height,
                pixels: image
                    .pixels
                    .chunks_exact(4)
                    .flat_map(|p| p[..3].iter().copied())
                    .collect(),
            }),
        })
        .collect())
}

/// Prepare the same fitted frames and native canvases that request_plan priced.
pub fn prepare_request(req: &gen_core::GenerationRequest) -> Result<Option<PreparedReferences>> {
    let images = request_images(req)?;
    if images.is_empty() {
        return Ok(None);
    }
    prepare_borrowed_with_fit(
        &images.iter().map(|i| i.as_ref()).collect::<Vec<_>>(),
        request_output(req),
        req.extensions.flux3.as_ref().and_then(|f| f.reference_fit),
    )
    .map(Some)
}

/// Validate original RGB/RGBA buffers and derive context cost without converting pixels/GPU work.
/// The consumer must use this before admission, not after accepting a default-size estimate.
pub fn request_plan(req: &gen_core::GenerationRequest) -> Result<Option<ReferencePlan>> {
    super::layouts::compile_request(req)?;
    image_request_plan(req)
}

pub(super) fn image_request_plan(
    req: &gen_core::GenerationRequest,
) -> Result<Option<ReferencePlan>> {
    let inputs = ordered_inputs(req)?;
    if inputs.is_empty() {
        return Ok(None);
    }
    plan_with_fit(
        &inputs.iter().map(Input::dimensions).collect::<Vec<_>>(),
        request_output(req),
        req.extensions.flux3.as_ref().and_then(|f| f.reference_fit),
    )
    .map(Some)
}

/// Validate the shared control surface against resolved reference geometry. The descriptor's
/// historical minimum is the T2I default envelope, not a kernel floor for reference-derived
/// canvases: frozen multi-reference crops may be 16/32/48 pixels on one side. `request_plan`
/// enforces their positive grid and the existing provider maximum before skipping raw/default sizes.
pub fn validate_request_with_resolved_output(
    caps: &gen_core::Capabilities,
    model_id: &str,
    req: &gen_core::GenerationRequest,
) -> Result<()> {
    super::layouts::compile_request(req)?;
    if request_plan(req)?.is_some() {
        caps.validate_request_skip_size(model_id, req)
    } else {
        caps.validate_request(model_id, req)
    }
}

/// PUP consumes ordered RGB/RGBA with optional caller framing, never AE-converted/native canvases.
/// Its alpha-over-white/JPEG policy stays separate. With no framing, originals are unchanged.
pub fn upsampler_input(req: &gen_core::GenerationRequest) -> Result<super::pup::UpsamplerInput> {
    use super::pup::{ReferenceImage, UpsampleMode, UpsamplerInput};
    let inputs = ordered_inputs(req)?;
    let layout = super::layouts::compile_request(req)?;
    let plan = image_request_plan(req)?;
    let mode = UpsampleMode::infer(
        inputs.len(),
        layout.as_ref().is_some_and(|l| !l.boxes.is_empty())
            || super::pup::detect(&req.prompt).is_some(),
    );
    Ok(UpsamplerInput {
        prompt: req.prompt.clone(),
        references: inputs
            .into_iter()
            .enumerate()
            .map(|(index, input)| {
                let fit = plan.as_ref().and_then(|p| p.geometry[index].input_fit);
                Ok(match input {
                    Input::Rgb(image) => ReferenceImage::Rgb8 {
                        width: fit.map(|f| f.canvas.0).unwrap_or(image.width),
                        height: fit.map(|f| f.canvas.1).unwrap_or(image.height),
                        pixels: match fit {
                            Some(f) => f.apply(&image.pixels, 3)?,
                            None => image.pixels.clone(),
                        },
                    },
                    Input::Rgba(image) => ReferenceImage::Rgba8 {
                        width: fit.map(|f| f.canvas.0).unwrap_or(image.width),
                        height: fit.map(|f| f.canvas.1).unwrap_or(image.height),
                        pixels: match fit {
                            Some(f) => f.apply(&image.pixels, 4)?,
                            None => image.pixels.clone(),
                        },
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?,
        boxes: layout.map(|l| l.boxes),
        mode,
        bypass: !req.enhance_prompt,
    })
}

/// Resolve the request's optional intent. Legacy callers with no hint keep explicit dimensions.
pub fn request_output(req: &gen_core::GenerationRequest) -> ReferenceOutputSize {
    req.extensions
        .flux3
        .as_ref()
        .and_then(|f| f.reference_output)
        .unwrap_or(ReferenceOutputSize {
            width: Some(req.width),
            height: Some(req.height),
        })
}

/// Consistent weights-free memory-route guard; edit/image-to-image names both denote immutable
/// reference conditioning, never denoise-strength initialization. Context demand is caller-priced.
pub fn validate_memory_route(mode: &gen_core::MemoryMode, count: u32) -> Result<()> {
    match mode {
        gen_core::MemoryMode::TextToImage if count == 0 => Ok(()),
        gen_core::MemoryMode::ImageToImage | gen_core::MemoryMode::Edit
            if (1..=MAX_REFERENCES as u32).contains(&count) =>
        {
            Ok(())
        }
        _ => Err(invalid(format!(
            "mode {} requires zero references for text_to_image or 1–10 for image_to_image/edit; got {count}",
            mode.as_key()
        ))),
    }
}

/// Frozen `encode_references`: spatial axes scale by 0.5, ordered references occupy negative l.
pub fn conditioning_ids(h: usize, w: usize, index: usize) -> Result<Vec<[f32; 4]>> {
    if index >= MAX_REFERENCES || h == 0 || w == 0 {
        return Err(invalid("invalid reference token grid or ordinal"));
    }
    let mut ids = super::scaled_image_ids(&super::latent_ids(h, w), super::IMAGE_ROPE_SCALE);
    for id in &mut ids {
        id[3] = -((index + 1) as f32);
    }
    Ok(ids)
}

/// Normalize only resolved canvas dimensions, preserving the original typed intent for crop and
/// provenance. GenerationParams::resolve uses the same request_plan, so raw defaults cannot win.
pub fn normalize_request(req: &mut gen_core::GenerationRequest) -> Result<Option<ReferencePlan>> {
    let plan = request_plan(req)?;
    if let Some(plan) = &plan {
        (req.width, req.height) = plan.output.canvas;
    }
    Ok(plan)
}

fn check_reference_plan_against_admission(
    admitted: gen_core::MemoryGeometry,
    resources: Option<&gen_core::MemoryReferenceResourceFacts>,
    require_resources: bool,
    req: &gen_core::GenerationRequest,
) -> Result<Option<ReferencePlan>> {
    let plan = request_plan(req)?;
    let actual_count = plan.as_ref().map_or(0, |plan| plan.geometry.len());
    let canvas = plan
        .as_ref()
        .map_or((req.width, req.height), |plan| plan.output.canvas);
    if actual_count != admitted.reference_count as usize
        || (plan.is_some() && canvas != (admitted.width, admitted.height))
    {
        return Err(invalid(format!(
            "resolved reference canvas {}x{} and {} references do not match admitted {}x{} and {}; resolve owned references before memory admission",
            canvas.0,
            canvas.1,
            actual_count,
            admitted.width,
            admitted.height,
            admitted.reference_count
        )));
    }
    if require_resources {
        let actual = plan
            .as_ref()
            .map(ReferencePlan::memory_resources)
            .transpose()?;
        if actual.as_ref() != resources || (admitted.reference_count > 0 && actual.is_none()) {
            return Err(invalid(
                "actual ordered reference canvases/tokens do not match admitted resource facts; resolve owned references before admission and cache sizing",
            ));
        }
    }
    Ok(plan)
}

fn validate_and_normalize_reference_request(
    admitted: gen_core::MemoryGeometry,
    resources: Option<&gen_core::MemoryReferenceResourceFacts>,
    require_resources: bool,
    req: &mut gen_core::GenerationRequest,
) -> Result<Option<ReferencePlan>> {
    let plan = check_reference_plan_against_admission(admitted, resources, require_resources, req)?;
    if let Some(ref resolved) = plan {
        (req.width, req.height) = resolved.output.canvas;
    }
    Ok(plan)
}

/// Pure FLUX.3 reference admission validator & normalizer (`SW-7014`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReferenceExecutionPlan {
    pub admitted: gen_core::MemoryGeometry,
    pub resources: Option<gen_core::MemoryReferenceResourceFacts>,
    pub require_resources: bool,
}

impl ReferenceExecutionPlan {
    pub const fn new(admitted: gen_core::MemoryGeometry) -> Self {
        Self {
            admitted,
            resources: None,
            require_resources: false,
        }
    }

    pub fn with_resources(
        admitted: gen_core::MemoryGeometry,
        resources: Option<gen_core::MemoryReferenceResourceFacts>,
    ) -> Self {
        Self {
            admitted,
            resources,
            require_resources: true,
        }
    }

    /// Validate `req` against the admitted reference geometry/resources and normalize
    /// `(req.width, req.height)` when references are present.
    pub fn validate_request_and_normalize(
        &self,
        req: &mut gen_core::GenerationRequest,
    ) -> Result<Option<ReferencePlan>> {
        validate_and_normalize_reference_request(
            self.admitted,
            self.resources.as_ref(),
            self.require_resources,
            req,
        )
    }

    /// Validate an already-configured immutable request against the admitted reference
    /// geometry/resources.
    pub fn validate_admitted_request(
        &self,
        req: &gen_core::GenerationRequest,
    ) -> Result<Option<ReferencePlan>> {
        check_reference_plan_against_admission(
            self.admitted,
            self.resources.as_ref(),
            self.require_resources,
            req,
        )
    }
}

/// Validate and normalize a FLUX.3 reference request against `admitted` geometry and resource facts
/// (`SW-7014`).
pub fn validate_reference_execution(
    admitted: gen_core::MemoryGeometry,
    resources: Option<&gen_core::MemoryReferenceResourceFacts>,
    req: &mut gen_core::GenerationRequest,
) -> Result<Option<ReferencePlan>> {
    validate_and_normalize_reference_request(admitted, resources, true, req)
}

// numpy.pad's repeated reflect/symmetric folding, including pads larger than a tiny input.
fn pad_index(index: i64, length: u32, symmetric: bool) -> u32 {
    if length == 1 {
        return 0;
    }
    let n = length as i64;
    let period = if symmetric { 2 * n } else { 2 * (n - 1) };
    let v = index.rem_euclid(period);
    if v < n {
        v as u32
    } else if symmetric {
        (2 * n - 1 - v) as u32
    } else {
        (2 * n - 2 - v) as u32
    }
}

/// Crop the decoded canvas only after the native renderer has finished, preserving RGB order.
pub fn crop_output(image: Image, geometry: &OutputGeometry) -> Result<Image> {
    buffer_valid(&image, 0)?;
    if (image.width, image.height) != geometry.canvas {
        return Err(invalid(
            "decoded canvas disagrees with planned output geometry",
        ));
    }
    let Some([left, top, right, bottom]) = geometry.crop else {
        return Ok(image);
    };
    if left >= right || top >= bottom || right > image.width || bottom > image.height {
        return Err(invalid("invalid output crop"));
    }
    let mut pixels = Vec::with_capacity((right - left) as usize * (bottom - top) as usize * 3);
    for y in top..bottom {
        let start = (y as usize * image.width as usize + left as usize) * 3;
        pixels.extend_from_slice(&image.pixels[start..start + (right - left) as usize * 3]);
    }
    Ok(Image {
        width: right - left,
        height: bottom - top,
        pixels,
    })
}

#[cfg(test)]
mod sw_7014_tests {
    use super::*;
    use gen_core::{Conditioning, Flux3Extension, GenerationRequest, MemoryGeometry};

    fn sample_ref_request() -> GenerationRequest {
        GenerationRequest {
            width: 0,
            height: 0,
            conditioning: vec![
                Conditioning::Reference {
                    image: Image {
                        width: 128,
                        height: 64,
                        pixels: vec![1; 128 * 64 * 3],
                    },
                    strength: None,
                },
                Conditioning::Reference {
                    image: Image {
                        width: 64,
                        height: 128,
                        pixels: vec![2; 64 * 128 * 3],
                    },
                    strength: None,
                },
            ],
            extensions: gen_core::FamilyExtensions {
                flux3: Some(Flux3Extension {
                    reference_output: Some(ReferenceOutputSize {
                        width: Some(128),
                        height: Some(128),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn reference_execution_plan_validates_normalizes_and_rejects_mismatches() {
        let mut req = sample_ref_request();
        let plan = request_plan(&req).unwrap().unwrap();
        let facts = plan.memory_resources().unwrap();
        let admitted = MemoryGeometry {
            width: 128,
            height: 128,
            batch: 1,
            frames: 1,
            reference_count: 2,
        };
        let exec_plan = ReferenceExecutionPlan::with_resources(admitted, Some(facts.clone()));
        assert!(exec_plan.validate_admitted_request(&req).is_ok());

        let normalized_plan = validate_reference_execution(admitted, Some(&facts), &mut req)
            .unwrap()
            .expect("references present");
        assert_eq!(normalized_plan.output.canvas, (128, 128));
        assert_eq!((req.width, req.height), (128, 128));

        let mut bad_tokens = facts;
        bad_tokens.conditioning_tokens += 1;
        assert!(validate_reference_execution(admitted, Some(&bad_tokens), &mut req).is_err());
        assert!(validate_reference_execution(admitted, None, &mut req).is_err());

        let mut t2i = GenerationRequest {
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        let t2i_geom = MemoryGeometry {
            width: 1024,
            height: 1024,
            batch: 1,
            frames: 1,
            reference_count: 0,
        };
        assert!(validate_reference_execution(t2i_geom, None, &mut t2i)
            .unwrap()
            .is_none());
    }
}
