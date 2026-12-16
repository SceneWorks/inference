//! Request, rotary geometry, and pixel policy shared by the two native Ideogram 4.6 providers.
//! Pinned upstream: ideogram-oss/ideogram4.6 @ 8d4685de27e2ba222dee8c757842c923f4cbb67d.

use std::borrow::Cow;

use gen_core::{
    nag_request_workspace_bytes, Capabilities, Conditioning, Error, GenerationRequest, Image,
    MemoryReferenceResourceFacts, NagRequestShape, Result,
};

use crate::ideogram_scheduler::LogitNormalSchedule;

pub mod adapters;
pub mod artifacts;
pub mod caption;
mod latent_norm;
pub mod magic_prompt;
mod snapback;

pub use latent_norm::{reference_latent_norm, LATENT_SCALE, LATENT_SHIFT};

pub const PROVIDER_ID: &str = "ideogram_4_6_dev";
pub use PROVIDER_ID as MODEL_ID;
pub const DEFAULT_STEPS: u32 = 12;
pub const MAX_TEXT_TOKENS: usize = 2048;
pub const MAX_REFERENCE_TOKENS: usize = 20_480;
pub const MIN_IMAGE_SIDE: u32 = 256;
pub const MAX_IMAGE_SIDE: u32 = 8192;
pub const MAX_IMAGE_PIXELS: u64 = 4096 * 4096;
pub const OUTPUT_GRID: u32 = 16;
pub const REFERENCE_GRID: u32 = 32;
pub const REFERENCE_PATCH_SIZE: usize = 4;
pub const IMAGE_POSITION_OFFSET: i32 = 65_536;
pub const QWEN3_VL_ACTIVATION_LAYERS: [usize; 13] =
    [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35];
const MAX_ASPECT_RATIO: u32 = 6;

/// Official 4.6 evaluates a positive power in F32 before taking its reciprocal.
pub fn rope_inverse_frequency(theta: f32, exponent: f32) -> f32 {
    theta.powf(exponent).recip()
}

type Size = (u32, u32);

/// The original RGB input together with the snapped size used by the reference VAE (width, height).
#[derive(Debug)]
pub struct Reference<'a> {
    pub image: &'a Image,
    pub size: Size,
}

impl<'a> Reference<'a> {
    /// Validate and snap one image using its own geometry in both training and generation.
    pub fn from_image(image: &'a Image, ordinal: usize) -> Result<Self> {
        let label = format!("reference {} (before resize)", ordinal);
        validate_rgb(image, &label)?;
        let size = snap_reference_size(image.width, image.height);
        check_image_size(
            size,
            &format!(
                "reference {} ({}×{} before resize)",
                ordinal, image.width, image.height
            ),
        )?;
        Ok(Self { image, size })
    }

    /// Exact Pillow bicubic resize when needed. The original remains available for output Snapback.
    pub fn prepare(&self) -> Result<Cow<'_, Image>> {
        if self.size == (self.image.width, self.image.height) {
            return Ok(Cow::Borrowed(self.image));
        }
        Ok(Cow::Owned(resize(self.image, self.size)?))
    }
}

/// Geometry and ordered inputs for one provider request, before any model buffers are built.
#[derive(Debug)]
pub struct Plan<'a> {
    /// Internal output VAE canvas (width, height).
    pub generation_size: Size,
    /// Delivered image size (width, height).
    pub output_size: Size,
    pub references: Vec<Reference<'a>>,
    pub snapback: bool,
    schedule: LogitNormalSchedule,
    reference_tokens: usize,
}

/// Dimensions used to admit an ordered-reference request before decoding the source images.
#[derive(Debug, PartialEq, Eq)]
pub struct GeometryPlan {
    /// Internal canvas, in pixels.
    pub generation_size: Size,
    /// Dimensions delivered to the caller, in pixels.
    pub output_size: Size,
    /// Snapped dimensions of each reference in input order.
    pub references: Vec<Size>,
    pub reference_tokens: usize,
}

impl GeometryPlan {
    /// Build the same request facts used by the renderer, without decoding reference pixels.
    pub fn reference_resources(&self) -> Option<MemoryReferenceResourceFacts> {
        (!self.references.is_empty()).then(|| MemoryReferenceResourceFacts {
            conditioning_tokens: self.reference_tokens as u64,
            prepared_canvases: self.references.clone(),
        })
    }
}

impl Plan<'_> {
    /// Exact ordered canvases and packed tokens from the validated RGB inputs.
    pub fn reference_resources(&self) -> Option<MemoryReferenceResourceFacts> {
        (!self.references.is_empty()).then(|| MemoryReferenceResourceFacts {
            conditioning_tokens: self.reference_tokens as u64,
            prepared_canvases: self
                .references
                .iter()
                .map(|reference| reference.size)
                .collect(),
        })
    }

    pub fn schedule(&self) -> LogitNormalSchedule {
        self.schedule
    }

    /// Transformer time from high noise to low noise. Time increases as the image gets cleaner.
    pub fn sampling_times(&self, steps: usize) -> Vec<f32> {
        if steps == 0 {
            return vec![self.schedule.eval(0.0) as f32];
        }
        let spacing = 1.0f32 / steps as f32;
        (0..=steps)
            .rev()
            .map(|i| {
                // torch.linspace computes from the nearer endpoint, using its float32 spacing.
                let t = if i <= steps / 2 {
                    i as f32 * spacing
                } else {
                    (-((steps - i) as f32)).mul_add(spacing, 1.0)
                };
                self.schedule.eval(f64::from(t)) as f32
            })
            .collect()
    }

    /// Restore the omitted canvas to the first reference's exact dimensions, then apply
    /// Snapback only when enabled and the final output and first reference have the same size.
    pub fn finish(&self, mut image: Image) -> Result<Image> {
        validate_rgb(&image, "decoded output")?;
        if (image.width, image.height) != self.generation_size {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: decoded output is {}×{}, expected {}×{}",
                image.width, image.height, self.generation_size.0, self.generation_size.1
            )));
        }
        if self.output_size != self.generation_size {
            image = resize(&image, self.output_size)?;
        }
        if self.snapback {
            if let Some(first) = self.references.first() {
                if (first.image.width, first.image.height) == self.output_size {
                    snapback::restore(&mut image, first.image);
                }
            }
        }
        Ok(image)
    }
}

/// A 0×0 output requests the first reference's dimensions. Explicit dimensions always use the
/// output grid, and can differ from every reference. Each reference uses its own 32-pixel grid.
pub fn plan_request(req: &GenerationRequest) -> Result<Plan<'_>> {
    if let Some((field, _)) = req.first_nonfinite_float() {
        return Err(Error::Msg(format!("{MODEL_ID}: {field} must be finite")));
    }
    if req.prompt.trim().is_empty() {
        return Err(Error::Msg(format!("{MODEL_ID}: specify a prompt")));
    }
    if req.steps == Some(0) {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: use at least one sampling step"
        )));
    }
    if req.scheduler_shift.is_some() {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: use ideogram_4_6.mu, std and alpha instead of scheduler_shift"
        )));
    }
    if req.use_pid() {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: use its native VAE decoder"
        )));
    }
    if req.source_image.is_some() || req.strength.is_some_and(|strength| strength != 1.0) {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: use ordered image references without an img2img source or strength"
        )));
    }
    let images = request_reference_images(req)?;
    let original_sizes = reference_sizes(&images)?;
    let GeometryPlan {
        generation_size,
        output_size,
        references: snapped,
        reference_tokens,
    } = plan_geometry((req.width, req.height), &original_sizes)?;
    let references = images
        .into_iter()
        .zip(snapped)
        .map(|(image, size)| Reference { image, size })
        .collect();

    let options = req.extensions.ideogram_4_6.unwrap_or_default();
    let std = options.std.unwrap_or(2.25);
    if std <= 0.0 {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: ideogram_4_6.std must be positive"
        )));
    }
    Ok(Plan {
        generation_size,
        output_size,
        references,
        snapback: options.snapback.unwrap_or(true),
        reference_tokens,
        schedule: LogitNormalSchedule::with_resolution_shift(
            generation_size.1,
            generation_size.0,
            f64::from(options.mu.unwrap_or(1.25)),
            f64::from(std),
            f64::from(options.alpha.unwrap_or(0.25)),
        ),
    })
}

/// The ordered reference images the renderer packs: every `Reference` and each image of every
/// `MultiReference`, in request order. Anything else is refused.
fn request_reference_images(req: &GenerationRequest) -> Result<Vec<&Image>> {
    let mut images = Vec::new();
    for condition in &req.conditioning {
        match condition {
            Conditioning::Reference { image, strength } if strength.is_none_or(|v| v == 1.0) => {
                images.push(image);
            }
            Conditioning::MultiReference { images: ordered } if !ordered.is_empty() => {
                images.extend(ordered);
            }
            _ => {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: use ordered RGB image references with no per-reference strength"
                )))
            }
        }
    }
    Ok(images)
}

/// Original (width, height) of each validated RGB reference, in order.
fn reference_sizes(images: &[&Image]) -> Result<Vec<Size>> {
    images
        .iter()
        .enumerate()
        .map(|(index, image)| {
            validate_rgb(image, &format!("reference {} (before resize)", index + 1))?;
            Ok((image.width, image.height))
        })
        .collect()
}

/// Original sizes of the ordered references [`plan_request`] plans, without the rest of its
/// prompt and sampler validation.
fn request_reference_sizes(req: &GenerationRequest) -> Result<Vec<Size>> {
    reference_sizes(&request_reference_images(req)?)
}

/// Extra bytes an active NAG request adds, priced at the geometry the renderer runs (SW-7522).
///
/// A 0×0 request renders at its first reference's snapped canvas, and every reference packs its
/// own 32-pixel grid of rows independently of the canvas, so the request's raw dimensions and
/// reference count do not describe the guided forward. This resolves both through
/// [`plan_geometry`], the planner [`plan_request`] renders with. Inactive NAG returns `Ok(None)`
/// before any geometry is resolved.
pub fn ideogram_4_6_nag_workspace_bytes(
    capabilities: &Capabilities,
    req: &GenerationRequest,
) -> Result<Option<u64>> {
    if !capabilities
        .resolve_nag(req)?
        .is_some_and(|config| config.is_active())
    {
        return Ok(None);
    }
    let sizes = request_reference_sizes(req)?;
    let geometry = plan_geometry((req.width, req.height), &sizes)?;
    let (width, height) = geometry.generation_size;
    nag_request_workspace_bytes(
        capabilities,
        req,
        NagRequestShape::of(req)
            .with_canvas(width, height)
            .with_reference_tokens(geometry.reference_tokens as u64),
    )
}

/// Compile the same dimensions and reference token limits used by the native renderer.
pub fn plan_geometry(requested: Size, references: &[Size]) -> Result<GeometryPlan> {
    let mut snapped = Vec::new();
    let mut reference_tokens = 0;
    for (index, &(width, height)) in references.iter().enumerate() {
        let ordinal = index + 1;
        if width == 0 || height == 0 {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: reference {ordinal} must have nonzero width and height"
            )));
        }
        let size = snap_reference_size(width, height);
        check_image_size(
            size,
            &format!("reference {ordinal} ({width}×{height} before resize)"),
        )?;
        reference_tokens += (size.0 / REFERENCE_GRID * (size.1 / REFERENCE_GRID)) as usize;
        if reference_tokens > MAX_REFERENCE_TOKENS {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: adding reference {ordinal} requires {reference_tokens} reference tokens, exceeding the {MAX_REFERENCE_TOKENS} token limit"
            )));
        }
        snapped.push(size);
    }
    let (generation_size, output_size) = match requested {
        (0, 0) => {
            let first = references.first().ok_or_else(|| {
                Error::Msg(format!(
                    "{MODEL_ID}: specify width and height when there are no reference images"
                ))
            })?;
            (snapped[0], *first)
        }
        (0, _) | (_, 0) => {
            return Err(Error::Msg(format!(
                "{MODEL_ID}: specify both width and height or omit both"
            )));
        }
        size => {
            validate_output_size(size.0, size.1)?;
            (size, size)
        }
    };
    Ok(GeometryPlan {
        generation_size,
        output_size,
        references: snapped,
        reference_tokens,
    })
}

/// Derived workspace for already admitted reference canvases. The backend prices the encoder
/// and any native scratch outside the token-dependent terms here. This carries no measured peak.
pub fn reference_workspace_bytes(
    facts: &MemoryReferenceResourceFacts,
    mut additional_workspace: impl FnMut((u32, u32)) -> Result<u64>,
) -> Result<u64> {
    // Admission accepts prepared sizes only, using the renderer's same grid and token limit.
    let plan = plan_geometry((0, 0), &facts.prepared_canvases)?;
    if plan.references != facts.prepared_canvases
        || plan.reference_tokens as u64 != facts.conditioning_tokens
    {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: reference workspace needs exact prepared canvases and packed token count"
        )));
    }
    let mut encoder_peak = 0;
    for canvas in plan.references {
        // Encodes run serially. Round-off and tile boundaries can vary for equal pixel areas.
        encoder_peak = encoder_peak.max(additional_workspace(canvas)?);
    }
    // All packed reference rows survive into the denoiser. Joining views can retain both the
    // input chunks and the contiguous F32 result. REFERENCE_PATCH_SIZE² × 32 VAE channels = 512.
    const PACKED_LATENTS: u64 = REFERENCE_PATCH_SIZE as u64 * REFERENCE_PATCH_SIZE as u64 * 32;
    let retained_latents = facts.conditioning_tokens * PACKED_LATENTS * 4 * 2;
    // The pinned DiT uses BF16 compute for every storage tier. Price eight hidden-width
    // arrays (Q/K/V/output and conditioning) plus three SwiGLU intermediates per added row.
    // The optional guided path excludes references from its unconditional branch.
    let dit_rows = facts.conditioning_tokens * (8 * 4608 + 3 * 12288) * 2;
    encoder_peak
        .checked_add(retained_latents + dit_rows)
        .ok_or_else(|| Error::Msg(format!("{MODEL_ID}: reference workspace overflows bytes")))
}

fn validate_rgb(image: &Image, label: &str) -> Result<()> {
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|pixels| pixels.checked_mul(Image::CHANNELS));
    if image.width == 0 || image.height == 0 || expected != Some(image.pixels.len()) {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: {label} has invalid RGB pixels for {}×{} ({} bytes)",
            image.width,
            image.height,
            image.pixels.len()
        )));
    }
    Ok(())
}

/// Validate an explicit generation canvas without needing a prompt or decoding a reference.
pub fn validate_output_size(width: u32, height: u32) -> Result<()> {
    if !width.is_multiple_of(OUTPUT_GRID) || !height.is_multiple_of(OUTPUT_GRID) {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: output width and height must be multiples of {OUTPUT_GRID}, got {width}×{height}"
        )));
    }
    check_image_size((width, height), "output image")
}

fn check_image_size((width, height): Size, label: &str) -> Result<()> {
    let (short, long) = (width.min(height), width.max(height));
    if short < MIN_IMAGE_SIDE
        || long > MAX_IMAGE_SIDE
        || u64::from(width) * u64::from(height) > MAX_IMAGE_PIXELS
        || u64::from(long) > u64::from(short) * u64::from(MAX_ASPECT_RATIO)
    {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: {label} is {width}×{height}; each side must be {MIN_IMAGE_SIDE}–{MAX_IMAGE_SIDE} pixels, with at most {MAX_IMAGE_PIXELS} pixels and a {MAX_ASPECT_RATIO}:1 aspect ratio"
        )));
    }
    Ok(())
}

fn snap_reference_size(width: u32, height: u32) -> Size {
    let area = u64::from(width) * u64::from(height);
    let scale = (MAX_IMAGE_PIXELS as f64 / area as f64).sqrt().min(1.0);
    let snap = |side: u32| {
        let scaled = (f64::from(side) * scale) as u32;
        (scaled / REFERENCE_GRID).max(1) * REFERENCE_GRID
    };
    (snap(width), snap(height))
}

fn resize(image: &Image, (width, height): Size) -> Result<Image> {
    let pixels = gen_core::imageops::resize_bicubic_rgb8(
        &image.pixels,
        (image.width as usize, image.height as usize),
        (width as usize, height as usize),
    )?;
    Ok(Image {
        width,
        height,
        pixels,
    })
}

/// Qwen chat framing, with the assistant prefix for text-to-image only. Tokenize with
/// add_special_tokens=false and validate the full framed token count.
pub fn format_prompt(prompt: &str, has_references: bool) -> String {
    let mut formatted = format!("<|im_start|>user\n{prompt}<|im_end|>\n");
    if !has_references {
        formatted.push_str("<|im_start|>assistant\n");
    }
    formatted
}

pub fn validate_text_tokens(num_text: usize) -> Result<()> {
    if num_text > MAX_TEXT_TOKENS {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: framed prompt has {num_text} tokens, exceeding the {MAX_TEXT_TOKENS} text token limit"
        )));
    }
    Ok(())
}

/// Reference MRoPE positions in reference order and row-major token order. The first position
/// continues from text, and each following reference reserves one vision-start position.
pub fn reference_position_ids(references: &[Reference<'_>], num_text: usize) -> Vec<[i32; 3]> {
    reference_grid_position_ids(references.iter().map(|r| r.size), num_text)
}
/// Construct the same ordered MRoPE rows after the source images have been encoded and released.
pub fn reference_grid_position_ids(
    sizes: impl IntoIterator<Item = (u32, u32)>,
    num_text: usize,
) -> Vec<[i32; 3]> {
    let mut offset = num_text as i32;
    let mut positions = Vec::new();
    for (width, height) in sizes {
        let grid_h = (height / REFERENCE_GRID) as i32;
        let grid_w = (width / REFERENCE_GRID) as i32;
        for h in 0..grid_h {
            for w in 0..grid_w {
                positions.push([offset, offset + h, offset + w]);
            }
        }
        offset += grid_h.max(grid_w) + 1;
    }
    positions
}

#[cfg(test)]
mod tests {
    fn request() -> GenerationRequest {
        GenerationRequest {
            prompt: "A red ceramic vase.".into(),
            ..GenerationRequest::default()
        }
    }

    #[test]
    fn empty_prompts_and_wrong_scheduler_controls_are_refused() {
        let mut req = request();
        req.prompt = "  ".into();
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("specify a prompt"));

        let mut req = request();
        req.scheduler_shift = Some(1.0);
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("scheduler_shift"));

        let mut req = request();
        req.steps = Some(0);
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("sampling step"));
    }

    use super::*;
    use gen_core::{Capabilities, FamilyExtensionKind, Ideogram46Extension, SizeFloor};

    fn rgb(width: u32, height: u32, value: u8) -> Image {
        Image {
            width,
            height,
            pixels: vec![value; width as usize * height as usize * 3],
        }
    }

    fn reference(width: u32, height: u32, value: u8) -> Conditioning {
        Conditioning::Reference {
            image: rgb(width, height, value),
            strength: None,
        }
    }

    #[test]
    fn omitted_output_and_ordered_reference_grids_match_upstream() {
        let mut req = GenerationRequest {
            width: 0,
            height: 0,
            conditioning: vec![
                reference(1000, 750, 7),
                Conditioning::MultiReference {
                    images: vec![rgb(256, 320, 12), rgb(320, 256, 25)],
                },
            ],
            ..request()
        };
        let plan = plan_request(&req).unwrap();
        assert_eq!(plan.generation_size, (992, 736));
        assert_eq!(plan.output_size, (1000, 750));
        assert_eq!(
            plan.references.iter().map(|r| r.size).collect::<Vec<_>>(),
            [(992, 736), (256, 320), (320, 256)]
        );
        assert_eq!(
            plan.references
                .iter()
                .map(|r| r.image.pixels[0])
                .collect::<Vec<_>>(),
            [7, 12, 25]
        );
        assert_eq!(&*plan.references[0].prepare().unwrap(), &rgb(992, 736, 7));
        assert!(matches!(
            plan.references[1].prepare().unwrap(),
            Cow::Borrowed(_)
        ));

        let positions = reference_position_ids(&plan.references, 27);
        let first_grid = 31 * 23;
        let second_grid = 8 * 10;
        assert_eq!(positions.len(), first_grid + second_grid + 10 * 8);
        assert_eq!(positions[0], [27, 27, 27]);
        assert_eq!(positions[31], [27, 28, 27]);
        assert_eq!(positions[first_grid - 1], [27, 49, 57]);
        assert_eq!(positions[first_grid], [59, 59, 59]);
        assert_eq!(positions[first_grid + second_grid], [70, 70, 70]);
        assert_eq!(positions.last(), Some(&[70, 77, 79]));

        (req.width, req.height) = (1040, 752);
        let explicit = plan_request(&req).unwrap();
        assert_eq!(explicit.generation_size, (1040, 752));
        assert_eq!(explicit.output_size, explicit.generation_size);
        assert_eq!(snap_reference_size(10000, 10000), (4096, 4096));
        assert_eq!(snap_reference_size(6000, 4000), (4992, 3328));
    }

    #[test]
    fn dimension_only_plan_keeps_original_output_and_counts_duplicate_slots() {
        let sizes = [(300, 264), (320, 256), (300, 264)];
        let plan = plan_geometry((0, 0), &sizes).unwrap();
        assert_eq!(plan.generation_size, (288, 256));
        assert_eq!(plan.output_size, (300, 264));
        assert_eq!(plan.references, [(288, 256), (320, 256), (288, 256)]);
        assert_eq!(plan.reference_tokens, 224);
        let resources = plan.reference_resources().unwrap();
        assert_eq!(resources.conditioning_tokens, plan.reference_tokens as u64);
        assert_eq!(resources.prepared_canvases, plan.references);
        assert!(plan_geometry((256, 256), &[])
            .unwrap()
            .reference_resources()
            .is_none());
        assert!(plan_geometry((0, 256), &sizes).is_err());
        assert!(plan_geometry((256, 256), &[(0, 256)]).is_err());
        let error = plan_geometry((0, 0), &[(4096, 4096), (4096, 4096)]).unwrap_err();
        assert!(error
            .to_string()
            .contains("adding reference 2 requires 32768"));
    }

    /// The dev route's declared NAG law: 4608-wide DiT, 13 Qwen3-VL layers, 16-pixel rows.
    const NAG_WORKSPACE: gen_core::NagWorkspace = gen_core::NagWorkspace {
        hidden_size: 4608,
        intermediate_size: 12288,
        text_embedding_width: 13 * 4096,
        max_text_tokens: MAX_TEXT_TOKENS as u32,
        max_edit_text_tokens: MAX_TEXT_TOKENS as u32,
        activation_element_bytes: 4,
        image_patch_edge: 16,
    };

    fn nag_capabilities() -> Capabilities {
        Capabilities {
            nag: Some(gen_core::NagCapability::new(1.0, 1.0).with_workspace(NAG_WORKSPACE)),
            ..Capabilities::default()
        }
    }

    fn nag_request(width: u32, height: u32, conditioning: Vec<Conditioning>) -> GenerationRequest {
        let mut req = GenerationRequest {
            width,
            height,
            conditioning,
            ..request()
        };
        req.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        });
        req
    }

    /// The contract's price at an explicit canvas and reference row count.
    fn priced_at(req: &GenerationRequest, width: u32, height: u32, rows: u64) -> u64 {
        nag_request_workspace_bytes(
            &nag_capabilities(),
            req,
            NagRequestShape::of(req)
                .with_canvas(width, height)
                .with_reference_tokens(rows),
        )
        .unwrap()
        .expect("active NAG is priced")
    }

    fn nag_price(req: &GenerationRequest) -> Result<Option<u64>> {
        ideogram_4_6_nag_workspace_bytes(&nag_capabilities(), req)
    }

    fn default_nag_price(req: &GenerationRequest) -> u64 {
        nag_request_workspace_bytes(&nag_capabilities(), req, NagRequestShape::of(req))
            .unwrap()
            .expect("active NAG is priced")
    }

    #[test]
    fn nag_prices_an_omitted_canvas_at_the_first_reference_snap() {
        let auto = nag_request(0, 0, vec![reference(1000, 700, 3)]);
        let price = nag_price(&auto).unwrap().unwrap();
        // 1000×700 snaps to 992×672: 62×42 target rows and 31×21 reference rows.
        assert_eq!(price, priced_at(&auto, 992, 672, 31 * 21));
        let explicit = nag_request(992, 672, vec![reference(1000, 700, 3)]);
        assert_eq!(nag_price(&explicit).unwrap(), Some(price));
        // The raw 0×0 request prices one target row and one reference row.
        let old = default_nag_price(&auto);
        let missing_rows = (62 * 42 - 1) + (31 * 21 - 1);
        let packed_row_bytes = 6 * u64::from(NAG_WORKSPACE.hidden_size) * 4;
        assert!(price - old >= missing_rows * packed_row_bytes);
    }

    #[test]
    fn nag_prices_each_reference_at_its_own_grid_not_the_canvas() {
        let req = nag_request(1024, 1024, vec![reference(2048, 2048, 0)]);
        assert_eq!(
            nag_price(&req).unwrap(),
            Some(priced_at(&req, 1024, 1024, 64 * 64))
        );
        // A small canvas does not shrink the packed reference: 4096 rows, not the 16×16 the
        // canvas-sized bound assumes.
        let small = nag_request(256, 256, vec![reference(2048, 2048, 0)]);
        let price = nag_price(&small).unwrap().unwrap();
        assert_eq!(price, priced_at(&small, 256, 256, 4096));
        assert!(price > default_nag_price(&small));
    }

    #[test]
    fn nag_sums_every_ordered_reference() {
        let req = nag_request(
            1024,
            1024,
            vec![
                reference(1000, 700, 1),
                Conditioning::MultiReference {
                    images: vec![rgb(256, 320, 2), rgb(320, 256, 3)],
                },
            ],
        );
        let rows = 31 * 21 + 8 * 10 + 10 * 8;
        let geometry = plan_geometry((1024, 1024), &[(1000, 700), (256, 320), (320, 256)]).unwrap();
        assert_eq!(geometry.reference_tokens as u64, rows);
        assert_eq!(
            nag_price(&req).unwrap(),
            Some(priced_at(&req, 1024, 1024, rows))
        );
    }

    #[test]
    fn nag_returns_the_planner_errors_for_geometry_it_refuses() {
        for (width, height, conditioning, sizes) in [
            (0, 0, vec![], vec![]),
            (0, 256, vec![reference(256, 256, 0)], vec![(256, 256)]),
            (256, 0, vec![], vec![]),
        ] {
            let error = nag_price(&nag_request(width, height, conditioning)).unwrap_err();
            assert_eq!(
                error.to_string(),
                plan_geometry((width, height), &sizes)
                    .unwrap_err()
                    .to_string()
            );
        }
        let error = nag_price(&nag_request(1000, 704, vec![])).unwrap_err();
        assert_eq!(
            error.to_string(),
            validate_output_size(1000, 704).unwrap_err().to_string()
        );
    }

    #[test]
    fn inactive_nag_costs_nothing_before_any_geometry() {
        // Unplannable geometry proves the early return happens before the planner runs.
        let mut req = nag_request(0, 0, vec![]);
        req.features.nag = None;
        assert_eq!(nag_price(&req).unwrap(), None);
        req.features.nag = Some(gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.0,
            ..Default::default()
        });
        assert_eq!(nag_price(&req).unwrap(), None);
        // A route that declares no workspace adds nothing.
        let mut planned = nag_request(256, 256, vec![]);
        let undeclared = Capabilities {
            nag: Some(gen_core::NagCapability::new(1.0, 1.0)),
            ..Capabilities::default()
        };
        assert_eq!(
            ideogram_4_6_nag_workspace_bytes(&undeclared, &planned).unwrap(),
            None
        );
        // CFG on is refused by the route's NAG policy, as in the trait default.
        planned.guidance = Some(7.0);
        assert!(nag_price(&planned).is_err());
    }

    #[test]
    fn reference_workspace_prices_all_packed_rows_and_only_the_biggest_encode() {
        let one = plan_geometry((0, 0), &[(256, 256)])
            .unwrap()
            .reference_resources()
            .unwrap();
        let two = plan_geometry((0, 0), &[(256, 256), (256, 256)])
            .unwrap()
            .reference_resources()
            .unwrap();
        let encoder = |(width, height)| Ok(u64::from(width) * u64::from(height));
        let one_bytes = reference_workspace_bytes(&one, encoder).unwrap();
        assert_eq!(
            reference_workspace_bytes(&two, encoder).unwrap() - 256 * 256,
            2 * (one_bytes - 256 * 256),
        );

        let mut invalid = two;
        invalid.conditioning_tokens -= 1;
        assert!(reference_workspace_bytes(&invalid, encoder).is_err());
        invalid.conditioning_tokens += 1;
        invalid.prepared_canvases[0].0 += 1;
        assert!(reference_workspace_bytes(&invalid, encoder).is_err());
        invalid.prepared_canvases = vec![(4096, 4096), (4096, 4096)];
        invalid.conditioning_tokens = 2 * 128 * 128;
        assert!(reference_workspace_bytes(&invalid, encoder).is_err());
    }

    #[test]
    fn image_resize_matches_pillow_rgb8_bicubic() {
        let image = Image {
            width: 2,
            height: 2,
            pixels: vec![42, 73, 29, 143, 22, 221, 41, 198, 178, 77, 12, 166],
        };
        let want = [
            35, 64, 2, 96, 43, 121, 156, 21, 240, 36, 104, 50, 86, 60, 135, 135, 15, 220, 38, 182,
            145, 66, 93, 162, 94, 4, 179, 39, 222, 193, 56, 110, 176, 73, 0, 159,
        ];
        assert_eq!(resize(&image, (3, 4)).unwrap().pixels, want);
    }

    #[test]
    fn output_and_reference_validation_enforce_the_upstream_envelope() {
        let mut req = request();
        for (width, height, reason) in [
            (0, 0, "no reference images"),
            (0, 256, "specify both"),
            (255, 256, "multiples of 16"),
            (240, 256, "each side"),
            (1552, 256, "aspect ratio"),
            (4112, 4096, "16777216 pixels"),
            (8208, 1536, "8192 pixels"),
        ] {
            (req.width, req.height) = (width, height);
            assert!(plan_request(&req).unwrap_err().to_string().contains(reason));
        }
        for (width, height) in [(256, 1536), (4096, 4096), (8192, 2048)] {
            (req.width, req.height) = (width, height);
            assert!(plan_request(&req).is_ok());
        }
        req.conditioning = vec![reference(400, 255, 0)];
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("reference 1 (400×255 before resize) is 384×224"));
        req.conditioning = vec![Conditioning::Reference {
            image: Image {
                width: 256,
                height: 256,
                pixels: vec![5],
            },
            strength: None,
        }];
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("invalid RGB pixels"));
        req.conditioning = vec![Conditioning::MultiReference { images: vec![] }];
        assert!(plan_request(&req).is_err());

        // At the boundary: 16,384 + 4,096 reference tokens. Another 8×8 grid exceeds it.
        req.conditioning = vec![reference(4096, 4096, 0), reference(2048, 2048, 0)];
        assert!(plan_request(&req).is_ok());
        req.conditioning.push(reference(256, 256, 0));
        let error = plan_request(&req).unwrap_err().to_string();
        assert!(error.contains("adding reference 3 requires 20544 reference tokens"));
    }

    #[test]
    fn snapback_uses_first_reference_and_final_output_size() {
        let mut req = GenerationRequest {
            width: 0,
            height: 0,
            conditioning: vec![reference(275, 269, 100), reference(256, 256, 113)],
            ..request()
        };
        let raw = rgb(256, 256, 102);
        let plan = plan_request(&req).unwrap();
        assert_eq!(plan.finish(raw.clone()).unwrap(), rgb(275, 269, 100));

        req.extensions.ideogram_4_6_mut().snapback = Some(false);
        let plan = plan_request(&req).unwrap();
        assert_eq!(plan.finish(raw.clone()).unwrap(), rgb(275, 269, 102));

        req.extensions.ideogram_4_6_mut().snapback = Some(true);
        (req.width, req.height) = (256, 256);
        let plan = plan_request(&req).unwrap();
        assert_eq!(plan.finish(raw.clone()).unwrap(), raw);

        req.conditioning.clear();
        assert_eq!(
            plan_request(&req).unwrap().finish(raw.clone()).unwrap(),
            raw
        );
    }

    #[test]
    fn sampler_matches_the_pinned_4_6_resolution_shift_and_order() {
        let req = GenerationRequest {
            width: 1536,
            height: 1024,
            ..request()
        };
        let plan = plan_request(&req).unwrap();
        let want: [f64; 13] = [
            0.000_123_395,
            0.008_084_599,
            0.020_339_562,
            0.038_585_030,
            0.064_944_282,
            0.102_348_007,
            0.154_734_522,
            0.227_149_725,
            0.325_457_335,
            0.455_037_296,
            0.617_454_708,
            0.804_364_145,
            0.999_447_227,
        ];
        let times = plan.sampling_times(DEFAULT_STEPS as usize);
        assert_eq!(times.len(), want.len());
        assert!(times.windows(2).all(|w| w[0] < w[1]));
        for (actual, expected) in times.into_iter().zip(want) {
            assert!(
                (f64::from(actual) - expected).abs() <= 1.0e-7,
                "actual {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn prompt_limit_includes_qwen_chat_tokens() {
        assert_eq!(
            format_prompt("draw a hat", false),
            "<|im_start|>user\ndraw a hat<|im_end|>\n<|im_start|>assistant\n"
        );
        assert_eq!(
            format_prompt("make it blue", true),
            "<|im_start|>user\nmake it blue<|im_end|>\n"
        );
        assert!(validate_text_tokens(2048).is_ok());
        assert!(validate_text_tokens(2049)
            .unwrap_err()
            .to_string()
            .contains("2048 text token"));
    }

    #[test]
    fn reference_statistics_repeat_per_output_patch_slot() {
        let (shift, scale) = reference_latent_norm();
        for (dst, src) in [0, 32, 0, 32, 64, 96, 64, 96, 0, 32, 0, 32, 64, 96, 64, 96]
            .into_iter()
            .enumerate()
        {
            assert_eq!(&shift[dst * 32..][..32], &LATENT_SHIFT[src..][..32]);
            assert_eq!(&scale[dst * 32..][..32], &LATENT_SCALE[src..][..32]);
        }
    }

    #[test]
    fn typed_options_are_route_gated_and_reject_invalid_schedule_values() {
        let caps = Capabilities {
            size_floor: SizeFloor::ResolvedDownstreamExplicitGrid {
                multiple: OUTPUT_GRID,
            },
            min_size: MIN_IMAGE_SIDE,
            max_size: MAX_IMAGE_SIDE,
            max_count: 1,
            ..Capabilities::default()
        };
        assert_eq!(
            serde_json::to_value(FamilyExtensionKind::Ideogram46).unwrap(),
            "ideogram_4_6"
        );
        let patch: Ideogram46Extension =
            serde_json::from_str(r#"{"snapback":false,"mu":1.5}"#).unwrap();
        let mut req = GenerationRequest {
            width: 256,
            height: 256,
            ..request()
        };
        req.extensions.ideogram_4_6 = Some(patch);
        assert!(!plan_request(&req).unwrap().snapback);
        assert!(caps.validate_request("ideogram_4", &req).is_err());

        let supported = Capabilities {
            supported_family_extensions: vec![FamilyExtensionKind::Ideogram46],
            ..caps
        };
        assert!(supported.validate_request(MODEL_ID, &req).is_ok());
        req.extensions.ideogram_4_6_mut().std = Some(f32::NAN);
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("ideogram_4_6.std must be finite"));
        req.extensions.ideogram_4_6_mut().std = Some(0.0);
        assert!(plan_request(&req)
            .unwrap_err()
            .to_string()
            .contains("ideogram_4_6.std must be positive"));
    }
}
