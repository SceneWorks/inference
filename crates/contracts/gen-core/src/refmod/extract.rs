//! The `RefModExtractor` provider contract and the backend-neutral artifact assembly.
//!
//! An extractor is a **VAE-only** provider: it loads the H3 video VAE's encode half (no DiT, no
//! text encoder), encodes each prepared source image to its normalized latent and hands the
//! per-source latents to [`assemble_encode_artifact`], which stacks them, applies the token budget
//! and writes upstream's metadata. Both H3 engines share that assembly, so the two backends cannot
//! disagree about anything but the VAE arithmetic itself.
//!
//! SW-6056 scope is upstream's **`encode`** mode over ordered images. `training` (pooled / refined)
//! mode, video and GIF sources and masks are SW-6057; a request for them is refused as
//! [`crate::Error::Unsupported`] rather than approximated.

use super::artifact::{RefModArtifact, RefModKind, RefModMeta, CONCEPT_TYPES};
use super::math::{fit_token_budget_indices, token_count};
use super::{RefModError, RefModLatentTensor, RefModSourceDtype, REFMOD_MAX_TOKENS};
use crate::media::Image;
use crate::runtime::{CancelFlag, Progress};
use crate::Result;

/// The community identity preset's short edge (`cguide:15-23`).
pub const IDENTITY_PRESET_SHORT_EDGE: u32 = 1024;
/// The community identity preset's token budget (`cguide:98-105`; adele's 26 stills fit to 8 frames).
pub const IDENTITY_PRESET_MAX_TOKENS: u32 = 8192;
/// Port decision: the most source images one extraction accepts (upstream's folder loader tops out
/// at 256 items).
pub const REFMOD_MAX_SOURCES: usize = 256;
/// `nodes._ensure_min_size`'s floor: a source below it is upscaled so the VAE's tiled encode never
/// sees a sliver tile.
pub const REFMOD_MIN_SOURCE_EDGE: u32 = 320;
/// Upstream's `ref_resolution` widget range (`nodes:1153-1249`): 256..=2048 in steps of 64.
const SHORT_EDGE_RANGE: std::ops::RangeInclusive<u32> = 256..=2048;
const SHORT_EDGE_STEP: u32 = 64;

/// Extraction mode — upstream's `mode` (`full` / `pooled` are its legacy aliases).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RefModMode {
    /// Store the full-resolution normalized encode unchanged.
    Encode,
    /// Pool to a small grid and refine (SW-6057; not implemented by SW-6056 extractors).
    Training,
}

impl RefModMode {
    /// The metadata spelling.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Encode => "encode",
            Self::Training => "training",
        }
    }
}

impl std::str::FromStr for RefModMode {
    type Err = RefModError;
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s.trim() {
            "encode" | "full" => Ok(Self::Encode),
            "training" | "pooled" => Ok(Self::Training),
            other => Err(RefModError::Recipe(format!(
                "unknown mode {other:?}; expected \"encode\" or \"training\""
            ))),
        }
    }
}

/// How to build a RefMod. [`RefModRecipe::identity`] is the community identity preset.
#[derive(Clone, Debug, PartialEq)]
pub struct RefModRecipe {
    /// Extraction mode.
    pub mode: RefModMode,
    /// Target short edge in pixels — downscale only (256..=2048, multiple of 64).
    pub short_edge: u32,
    /// Token budget (`0` = upstream's "off", bounded here by [`REFMOD_MAX_TOKENS`]).
    pub max_tokens: u32,
    /// Mod name (sanitized as upstream does: trimmed, `/` and `\` → `_`, non-empty).
    pub name: String,
    /// Free-text description.
    pub description: String,
    /// One of [`CONCEPT_TYPES`].
    pub concept_type: String,
}

impl RefModRecipe {
    /// The identity preset: `encode`, short edge 1024, 8192 tokens, concept `identity`.
    pub fn identity(name: impl Into<String>) -> Self {
        Self {
            mode: RefModMode::Encode,
            short_edge: IDENTITY_PRESET_SHORT_EDGE,
            max_tokens: IDENTITY_PRESET_MAX_TOKENS,
            name: name.into(),
            description: String::new(),
            concept_type: "identity".to_string(),
        }
    }

    /// The token budget actually applied: `max_tokens`, or the artifact bound when it is `0`.
    pub fn token_budget(&self) -> usize {
        match self.max_tokens {
            0 => REFMOD_MAX_TOKENS,
            n => (n as usize).min(REFMOD_MAX_TOKENS),
        }
    }

    /// Upstream's `_sanitize_name`.
    pub fn sanitized_name(&self) -> std::result::Result<String, RefModError> {
        let name = self.name.trim().replace(['/', '\\'], "_");
        if name.is_empty() {
            return Err(RefModError::Recipe(
                "the RefMod name is empty; give it a name".into(),
            ));
        }
        Ok(name)
    }

    /// Validate every recipe field. `training` mode is refused as not yet implemented.
    pub fn validate(&self) -> std::result::Result<(), RefModError> {
        if self.mode != RefModMode::Encode {
            return Err(RefModError::Recipe(format!(
                "mode {:?} is not implemented yet — this engine extracts `encode` RefMods (the \
                 pooled/refined `training` mode is a separate capability); use mode \"encode\"",
                self.mode.as_str()
            )));
        }
        if !SHORT_EDGE_RANGE.contains(&self.short_edge)
            || !self.short_edge.is_multiple_of(SHORT_EDGE_STEP)
        {
            return Err(RefModError::Recipe(format!(
                "short edge {} must be within {}..={} and a multiple of {SHORT_EDGE_STEP}",
                self.short_edge,
                SHORT_EDGE_RANGE.start(),
                SHORT_EDGE_RANGE.end()
            )));
        }
        if self.max_tokens as usize > REFMOD_MAX_TOKENS {
            return Err(RefModError::Recipe(format!(
                "max tokens {} exceeds the {REFMOD_MAX_TOKENS}-token RefMod bound",
                self.max_tokens
            )));
        }
        if !CONCEPT_TYPES.contains(&self.concept_type.as_str()) {
            return Err(RefModError::Recipe(format!(
                "concept type {:?} is not one of {CONCEPT_TYPES:?}",
                self.concept_type
            )));
        }
        self.sanitized_name()?;
        Ok(())
    }
}

/// One extraction job: ordered source images plus the recipe.
#[derive(Clone, Debug)]
pub struct RefModExtractRequest {
    /// Source images, in the order their latent frames are stacked.
    pub images: Vec<Image>,
    /// How to build the RefMod.
    pub recipe: RefModRecipe,
    /// Cooperative cancellation, checked before the VAE loads and between sources.
    pub cancel: CancelFlag,
}

impl RefModExtractRequest {
    /// The checks every extractor runs before reading a weight.
    pub fn validate(&self) -> std::result::Result<(), RefModError> {
        self.recipe.validate()?;
        if self.images.is_empty() {
            return Err(RefModError::Recipe(
                "a RefMod needs at least one source image".into(),
            ));
        }
        if self.images.len() > REFMOD_MAX_SOURCES {
            return Err(RefModError::Recipe(format!(
                "{} source images exceeds the {REFMOD_MAX_SOURCES}-image bound",
                self.images.len()
            )));
        }
        for (i, img) in self.images.iter().enumerate() {
            let expected = img.width as usize * img.height as usize * 3;
            if img.width == 0 || img.height == 0 || img.pixels.len() != expected {
                return Err(RefModError::Recipe(format!(
                    "source image {i} is {}x{} with {} bytes; an RGB8 source needs a positive \
                     extent and {expected} bytes",
                    img.width,
                    img.height,
                    img.pixels.len()
                )));
            }
        }
        Ok(())
    }
}

/// A RefMod extractor's identity and advertised surface, constructible without loading weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RefModExtractorDescriptor {
    /// Stable id (e.g. `"minimax_h3_refmod"`).
    pub id: &'static str,
    /// Model family whose latents it produces (`"minimax_h3"`).
    pub family: &'static str,
    /// Tensor backend (`"mlx"` | `"candle"`).
    pub backend: &'static str,
    /// Extraction modes this build implements.
    pub modes: &'static [RefModMode],
    /// Latent channels produced.
    pub latent_channels: usize,
    /// Most source images per extraction.
    pub max_sources: usize,
    /// Whether this extractor only runs on macOS.
    pub mac_only: bool,
}

/// A VAE-only RefMod extraction provider.
///
/// No `Send`/`Sync` bound, matching [`crate::image_embed::ImageEmbedder`]: an MLX implementation
/// holds non-`Send` arrays.
pub trait RefModExtractor {
    /// Checkpoint execution and measured resident bytes for the primary source, when available.
    fn checkpoint_weight_facts(&self) -> Option<crate::CheckpointWeightFacts> {
        None
    }

    /// Measured checkpoints, including separately loaded components.
    fn checkpoint_weight_facts_by_source(&self) -> Vec<crate::CheckpointWeightFacts> {
        self.checkpoint_weight_facts().into_iter().collect()
    }

    /// Stable identity and advertised surface.
    fn descriptor(&self) -> &RefModExtractorDescriptor;

    /// Refuse a request this extractor cannot serve, before any encode.
    fn validate(&self, req: &RefModExtractRequest) -> Result<()> {
        req.validate().map_err(Into::into)
    }

    /// Encode `req.images` into a validated RefMod artifact. Emits `Progress::Loading(Renderer)`
    /// while the VAE loads, `Progress::Step { current, total }` per encoded source and
    /// `Progress::PostProcessing` while the token budget is applied; returns
    /// [`crate::Error::Canceled`] once `req.cancel` is set.
    fn extract(
        &self,
        req: &RefModExtractRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<RefModArtifact>;
}

/// One encoded source's pre-stack latent dims, for `source_shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RefModSourceShape {
    /// Latent frames.
    pub frames: usize,
    /// Latent height.
    pub height: usize,
    /// Latent width.
    pub width: usize,
}

/// Build an `encode`-mode artifact from per-source **normalized** latents, in source order — the
/// tail of upstream's extract node (`nodes:1441-1511`), shared by both engines:
///
/// 1. round each latent through F16 (upstream stores `z.to(float16)` before fitting);
/// 2. concatenate along `T` (sources share `H x W` by construction — the encode canvas);
/// 3. fit the token budget ([`fit_token_budget_indices`]);
/// 4. write upstream's metadata: `kind`, `source` (`image` / `stack`), `source_shape`, the
///    `full-res` pool note, `optimize_steps: 0`, the `"N img, 0 vid"` tag.
pub fn assemble_encode_artifact(
    recipe: &RefModRecipe,
    per_source: &[RefModLatentTensor],
    on_progress: &mut dyn FnMut(Progress),
) -> Result<RefModArtifact> {
    recipe.validate()?;
    if per_source.is_empty() {
        return Err(RefModError::Recipe("no encoded sources to assemble".into()).into());
    }
    on_progress(Progress::PostProcessing);
    let rounded = per_source
        .iter()
        .map(|l| l.rounded_to(RefModSourceDtype::F16))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let source_shape = rounded
        .iter()
        .map(|l| format!("{}x{}x{}", l.frames(), l.height(), l.width()))
        .collect::<Vec<_>>()
        .join(" +");
    // Stack WITHOUT the per-artifact token bound, fit the budget, then validate the fitted
    // latent: upstream stacks every source first, and a large stack only fits after the budget.
    let (stacked_shape, stacked) = super::stack_frames_raw(&rounded)?;
    drop(rounded);
    let budget = recipe.token_budget();
    let kept = fit_token_budget_indices(&stacked, stacked_shape, budget);
    let [c, t, h, w] = stacked_shape;
    let data = if kept.len() == t {
        stacked
    } else {
        super::select_frames_raw(&stacked, stacked_shape, &kept)?
    };
    let latent = RefModLatentTensor::new([c, kept.len(), h, w], data, RefModSourceDtype::F16)?;
    let (h, w) = (latent.height(), latent.width());
    let meta = RefModMeta {
        name: recipe.sanitized_name()?,
        kind: RefModKind::for_frames(latent.frames()),
        latent_h: h,
        latent_w: w,
        latent_t: latent.frames(),
        mode: recipe.mode.as_str().to_string(),
        source: if per_source.len() > 1 {
            "stack"
        } else {
            "image"
        }
        .to_string(),
        source_shape,
        pool: format!(
            "full-res {}x{}px (short-edge cap {}px)",
            w * super::REFMOD_PIXELS_PER_LATENT as usize,
            h * super::REFMOD_PIXELS_PER_LATENT as usize,
            recipe.short_edge
        ),
        optimize_steps: 0,
        tags: vec![format!("{} img, 0 vid", per_source.len())],
        description: recipe.description.trim().to_string(),
        concept_type: recipe.concept_type.clone(),
        format_version: Some(super::REFMOD_FORMAT_VERSION),
        provenance: None,
        extra: Default::default(),
    };
    debug_assert_eq!(meta.token_count(), token_count(latent.frames(), h, w));
    Ok(RefModArtifact::new(latent, meta)?)
}
