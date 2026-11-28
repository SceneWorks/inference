//! Gemma 4 unified's multimodal front-ends: the **encoder-free** vision embedder and the audio
//! projector (sc-18772).
//!
//! Unlike every other vision path in this crate there is no ViT here. Gemma 4 ships five vision
//! tensors and one audio tensor, and the decoder does the rest:
//!
//! ```text
//! image  -> 48x48x3 patches -> patch_ln1 -> patch_dense -> patch_ln2
//!                                        -> + pos_embedding[row] + pos_embedding[col]
//!                                        -> pos_norm -> embed_vision   -> [N, hidden]
//! audio  -> 640-sample frames                          -> embed_audio  -> [M, hidden]
//! ```
//!
//! Both results are spliced into the token embeddings at `image_token_id` / `audio_token_id` rows,
//! each span framed by the checkpoint's begin/end-of-image (`boi`/`eoi`) and begin/end-of-audio
//! (`boa`/`eoa`) tokens.
//!
//! **Two shipped weight layouts.** `google/gemma-4-12B-it` nests everything under `model.`
//! (`model.vision_embedder.*`, `model.embed_vision.*`, `model.embed_audio.*`), while the LTX-2.5
//! packed text encoder repacks the same tensors flat (`vision_model.*`,
//! `multi_modal_projector.*`, `audio_projector.*`) with an identical `gemma_config`. The config
//! cannot tell them apart — both declare `Gemma4UnifiedForConditionalGeneration` — so
//! [`Gemma4Layout`] discriminates on a signature *tensor key* and fails closed when neither is
//! present.

use mlx_rs::ops::{add, concatenate_axis};
use mlx_rs::{Array, Dtype};
use serde_json::Value;

use crate::error::{Error, Result};
use crate::primitives::nn::{layer_norm, linear};
use crate::primitives::Weights;

/// The dtype the decoder computes in; the multimodal front-ends match it so their output splices
/// into the token embeddings without a cast.
const COMPUTE_DTYPE: Dtype = Dtype::Bfloat16;

/// Which of the two shipped Gemma 4 tensor layouts a checkpoint uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gemma4Layout {
    /// `google/gemma-4-12B-it`: `model.vision_embedder.*`, `model.embed_vision.*`,
    /// `model.embed_audio.*`, decoder under `model.language_model.*`.
    HfUnified,
    /// The LTX-2.5 packed text encoder: `vision_model.*`, `multi_modal_projector.*`,
    /// `audio_projector.*`, decoder flat under `model.*`.
    LtxPacked,
}

impl Gemma4Layout {
    /// Discriminate on a signature tensor key rather than the config: both layouts declare the same
    /// `architectures` / `model_type`, so only the checkpoint itself distinguishes them.
    ///
    /// The probe is the **decoder's** embedding table, not a vision tensor: a Gemma 4 checkpoint may
    /// legitimately ship without the vision/audio front-ends (a text-only re-export), but it can
    /// never ship without its token embeddings, so this stays decidable for every Gemma 4 snapshot.
    pub fn detect(w: &Weights) -> Result<Self> {
        if w.contains("model.language_model.embed_tokens.weight") {
            Ok(Self::HfUnified)
        } else if w.contains("model.embed_tokens.weight") {
            Ok(Self::LtxPacked)
        } else {
            Err(Error::MissingTensor(
                "Gemma 4: neither `model.language_model.embed_tokens.weight` (the HF unified \
                 layout) nor `model.embed_tokens.weight` (the LTX-2.5 packed layout) is present; \
                 cannot determine the checkpoint's tensor layout"
                    .to_string(),
            ))
        }
    }

    /// The decoder's weight-key root for this layout — what `CausalLm` prefixes its `layers.{i}.*`,
    /// `embed_tokens.weight`, and `norm.weight` lookups with.
    pub fn decoder_root(self) -> &'static str {
        match self {
            Self::HfUnified => "model.language_model",
            Self::LtxPacked => "model",
        }
    }

    /// The vision embedder's tensor prefix.
    fn vision_prefix(self) -> &'static str {
        match self {
            Self::HfUnified => "model.vision_embedder",
            Self::LtxPacked => "vision_model",
        }
    }

    /// The vision→decoder projection's tensor prefix.
    fn vision_proj_prefix(self) -> &'static str {
        match self {
            Self::HfUnified => "model.embed_vision",
            Self::LtxPacked => "multi_modal_projector",
        }
    }

    /// The audio→decoder projection's tensor prefix.
    fn audio_proj_prefix(self) -> &'static str {
        match self {
            Self::HfUnified => "model.embed_audio",
            Self::LtxPacked => "audio_projector",
        }
    }
}

/// The multimodal token ids and front-end geometry read from a Gemma 4 unified `config.json`.
///
/// Every field is read from the config rather than defaulted to a constant where the config carries
/// it: `image_token_id` and friends are checkpoint properties, and a snapshot that disagrees with
/// upstream's numbering must splice at *its* ids, not at ours.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4MmConfig {
    /// `image_token_id` — the soft-token id each image patch row replaces (258880 upstream).
    pub image_token_id: i32,
    /// `boi_token_id` — begin-of-image, emitted before an image's soft-token run (255999 upstream).
    pub boi_token_id: i32,
    /// `eoi_token_id` — end-of-image (258882 upstream).
    pub eoi_token_id: i32,
    /// `audio_token_id` — the soft-token id each audio frame row replaces (258881 upstream).
    pub audio_token_id: i32,
    /// `boa_token_id` — begin-of-audio (256000 upstream).
    pub boa_token_id: i32,
    /// `eoa_token_index` — end-of-audio (258883 upstream). Upstream spells this one `_index`.
    pub eoa_token_id: i32,
    /// Vision geometry, when the config carries a `vision_config`.
    pub vision: Option<Gemma4VisionConfig>,
    /// Audio geometry, when the config carries an `audio_config`.
    pub audio: Option<Gemma4AudioConfig>,
}

/// The `vision_config` block's geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4VisionConfig {
    /// `model_patch_size` — the pixel side of one soft token's square patch (48 upstream, i.e.
    /// `patch_size * pooling_kernel_size` = 16 * 3). Read directly when present, derived from the
    /// two factors otherwise.
    pub patch_pixels: usize,
    /// `mm_posemb_size` — the number of entries in each positional-embedding axis (1120 upstream).
    pub posemb_size: usize,
    /// `num_soft_tokens` — the maximum soft tokens one image may occupy (280 upstream).
    pub max_soft_tokens: usize,
    /// `rms_norm_eps` — reused as the LayerNorm epsilon for the three vision norms.
    pub norm_eps: f32,
}

impl Gemma4VisionConfig {
    /// The flattened length of one patch: `patch_pixels² · 3` (RGB). 6912 upstream.
    pub fn patch_elems(&self) -> usize {
        self.patch_pixels * self.patch_pixels * 3
    }
}

/// The `audio_config` block's geometry.
#[derive(Clone, Debug, PartialEq)]
pub struct Gemma4AudioConfig {
    /// `audio_samples_per_token` — mono samples per audio soft token (640 upstream = 40 ms at
    /// 16 kHz), which is also the projector's input width.
    pub samples_per_token: usize,
    /// The sample rate the projector's framing assumes, from the processor's feature extractor
    /// (16 000 upstream). A clip at any other rate is rejected rather than silently resampled.
    pub sample_rate: u32,
    /// `audio_seq_length` — the maximum audio soft tokens one clip may occupy (750 upstream).
    pub max_soft_tokens: usize,
}

/// Upstream's audio sample rate, used when the snapshot ships no `processor_config.json` to read it
/// from. Every shipped Gemma 4 feature extractor declares 16 kHz.
const DEFAULT_AUDIO_SAMPLE_RATE: u32 = 16_000;
/// Upstream's `audio_seq_length` when the snapshot ships no `processor_config.json`.
const DEFAULT_AUDIO_MAX_SOFT_TOKENS: usize = 750;

impl Gemma4MmConfig {
    /// Parse the multimodal block out of a Gemma 4 unified `config.json` value (the **top level**,
    /// not the `text_config` descent — every field here lives beside `text_config`, not inside it).
    ///
    /// `processor` is the snapshot's `processor_config.json` when present; it carries the audio
    /// sample rate and sequence cap, which `config.json` does not.
    pub fn from_json(v: &Value, processor: Option<&Value>) -> Result<Self> {
        let req_id = |key: &str| -> Result<i32> {
            v.get(key)
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .ok_or_else(|| {
                    Error::Config(format!(
                        "Gemma 4 multimodal config: missing `{key}`; a checkpoint that declares a \
                         vision or audio front-end must name the token id it splices at"
                    ))
                })
        };

        let vision = match v.get("vision_config") {
            None => None,
            Some(vc) => {
                let usize_at = |key: &str| -> Option<usize> {
                    vc.get(key)
                        .and_then(|x| x.as_u64())
                        .and_then(|x| usize::try_from(x).ok())
                        .filter(|&x| x > 0)
                };
                // `model_patch_size` is the authority; `patch_size * pooling_kernel_size` is the
                // documented factorization and the fallback when only the factors are present.
                let patch_pixels = match usize_at("model_patch_size") {
                    Some(p) => p,
                    None => match (usize_at("patch_size"), usize_at("pooling_kernel_size")) {
                        (Some(p), Some(k)) => p * k,
                        _ => {
                            return Err(Error::Config(
                                "Gemma 4 vision_config: needs `model_patch_size`, or both \
                                 `patch_size` and `pooling_kernel_size` to derive it"
                                    .to_string(),
                            ))
                        }
                    },
                };
                Some(Gemma4VisionConfig {
                    patch_pixels,
                    posemb_size: usize_at("mm_posemb_size").ok_or_else(|| {
                        Error::Config(
                            "Gemma 4 vision_config: missing `mm_posemb_size` (the positional \
                             embedding table's per-axis length)"
                                .to_string(),
                        )
                    })?,
                    max_soft_tokens: usize_at("num_soft_tokens").ok_or_else(|| {
                        Error::Config(
                            "Gemma 4 vision_config: missing `num_soft_tokens` (the per-image soft \
                             token budget)"
                                .to_string(),
                        )
                    })?,
                    norm_eps: vc
                        .get("rms_norm_eps")
                        .and_then(|x| x.as_f64())
                        .unwrap_or(1e-6) as f32,
                })
            }
        };

        let audio = match v.get("audio_config") {
            None => None,
            Some(ac) => {
                let fe = processor.and_then(|p| p.get("feature_extractor"));
                // `audio_samples_per_token` appears in both blocks upstream; prefer the model's own
                // `audio_config`, fall back to the feature extractor, and refuse to guess.
                let samples_per_token = ac
                    .get("audio_samples_per_token")
                    .or_else(|| fe.and_then(|f| f.get("audio_samples_per_token")))
                    .or_else(|| ac.get("audio_embed_dim"))
                    .and_then(|x| x.as_u64())
                    .and_then(|x| usize::try_from(x).ok())
                    .filter(|&x| x > 0)
                    .ok_or_else(|| {
                        Error::Config(
                            "Gemma 4 audio_config: missing `audio_samples_per_token` (and no \
                             `audio_embed_dim` to fall back on); cannot frame a waveform"
                                .to_string(),
                        )
                    })?;
                Some(Gemma4AudioConfig {
                    samples_per_token,
                    sample_rate: fe
                        .and_then(|f| f.get("sampling_rate"))
                        .and_then(|x| x.as_u64())
                        .and_then(|x| u32::try_from(x).ok())
                        .filter(|&x| x > 0)
                        .unwrap_or(DEFAULT_AUDIO_SAMPLE_RATE),
                    max_soft_tokens: processor
                        .and_then(|p| p.get("audio_seq_length"))
                        .and_then(|x| x.as_u64())
                        .and_then(|x| usize::try_from(x).ok())
                        .filter(|&x| x > 0)
                        .unwrap_or(DEFAULT_AUDIO_MAX_SOFT_TOKENS),
                })
            }
        };

        Ok(Self {
            image_token_id: req_id("image_token_id")?,
            boi_token_id: req_id("boi_token_id")?,
            eoi_token_id: req_id("eoi_token_id")?,
            audio_token_id: req_id("audio_token_id")?,
            boa_token_id: req_id("boa_token_id")?,
            // Upstream's key really is `eoa_token_index` (the odd one out); accept `eoa_token_id`
            // too rather than failing a snapshot that spells it consistently.
            eoa_token_id: v
                .get("eoa_token_index")
                .or_else(|| v.get("eoa_token_id"))
                .and_then(|x| x.as_i64())
                .map(|x| x as i32)
                .ok_or_else(|| {
                    Error::Config(
                        "Gemma 4 multimodal config: missing `eoa_token_index` (end-of-audio)"
                            .to_string(),
                    )
                })?,
            vision,
            audio,
        })
    }
}

/// The encoder-free vision embedder: three LayerNorms, one dense projection, and a factorized 2-D
/// positional-embedding table.
pub struct Gemma4VisionEmbedder {
    patch_ln1_w: Array,
    patch_ln1_b: Array,
    patch_dense_w: Array,
    patch_dense_b: Array,
    patch_ln2_w: Array,
    patch_ln2_b: Array,
    /// `[posemb_size, hidden]` — the row axis of the `[posemb_size, 2, hidden]` table.
    pos_row: Array,
    /// `[posemb_size, hidden]` — the column axis.
    pos_col: Array,
    pos_norm_w: Array,
    pos_norm_b: Array,
    /// `multi_modal_projector` / `embed_vision`: `[hidden, hidden]`, no bias.
    proj_w: Array,
    cfg: Gemma4VisionConfig,
}

impl Gemma4VisionEmbedder {
    /// Whether `w` carries this layout's vision tensors at all (a Gemma 4 text-only re-export does
    /// not). Probes the projection that must exist for the tower to reach the decoder.
    pub fn present(w: &Weights, layout: Gemma4Layout) -> bool {
        w.contains(&format!("{}.patch_dense.weight", layout.vision_prefix()))
            && w.contains(&format!(
                "{}.embedding_projection.weight",
                layout.vision_proj_prefix()
            ))
    }

    /// Load the tower. Every tensor is required: a partially-present vision embedder is a broken
    /// checkpoint, not a text-only one ([`present`](Self::present) already answered that question).
    pub fn from_weights(
        w: &Weights,
        layout: Gemma4Layout,
        cfg: Gemma4VisionConfig,
    ) -> Result<Self> {
        let vp = layout.vision_prefix();
        let get = |key: String| -> Result<Array> { Ok(w.require(&key)?.as_dtype(COMPUTE_DTYPE)?) };

        let pos = get(format!("{vp}.pos_embedding"))?;
        let shape = pos.shape().to_vec();
        if shape.len() != 3 || shape[1] != 2 {
            return Err(Error::Config(format!(
                "Gemma 4 vision: `{vp}.pos_embedding` must be [posemb_size, 2, hidden] (a row axis \
                 and a column axis); got {shape:?}"
            )));
        }
        if shape[0] as usize != cfg.posemb_size {
            return Err(Error::Config(format!(
                "Gemma 4 vision: `{vp}.pos_embedding` has {} positions but vision_config declares \
                 mm_posemb_size = {}",
                shape[0], cfg.posemb_size
            )));
        }
        let hidden = shape[2];
        // Split the two axes once, at load, so the per-image forward is two plain gathers.
        let pos_row = pos
            .take_axis(Array::from_slice(&[0], &[1]), 1)?
            .reshape(&[shape[0], hidden])?;
        let pos_col = pos
            .take_axis(Array::from_slice(&[1], &[1]), 1)?
            .reshape(&[shape[0], hidden])?;

        let patch_dense_w = get(format!("{vp}.patch_dense.weight"))?;
        let dense_shape = patch_dense_w.shape().to_vec();
        let expected_in = cfg.patch_elems() as i32;
        if dense_shape != [hidden, expected_in] {
            return Err(Error::Config(format!(
                "Gemma 4 vision: `{vp}.patch_dense.weight` is {dense_shape:?} but the config's \
                 {}x{} RGB patch flattens to {expected_in} and pos_embedding's hidden is {hidden}",
                cfg.patch_pixels, cfg.patch_pixels
            )));
        }

        Ok(Self {
            patch_ln1_w: get(format!("{vp}.patch_ln1.weight"))?,
            patch_ln1_b: get(format!("{vp}.patch_ln1.bias"))?,
            patch_dense_w,
            patch_dense_b: get(format!("{vp}.patch_dense.bias"))?,
            patch_ln2_w: get(format!("{vp}.patch_ln2.weight"))?,
            patch_ln2_b: get(format!("{vp}.patch_ln2.bias"))?,
            pos_row,
            pos_col,
            pos_norm_w: get(format!("{vp}.pos_norm.weight"))?,
            pos_norm_b: get(format!("{vp}.pos_norm.bias"))?,
            proj_w: get(format!(
                "{}.embedding_projection.weight",
                layout.vision_proj_prefix()
            ))?,
            cfg,
        })
    }

    /// The vision geometry this tower was built for.
    pub fn config(&self) -> &Gemma4VisionConfig {
        &self.cfg
    }

    /// Embed one image's patches. `patches` is `[N, patch_elems]` in row-major grid order (see
    /// [`patchify`]); `grid` is that image's `(rows, cols)`, whose product must be `N`.
    ///
    /// Returns `[N, hidden]`, ready to splice at the image soft-token rows.
    pub fn forward(&self, patches: &Array, grid: (usize, usize)) -> Result<Array> {
        let (gh, gw) = grid;
        let n = patches.shape()[0] as usize;
        if gh * gw != n {
            return Err(Error::Config(format!(
                "Gemma 4 vision: {n} patches but the grid is {gh}x{gw} = {}",
                gh * gw
            )));
        }
        let eps = self.cfg.norm_eps;
        let x = layer_norm(
            patches,
            Some(&self.patch_ln1_w),
            Some(&self.patch_ln1_b),
            eps,
        )?;
        let x = linear(&x, &self.patch_dense_w, Some(&self.patch_dense_b))?;
        let x = layer_norm(&x, Some(&self.patch_ln2_w), Some(&self.patch_ln2_b), eps)?;

        let (row_idx, col_idx) = posemb_indices(gh, gw, self.cfg.posemb_size);
        let rows = Array::from_slice(&row_idx, &[n as i32]);
        let cols = Array::from_slice(&col_idx, &[n as i32]);
        let pos = add(
            &self.pos_row.take_axis(&rows, 0)?,
            &self.pos_col.take_axis(&cols, 0)?,
        )?;
        let x = add(&x, &pos)?;
        let x = layer_norm(&x, Some(&self.pos_norm_w), Some(&self.pos_norm_b), eps)?;
        linear(&x, &self.proj_w, None)
    }
}

/// The audio projector: one dense map from a raw 640-sample frame to the decoder's hidden width.
pub struct Gemma4AudioEmbedder {
    proj_w: Array,
    cfg: Gemma4AudioConfig,
}

impl Gemma4AudioEmbedder {
    /// Whether `w` carries this layout's audio projection.
    pub fn present(w: &Weights, layout: Gemma4Layout) -> bool {
        w.contains(&format!(
            "{}.embedding_projection.weight",
            layout.audio_proj_prefix()
        ))
    }

    /// Load the projector, checking its input width against the config's frame size.
    pub fn from_weights(w: &Weights, layout: Gemma4Layout, cfg: Gemma4AudioConfig) -> Result<Self> {
        let key = format!("{}.embedding_projection.weight", layout.audio_proj_prefix());
        let proj_w = w.require(&key)?.as_dtype(COMPUTE_DTYPE)?;
        let shape = proj_w.shape().to_vec();
        if shape.len() != 2 || shape[1] as usize != cfg.samples_per_token {
            return Err(Error::Config(format!(
                "Gemma 4 audio: `{key}` is {shape:?} but the config frames audio at \
                 {} samples per token, so the projection must take that many inputs",
                cfg.samples_per_token
            )));
        }
        let model = Self { proj_w, cfg };
        w.verify_accessed_gpu_view()?;
        Ok(model)
    }

    /// The audio geometry this projector was built for.
    pub fn config(&self) -> &Gemma4AudioConfig {
        &self.cfg
    }

    /// Embed framed audio. `frames` is `[M, samples_per_token]`; returns `[M, hidden]`.
    pub fn forward(&self, frames: &Array) -> Result<Array> {
        let width = frames.shape()[1] as usize;
        if width != self.cfg.samples_per_token {
            return Err(Error::Config(format!(
                "Gemma 4 audio: frames are {width} samples wide, expected {}",
                self.cfg.samples_per_token
            )));
        }
        linear(frames, &self.proj_w, None)
    }
}

/// Both front-ends plus the token ids that place their output, as loaded from one checkpoint.
pub struct Gemma4Mm {
    /// The multimodal token ids and geometry.
    pub cfg: Gemma4MmConfig,
    /// The vision embedder, present iff the checkpoint ships one.
    pub vision: Option<Gemma4VisionEmbedder>,
    /// The audio projector, present iff the checkpoint ships one.
    pub audio: Option<Gemma4AudioEmbedder>,
}

impl Gemma4Mm {
    /// Load whichever front-ends the checkpoint carries. A `vision_config` without vision tensors
    /// (or the reverse) yields `None` for that modality — the provider then declares it unsupported
    /// rather than advertising a capability the weights cannot serve.
    pub fn from_weights(w: &Weights, layout: Gemma4Layout, cfg: Gemma4MmConfig) -> Result<Self> {
        let vision = match (&cfg.vision, Gemma4VisionEmbedder::present(w, layout)) {
            (Some(vc), true) => Some(Gemma4VisionEmbedder::from_weights(w, layout, vc.clone())?),
            _ => None,
        };
        let audio = match (&cfg.audio, Gemma4AudioEmbedder::present(w, layout)) {
            (Some(ac), true) => Some(Gemma4AudioEmbedder::from_weights(w, layout, ac.clone())?),
            _ => None,
        };
        let model = Self { cfg, vision, audio };
        w.verify_accessed_gpu_view()?;
        // The derived arrays (the position table's row / column splits, any BF16 cast) exist
        // before a request needs them, not inside its forward (sc-24446).
        let mut arrays = Vec::new();
        if let Some(v) = &model.vision {
            arrays.extend([
                &v.patch_ln1_w,
                &v.patch_ln1_b,
                &v.patch_dense_w,
                &v.patch_dense_b,
                &v.patch_ln2_w,
                &v.patch_ln2_b,
                &v.pos_row,
                &v.pos_col,
                &v.pos_norm_w,
                &v.pos_norm_b,
                &v.proj_w,
            ]);
        }
        if let Some(a) = &model.audio {
            arrays.push(&a.proj_w);
        }
        {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new().materialize_all(arrays)?;
        }
        Ok(model)
    }
}

// --- pure host geometry (no tensors; unit-testable without a device) ----------------------------

/// Resample the `posemb_size`-entry positional table onto a `gh x gw` patch grid, returning the row
/// and column table indices of each patch in row-major order.
///
/// The table is far longer than any real grid side (1120 vs at most 280), so a grid samples it
/// rather than indexing it directly: patch row `r` of `gh` reads table entry
/// `floor(r * posemb_size / gh)`, which spreads the grid evenly across the table and is exact when
/// `gh` divides `posemb_size`.
///
/// A single-position axis reads entry 0 (`floor(0 * n / 1)`), which is what the formula already
/// gives; it is called out because a 1-row or 1-column image is the degenerate case most likely to
/// be got wrong.
pub fn posemb_indices(gh: usize, gw: usize, posemb_size: usize) -> (Vec<i32>, Vec<i32>) {
    let last = posemb_size.saturating_sub(1);
    let mut rows = Vec::with_capacity(gh * gw);
    let mut cols = Vec::with_capacity(gh * gw);
    for r in 0..gh {
        // `min(last)` is belt-and-braces: the formula cannot exceed `posemb_size - 1` for r < gh,
        // but a clamp here means a future caller cannot turn a geometry bug into an OOB gather.
        let ri = ((r * posemb_size) / gh.max(1)).min(last) as i32;
        for c in 0..gw {
            let ci = ((c * posemb_size) / gw.max(1)).min(last) as i32;
            rows.push(ri);
            cols.push(ci);
        }
    }
    (rows, cols)
}

/// Choose the `(rows, cols)` patch grid for a `width x height` image: the aspect-preserving grid
/// with the most patches that still fits `max_soft_tokens`.
///
/// Both dimensions are at least 1, so even an image smaller than one patch yields a 1x1 grid rather
/// than an empty span (an image contributing zero soft tokens would splice nothing while still
/// costing its `boi`/`eoi` framing).
pub fn soft_token_grid(width: usize, height: usize, max_soft_tokens: usize) -> (usize, usize) {
    let budget = max_soft_tokens.max(1);
    let (w, h) = (width.max(1) as f64, height.max(1) as f64);
    let aspect = w / h;
    // Aspect fidelity first, token count second — NOT the other way round. Maximizing tokens alone
    // picks a grid one row taller than the true ratio whenever that squeezes more patches under the
    // budget (a 1:2 image would take 23x12 = 276 over the exact 22x11 = 242), and since the image is
    // then resized onto that grid, the stretch is baked into what the model sees and into where the
    // resampled positional table places every patch. A systematic distortion on every portrait image
    // is a worse trade than 34 fewer soft tokens.
    const EXACT: f64 = 1e-9;
    let mut best = (1usize, 1usize);
    let mut best_score = (f64::INFINITY, 0usize);
    for gh in 1..=budget {
        let gw = ((gh as f64) * aspect).round().max(1.0) as usize;
        let count = gh * gw;
        if count > budget {
            continue;
        }
        let distortion = ((gw as f64 / gh as f64) / aspect).ln().abs();
        let better = distortion < best_score.0 - EXACT
            || ((distortion - best_score.0).abs() <= EXACT && count > best_score.1);
        if better {
            best = (gh, gw);
            best_score = (distortion, count);
        }
    }
    best
}

/// Split an RGB image of exactly `gh*patch x gw*patch` pixels into row-major patches, each flattened
/// in `(row, col, channel)` order — the layout `patch_dense`'s `[hidden, patch²·3]` weight expects.
///
/// `pixels` is `width * height * 3` interleaved RGB samples **on the 0..255 scale** — exactly what
/// [`resize_bicubic_u8`](crate::image::resize_bicubic_u8) returns. The rescale happens here, once,
/// as `sample / 255`: the shipped processor sets `do_rescale: true` with `rescale_factor: 1/255`
/// and `do_normalize: false` (mean 0, std 1), so there is no mean/std step to apply afterwards.
pub fn patchify(pixels: &[f32], width: usize, height: usize, patch: usize) -> Result<Vec<f32>> {
    if patch == 0 {
        return Err(Error::Config("Gemma 4 vision: patch size 0".to_string()));
    }
    if !width.is_multiple_of(patch) || !height.is_multiple_of(patch) {
        return Err(Error::Config(format!(
            "Gemma 4 vision: {width}x{height} is not a whole number of {patch}x{patch} patches; \
             the caller must resize to a patch multiple first"
        )));
    }
    let expected = width * height * 3;
    if pixels.len() != expected {
        return Err(Error::Config(format!(
            "Gemma 4 vision: {width}x{height} RGB needs {expected} bytes, got {}",
            pixels.len()
        )));
    }
    let (gh, gw) = (height / patch, width / patch);
    let patch_elems = patch * patch * 3;
    let mut out = vec![0f32; gh * gw * patch_elems];
    let plane = patch * patch;
    for pr in 0..gh {
        for pc in 0..gw {
            let base = (pr * gw + pc) * patch_elems;
            for y in 0..patch {
                let src_row = (pr * patch + y) * width * 3 + pc * patch * 3;
                for x in 0..patch {
                    for c in 0..3 {
                        // CHANNEL-major within the patch: `patch_dense` is the Linear form of the
                        // Conv2d patch embedding it replaces, and a Conv2d weight is
                        // `[out, C, kH, kW]` — so its flattened input axis runs channel, then row,
                        // then column. Interleaved (row, col, channel) order feeds the same numbers
                        // through a permuted weight, which produces plausible-looking embeddings
                        // that are off-manifold rather than an error.
                        out[base + c * plane + y * patch + x] = pixels[src_row + x * 3 + c] / 255.0;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Frame a mono waveform into `[M, samples_per_token]` rows, zero-padding the final partial frame
/// and truncating at `max_soft_tokens`.
///
/// Zero-padding (rather than dropping) the tail keeps a clip shorter than one frame audible: a
/// 100-sample clip becomes one frame, not zero.
pub fn audio_frames(
    samples: &[f32],
    samples_per_token: usize,
    max_soft_tokens: usize,
) -> Result<Vec<f32>> {
    if samples_per_token == 0 {
        return Err(Error::Config(
            "Gemma 4 audio: samples_per_token 0".to_string(),
        ));
    }
    if samples.is_empty() {
        return Err(Error::Config(
            "Gemma 4 audio: an empty clip carries no conditioning".to_string(),
        ));
    }
    let frames = samples.len().div_ceil(samples_per_token).min(
        // `max(1)` so a zero cap cannot erase the clip entirely.
        max_soft_tokens.max(1),
    );
    let mut out = vec![0f32; frames * samples_per_token];
    let copy = (frames * samples_per_token).min(samples.len());
    out[..copy].copy_from_slice(&samples[..copy]);
    Ok(out)
}

/// The number of frames [`audio_frames`] will emit for a clip.
pub fn audio_frame_count(
    sample_count: usize,
    samples_per_token: usize,
    max_soft_tokens: usize,
) -> usize {
    if samples_per_token == 0 || sample_count == 0 {
        return 0;
    }
    sample_count
        .div_ceil(samples_per_token)
        .min(max_soft_tokens.max(1))
}

/// Replace each occurrence of `marker` in `ids` with `begin`, `counts[i]` copies of `marker`, then
/// `end` — Gemma 4's framed soft-token span.
///
/// The chat template renders exactly one `marker` per image / audio block; the processor is what
/// expands it, which is what this reproduces. Errors when the number of markers and the number of
/// supplied counts disagree, rather than expanding some and leaving others — a silently
/// unexpanded marker would splice one feature row into a span the decoder sized differently.
pub fn expand_framed_placeholders(
    ids: &[i32],
    marker: i32,
    begin: i32,
    end: i32,
    counts: &[usize],
) -> Result<Vec<i32>> {
    let seen = ids.iter().filter(|&&id| id == marker).count();
    if seen != counts.len() {
        return Err(Error::Config(format!(
            "Gemma 4: {seen} `{marker}` placeholder(s) in the rendered prompt but {} count(s) \
             supplied",
            counts.len()
        )));
    }
    let extra: usize = counts.iter().map(|c| c + 2).sum();
    let mut out = Vec::with_capacity(ids.len() - seen + extra);
    let mut next = 0usize;
    for &id in ids {
        if id == marker {
            out.push(begin);
            out.extend(std::iter::repeat_n(marker, counts[next]));
            out.push(end);
            next += 1;
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

/// Lift host patch rows into an `[N, patch_elems]` array in the compute dtype.
pub fn patch_array(flat: &[f32], patch_elems: usize) -> Result<Array> {
    let n = flat.len() / patch_elems.max(1);
    Ok(Array::from_slice(flat, &[n as i32, patch_elems as i32]).as_dtype(COMPUTE_DTYPE)?)
}

/// Lift host audio frames into an `[M, samples_per_token]` array in the compute dtype.
pub fn frame_array(flat: &[f32], samples_per_token: usize) -> Result<Array> {
    let m = flat.len() / samples_per_token.max(1);
    Ok(Array::from_slice(flat, &[m as i32, samples_per_token as i32]).as_dtype(COMPUTE_DTYPE)?)
}

/// Concatenate per-visual feature blocks into the single `[total, hidden]` buffer the splice
/// consumes, preserving document order.
pub fn concat_features(blocks: &[Array]) -> Result<Array> {
    match blocks {
        [] => Err(Error::Config(
            "Gemma 4: no multimodal features to splice".to_string(),
        )),
        [one] => Ok(one.clone()),
        many => {
            let refs: Vec<&Array> = many.iter().collect();
            Ok(concatenate_axis(&refs, 0)?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn unified_config() -> Value {
        json!({
            "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            "model_type": "gemma4_unified",
            "boi_token_id": 255999,
            "eoi_token_id": 258882,
            "image_token_id": 258880,
            "boa_token_id": 256000,
            "eoa_token_index": 258883,
            "audio_token_id": 258881,
            "text_config": { "model_type": "gemma4_unified_text" },
            "vision_config": {
                "model_type": "gemma4_unified_vision",
                "patch_size": 16,
                "pooling_kernel_size": 3,
                "model_patch_size": 48,
                "mm_posemb_size": 1120,
                "num_soft_tokens": 280,
                "mm_embed_dim": 3840,
                "output_proj_dims": 3840,
                "rms_norm_eps": 1e-6
            },
            "audio_config": {
                "model_type": "gemma4_unified_audio",
                "audio_embed_dim": 640,
                "audio_samples_per_token": 640,
                "rms_norm_eps": 1e-6
            }
        })
    }

    fn processor_config() -> Value {
        json!({
            "audio_seq_length": 750,
            "image_seq_length": 280,
            "feature_extractor": {
                "audio_samples_per_token": 640,
                "sampling_rate": 16000
            }
        })
    }

    #[test]
    fn parses_the_shipped_token_ids_and_geometry() {
        let cfg = Gemma4MmConfig::from_json(&unified_config(), Some(&processor_config())).unwrap();
        assert_eq!(cfg.image_token_id, 258880);
        assert_eq!(cfg.boi_token_id, 255999);
        assert_eq!(cfg.eoi_token_id, 258882);
        assert_eq!(cfg.audio_token_id, 258881);
        assert_eq!(cfg.boa_token_id, 256000);
        assert_eq!(cfg.eoa_token_id, 258883);

        let v = cfg.vision.expect("a vision_config");
        assert_eq!(v.patch_pixels, 48);
        assert_eq!(v.patch_elems(), 6912, "48x48 RGB flattens to 6912");
        assert_eq!(v.posemb_size, 1120);
        assert_eq!(v.max_soft_tokens, 280);

        let a = cfg.audio.expect("an audio_config");
        assert_eq!(a.samples_per_token, 640);
        assert_eq!(a.sample_rate, 16_000);
        assert_eq!(a.max_soft_tokens, 750);
    }

    #[test]
    fn derives_the_patch_side_from_its_factors_when_unstated() {
        let mut v = unified_config();
        v["vision_config"]
            .as_object_mut()
            .unwrap()
            .remove("model_patch_size");
        let cfg = Gemma4MmConfig::from_json(&v, None).unwrap();
        // 16 x 3 = 48, so the flattened patch is still 6912 — the factorization the config documents.
        assert_eq!(cfg.vision.unwrap().patch_pixels, 48);
    }

    #[test]
    fn a_config_missing_a_token_id_is_refused_not_defaulted() {
        // Splicing at a guessed id would put image features on ordinary text rows.
        let mut v = unified_config();
        v.as_object_mut().unwrap().remove("image_token_id");
        let err = Gemma4MmConfig::from_json(&v, None).expect_err("must refuse");
        assert!(
            format!("{err}").contains("image_token_id"),
            "the error must name the missing key: {err}"
        );
    }

    #[test]
    fn text_only_config_parses_with_no_front_ends() {
        let mut v = unified_config();
        v.as_object_mut().unwrap().remove("vision_config");
        v.as_object_mut().unwrap().remove("audio_config");
        let cfg = Gemma4MmConfig::from_json(&v, None).unwrap();
        assert!(cfg.vision.is_none());
        assert!(cfg.audio.is_none());
    }

    #[test]
    fn audio_sample_rate_falls_back_to_upstreams_when_no_processor_config() {
        let cfg = Gemma4MmConfig::from_json(&unified_config(), None).unwrap();
        let a = cfg.audio.unwrap();
        assert_eq!(a.sample_rate, 16_000);
        assert_eq!(a.max_soft_tokens, 750);
    }

    #[test]
    fn soft_token_grid_fits_the_budget_and_tracks_aspect() {
        // A square image gets a square grid within budget: 16x16 = 256 <= 280, and 17x17 = 289 > 280.
        assert_eq!(soft_token_grid(480, 480, 280), (16, 16));
        // A 2:1 landscape image gets an EXACTLY 2:1 grid, the largest that fits: 11x22 = 242
        // (12x24 = 288 overruns). The nearby 12x23 = 276 packs in more patches but is not 2:1 —
        // preferring it would stretch the image, which is the trade this rule refuses.
        assert_eq!(soft_token_grid(960, 480, 280), (11, 22));
        // Portrait mirrors it exactly.
        assert_eq!(soft_token_grid(480, 960, 280), (22, 11));
        // A 5:3 image likewise lands on an exact ratio: 12x20 = 240.
        assert_eq!(soft_token_grid(500, 300, 280), (12, 20));
        // Every grid stays within the budget and is never empty.
        for (w, h) in [
            (960, 480),
            (480, 960),
            (500, 300),
            (1, 999),
            (999, 1),
            (37, 53),
        ] {
            let (gh, gw) = soft_token_grid(w, h, 280);
            assert!(
                gh * gw <= 280,
                "{w}x{h} -> grid {gh}x{gw} exceeds the budget"
            );
            assert!(gh >= 1 && gw >= 1, "{w}x{h} -> empty grid {gh}x{gw}");
        }
        // Smaller than one patch still yields a real span.
        assert_eq!(soft_token_grid(10, 10, 280), (16, 16));
        // A tiny budget cannot produce an empty grid.
        assert_eq!(soft_token_grid(100, 100, 1), (1, 1));
    }

    #[test]
    fn posemb_indices_spread_the_table_across_the_grid() {
        // A 2x2 grid over a 1120-entry table samples the quarter points of each axis.
        let (rows, cols) = posemb_indices(2, 2, 1120);
        assert_eq!(rows, vec![0, 0, 560, 560]);
        assert_eq!(cols, vec![0, 560, 0, 560]);
        // Row-major order: the row index is constant across a row, the column index cycles.
        let (rows, cols) = posemb_indices(2, 3, 1120);
        assert_eq!(rows, vec![0, 0, 0, 560, 560, 560]);
        assert_eq!(cols, vec![0, 373, 746, 0, 373, 746]);
        // A single-position axis reads entry 0 and never runs off the table.
        let (rows, cols) = posemb_indices(1, 1, 1120);
        assert_eq!((rows, cols), (vec![0], vec![0]));
        // Every index stays in range even when the grid is as long as the table.
        let (rows, _) = posemb_indices(1120, 1, 1120);
        assert_eq!(rows.len(), 1120);
        assert!(rows.iter().all(|&i| (0..1120).contains(&i)));
        assert_eq!(rows[1119], 1119);
    }

    #[test]
    fn patchify_reads_each_patch_channel_major() {
        // 2x1 patches of side 2. Each pixel gets a unique value so the layout is checkable.
        let (w, h, p) = (4usize, 2usize, 2usize);
        let mut pixels = vec![0f32; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    pixels[(y * w + x) * 3 + c] = (y * 40 + x * 10 + c) as f32;
                }
            }
        }
        let out = patchify(&pixels, w, h, p).unwrap();
        assert_eq!(out.len(), 2 * p * p * 3);

        // CHANNEL-major within a patch: the R plane for all 4 pixels, then G, then B — the layout a
        // Conv2d patch embedding's `[out, C, kH, kW]` weight expects. Patch 0 covers x in 0..2, so
        // its R plane is pixels (0,0) (0,1) (1,0) (1,1) => 0, 10, 40, 50.
        let want_r0: Vec<f32> = [0.0, 10.0, 40.0, 50.0].iter().map(|v| v / 255.0).collect();
        assert_eq!(&out[..4], &want_r0[..], "patch 0 R plane");
        // ...then its G plane, the same pixels' channel 1 => 1, 11, 41, 51.
        let want_g0: Vec<f32> = [1.0, 11.0, 41.0, 51.0].iter().map(|v| v / 255.0).collect();
        assert_eq!(&out[4..8], &want_g0[..], "patch 0 G plane");

        // Patch 1 covers x in 2..4 — so the SECOND patch must read the right-hand columns, which is
        // what fails if the patch walk is column-major or the row stride is wrong.
        let want_r1: Vec<f32> = [20.0, 30.0, 60.0, 70.0].iter().map(|v| v / 255.0).collect();
        assert_eq!(
            &out[p * p * 3..p * p * 3 + 4],
            &want_r1[..],
            "patch 1 R plane"
        );

        // Rescale is 1/255 with no mean/std step, so a full-scale sample maps to exactly 1.0.
        assert!(patchify(&[255f32; 12], 2, 2, 2)
            .unwrap()
            .iter()
            .all(|v| *v == 1.0));
    }

    #[test]
    fn patchify_refuses_a_non_patch_multiple() {
        // 5 is not a multiple of 2: silently cropping would drop a pixel column from the conditioning.
        let err = patchify(&[0f32; 5 * 2 * 3], 5, 2, 2).expect_err("must refuse");
        assert!(format!("{err}").contains("whole number"), "{err}");
        // A sample-count mismatch is likewise refused rather than read past the end.
        assert!(patchify(&[0f32; 10], 2, 2, 2).is_err());
    }

    #[test]
    fn audio_frames_pad_the_tail_and_cap_the_span() {
        // 700 samples at 640 per token => 2 frames, the second zero-padded.
        let samples: Vec<f32> = (0..700).map(|i| i as f32).collect();
        let out = audio_frames(&samples, 640, 750).unwrap();
        assert_eq!(out.len(), 2 * 640);
        assert_eq!(out[699], 699.0);
        assert!(out[700..].iter().all(|v| *v == 0.0), "tail must be zeros");
        assert_eq!(audio_frame_count(700, 640, 750), 2);
        // Shorter than one frame still yields one frame, not zero.
        assert_eq!(audio_frames(&[0.5], 640, 750).unwrap().len(), 640);
        assert_eq!(audio_frame_count(1, 640, 750), 1);
        // The cap truncates rather than overflowing the soft-token budget.
        let long: Vec<f32> = vec![1.0; 640 * 10];
        assert_eq!(audio_frames(&long, 640, 3).unwrap().len(), 3 * 640);
        assert_eq!(audio_frame_count(640 * 10, 640, 3), 3);
        // An empty clip is refused, not silently framed as zeros.
        assert!(audio_frames(&[], 640, 750).is_err());
    }

    #[test]
    fn expand_framed_placeholders_wraps_each_span() {
        // One marker, 3 soft tokens: <boi> tok tok tok <eoi>, text preserved around it.
        let ids = vec![7, 258880, 9];
        let out = expand_framed_placeholders(&ids, 258880, 255999, 258882, &[3]).unwrap();
        assert_eq!(out, vec![7, 255999, 258880, 258880, 258880, 258882, 9]);
        // Two markers take their own counts, in order.
        let ids = vec![258880, 5, 258880];
        let out = expand_framed_placeholders(&ids, 258880, 255999, 258882, &[1, 2]).unwrap();
        assert_eq!(
            out,
            vec![255999, 258880, 258882, 5, 255999, 258880, 258880, 258882]
        );
        // No markers, no counts: unchanged.
        assert_eq!(
            expand_framed_placeholders(&[1, 2, 3], 258880, 255999, 258882, &[]).unwrap(),
            vec![1, 2, 3]
        );
    }

    #[test]
    fn expand_framed_placeholders_refuses_a_count_mismatch() {
        // Two markers but one count: expanding the first and leaving the second would splice a
        // feature buffer sized for two images into a prompt with one span.
        let err = expand_framed_placeholders(&[258880, 258880], 258880, 255999, 258882, &[3])
            .expect_err("must refuse");
        assert!(
            format!("{err}").contains("2 `258880` placeholder(s)"),
            "{err}"
        );
        // One marker but two counts is equally refused.
        assert!(expand_framed_placeholders(&[258880], 258880, 255999, 258882, &[1, 1]).is_err());
    }
}
