//! **The MiniMax-H3-Image RefMod identity probe** (SW-7366, SW-7368), the same on both backends.
//!
//! The probe needs no supplied image. It renders one distinctive knitted owl with H3-Image's own
//! text-to-image, extracts every kind of RefMod from that render, and then renders one new scene at
//! the same seeds with each of: nothing, the render as a native edit reference, and each RefMod. It
//! also renders a zero-strength RefMod, a RefMod beside two native references, a RefMod with an
//! H3-Image LoRA on the streamed rung, and the denoising-step curve cases ([`StepCurveCase`]).
//!
//! **What is asserted** is structural: every render completed, each RefMod holds the latent frames
//! its source makes, the render's own execution report lists that many reference slots and the
//! per-step mix its step curve asks for, zero strength renders the text-to-image bytes, a flat step
//! curve renders the bytes of the same RefMod without one, and a fading one does not. **What is reported, never gated,** is the identity
//! score, see [`ReferencePatches::score`].
//!
//! A backend supplies rendering, extraction and the frozen DINOv2 patch encoder through
//! [`ProbeBackend`]; everything else (cases, sources, scoring, receipt, contact sheet) is here.

use std::path::{Path, PathBuf};
use std::time::Instant;

use gen_core::refmod::{
    RefModArtifact, RefModComposition, RefModCurveDirection, RefModCurveEnvelope, RefModCurveShape,
    RefModEntryOptions, RefModExtractRequest, RefModExtractor, RefModRecipe, RefModSource,
};
use gen_core::{CancelFlag, Conditioning, GenerationRequest, Image};
use serde_json::{json, Value};

/// Output side of every render, in pixels.
pub const RENDER_SIDE: u32 = 1024;
/// The seeds every identity case renders.
pub const SEEDS: [u64; 2] = [7366, 7367];
/// The seed of the source render.
const SOURCE_SEED: u64 = 66;
/// DINOv2's native position grid: `37 x 37` patches of 14 px, so positions need no resampling.
pub const PATCH_GRID: usize = 37;
/// Side of each contact-sheet tile.
const TILE: u32 = 320;
/// The pinned encoder behind the score.
const ENCODER: &str = "facebook/dinov2-base@f9e44c814b77203eaa57a6bdbbd535f21ede1415";

const SOURCE_PROMPT: &str =
    "A studio photograph of a single hand-knitted owl toy: teal and mustard \
    patchwork wings, one large purple button eye and one small orange button eye, a red and white \
    striped scarf with a tiny brass bell. The whole toy stands centred on a plain light grey \
    backdrop, soft even light.";
/// Names the class of object and nothing that tells this owl from another, so a render without a
/// reference shows some knitted owl and the score measures this one.
const SCENE_PROMPT: &str =
    "A photograph of a knitted owl toy sitting on a wooden bookshelf beside \
    old books, warm window light.";
const SCENE_WITH_PICTURES_PROMPT: &str = "A photograph of a knitted owl toy sitting on a wooden \
    bookshelf, with the object from <Picture 1> on its left and the object from <Picture 2> on its \
    right, warm window light.";

/// What one render conditions on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeCase {
    /// Text-to-image: the score's floor.
    Nothing,
    /// The source render as a native edit reference: what a RefMod is compared with.
    NativeReference,
    /// `encode` of the one source render (one slot).
    Encode,
    /// `encode` of three views of it (three slots).
    Stacked,
    /// `encode` of a 17-frame zoom over it (two slots).
    Video,
    /// `training` mode without refinement (one 16 x 16 slot).
    Pooled,
    /// `training` mode with its default refinement (one 16 x 16 slot).
    Refined,
}

impl ProbeCase {
    /// Every case, in contact-sheet order.
    pub const ALL: [Self; 7] = [
        Self::Nothing,
        Self::NativeReference,
        Self::Encode,
        Self::Stacked,
        Self::Video,
        Self::Pooled,
        Self::Refined,
    ];

    /// The case's name in labels and the receipt.
    pub fn name(self) -> &'static str {
        match self {
            Self::Nothing => "nothing",
            Self::NativeReference => "native-reference",
            Self::Encode => "refmod-encode",
            Self::Stacked => "refmod-stacked",
            Self::Video => "refmod-video",
            Self::Pooled => "refmod-pooled",
            Self::Refined => "refmod-refined",
        }
    }

    /// The latent frames, and so the reference slots, this case's RefMod must hold; `None` for the
    /// two cases without one.
    pub fn refmod_frames(self) -> Option<usize> {
        match self {
            Self::Nothing | Self::NativeReference => None,
            Self::Encode | Self::Pooled | Self::Refined => Some(1),
            Self::Video => Some(2),
            Self::Stacked => Some(3),
        }
    }

    /// The extraction that makes this case's RefMod out of the source render.
    fn extraction(self, source: &Image) -> Option<(Vec<RefModSource>, RefModRecipe)> {
        let name = self.name();
        let still = |label: &str, image: Image| RefModSource::image(label, image);
        Some(match self {
            Self::Nothing | Self::NativeReference => return None,
            Self::Encode => (
                vec![still("whole", source.clone())],
                RefModRecipe::identity(name),
            ),
            Self::Stacked => (
                vec![
                    still("whole", source.clone()),
                    still("closer", zoom(source, 0.75, 0.5, source.width)),
                    still("upper", zoom(source, 0.6, 0.1, source.width)),
                ],
                RefModRecipe::identity(name),
            ),
            Self::Video => (
                vec![RefModSource::video("zoom", zoom_clip(source), 24.0)],
                RefModRecipe::identity(name),
            ),
            Self::Pooled => (
                vec![still("whole", source.clone())],
                RefModRecipe::pooled(name),
            ),
            Self::Refined => (
                vec![still("whole", source.clone())],
                RefModRecipe::refined(name),
            ),
        })
    }
}

/// One render with a denoising-step curve, at the first seed: the `encode` RefMod, or the source
/// render as a native reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepCurveCase {
    /// The RefMod at full strength on the first step, fading to its blur.
    FadeOut,
    /// The RefMod from its blur on the first step towards full strength.
    FadeIn,
    /// A native reference fading out, with no RefMod in the request.
    NativeFadeOut,
    /// A flat curve: the same bytes as the RefMod without a curve.
    Flat,
}

impl StepCurveCase {
    /// Every case, in contact-sheet order.
    pub const ALL: [Self; 4] = [Self::FadeOut, Self::FadeIn, Self::NativeFadeOut, Self::Flat];

    /// The case's render label.
    pub fn name(self) -> &'static str {
        match self {
            Self::FadeOut => "refmod-step-curve-1-to-0",
            Self::FadeIn => "refmod-step-curve-0-to-1",
            Self::NativeFadeOut => "native-reference-step-curve-1-to-0",
            Self::Flat => "refmod-step-curve-flat",
        }
    }

    /// The request's step curve.
    pub fn curve(self) -> RefModCurveEnvelope {
        let direction = match self {
            Self::FadeOut | Self::NativeFadeOut => RefModCurveDirection::ConceptAtEnd,
            Self::FadeIn => RefModCurveDirection::ConceptAtStart,
            Self::Flat => return RefModCurveEnvelope::FLAT,
        };
        RefModCurveEnvelope {
            direction,
            shape: RefModCurveShape::Linear,
            value: 1.0,
        }
    }

    /// Whether `mixes`, one value per step, are this curve's. The first step is at the very start of
    /// the schedule, so a fade starts exactly at 1 or 0 and never turns back.
    fn accepts(self, mixes: &[f32]) -> bool {
        let first = |v: f32| mixes.first() == Some(&v);
        match self {
            Self::Flat => mixes.iter().all(|&m| m == 1.0) && !mixes.is_empty(),
            Self::FadeOut | Self::NativeFadeOut => {
                first(1.0) && mixes.windows(2).all(|w| w[1] < w[0] && w[1] >= 0.0)
            }
            Self::FadeIn => first(0.0) && mixes.windows(2).all(|w| w[1] > w[0] && w[1] <= 1.0),
        }
    }
}

/// How a backend must render one request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeLoad {
    /// No adapter, admitted against the device's own budget.
    Plain,
    /// The text encoder's vision tower too, for native references.
    Vision,
    /// One H3-Image LoRA, admitted on the bounded-transformer-residency rung.
    StreamedLora,
}

/// One finished render.
#[derive(Clone, Debug)]
pub struct ProbeRender {
    /// The image.
    pub image: Image,
    /// Load plus render wall time.
    pub seconds: f64,
    /// The backend's own measured peak, in bytes.
    pub peak_bytes: u64,
    /// The admitted memory strategy.
    pub strategy: String,
    /// The completed generation's execution identity, serialized.
    pub execution: Value,
}

/// What a backend supplies.
pub trait ProbeBackend {
    /// `mlx` or `candle-cuda`.
    fn name(&self) -> &'static str;
    /// Admit and render `request` at seed `request.seed`. `label` names the saved PNG.
    fn render(&mut self, label: &str, load: ProbeLoad, request: GenerationRequest) -> ProbeRender;
    /// The H3 RefMod extractor. The probe drops it before the next render.
    fn extractor(&mut self) -> Box<dyn RefModExtractor>;
    /// DINOv2-base's final-norm patch tokens of `image` on a [`PATCH_GRID`] square grid, row-major:
    /// `PATCH_GRID * PATCH_GRID * width` values.
    fn patch_tokens(&mut self, image: &Image) -> Vec<f32>;
}

/// `image` as planar RGB in `[-1, 1]`, the DINOv2 encoder's input.
pub fn planar_signed(image: &Image) -> Vec<f32> {
    (0..3)
        .flat_map(|c| {
            image
                .pixels
                .iter()
                .skip(c)
                .step_by(3)
                .map(|&p| f32::from(p) / 127.5 - 1.0)
        })
        .collect()
}

fn to_rgb(image: &Image) -> image::RgbImage {
    image::RgbImage::from_raw(image.width, image.height, image.pixels.clone()).expect("rgb8")
}

/// The square window of `scale` times `image`'s side, horizontally centred and `top` of the spare
/// height from the top, resized to `side`.
fn zoom(image: &Image, scale: f32, top: f32, side: u32) -> Image {
    let edge = (image.width.min(image.height) as f32 * scale).round() as u32;
    let x = (image.width - edge) / 2;
    let y = ((image.height - edge) as f32 * top).round() as u32;
    let view = image::imageops::crop_imm(&to_rgb(image), x, y, edge, edge).to_image();
    let view = image::imageops::resize(&view, side, side, image::imageops::FilterType::CatmullRom);
    Image {
        width: side,
        height: side,
        pixels: view.into_raw(),
    }
}

/// 17 frames at 768 px zooming from the whole render to 70 % of it.
fn zoom_clip(image: &Image) -> Vec<Image> {
    (0..17)
        .map(|i| zoom(image, 1.0 - 0.3 * i as f32 / 16.0, 0.5, 768))
        .collect()
}

/// A flat red disc or blue square on white, 512 px: the two native references beside a RefMod.
fn shape_reference(square: bool) -> Image {
    let pixels = (0..512 * 512)
        .flat_map(|p| {
            let (x, y) = ((p % 512) as f32 - 256.0, (p / 512) as f32 - 256.0);
            match square {
                true if x.abs() < 150.0 && y.abs() < 150.0 => [30, 60, 220],
                false if x.hypot(y) < 150.0 => [220, 30, 30],
                _ => [245, 245, 245],
            }
        })
        .collect();
    Image {
        width: 512,
        height: 512,
        pixels,
    }
}

/// The source render's subject patches: the identity score's reference side.
pub struct ReferencePatches {
    width: usize,
    tokens: Vec<Vec<f32>>,
    share: f64,
}

fn unit(token: &[f32]) -> Vec<f32> {
    let norm = token.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
    token.iter().map(|v| v / norm).collect()
}

impl ReferencePatches {
    /// Keep the patches of `tokens` whose pixels differ from the source's backdrop (the mean of its
    /// outermost pixel ring) by more than 24 levels on average; every patch when none does.
    pub fn new(source: &Image, tokens: &[f32]) -> Self {
        let width = tokens.len() / (PATCH_GRID * PATCH_GRID);
        let (w, h) = (source.width as usize, source.height as usize);
        let pixel = |x: usize, y: usize, c: usize| f64::from(source.pixels[(y * w + x) * 3 + c]);
        let ring: Vec<(usize, usize)> = (0..w)
            .flat_map(|x| [(x, 0), (x, h - 1)])
            .chain((0..h).flat_map(|y| [(0, y), (w - 1, y)]))
            .collect();
        let backdrop: [f64; 3] = std::array::from_fn(|c| {
            ring.iter().map(|&(x, y)| pixel(x, y, c)).sum::<f64>() / ring.len() as f64
        });
        let is_subject = |patch: usize| {
            let (row, col) = (patch / PATCH_GRID, patch % PATCH_GRID);
            let (mut sum, mut n) = (0.0, 0usize);
            for y in row * h / PATCH_GRID..(row + 1) * h / PATCH_GRID {
                for x in col * w / PATCH_GRID..(col + 1) * w / PATCH_GRID {
                    for (c, b) in backdrop.iter().enumerate() {
                        sum += (pixel(x, y, c) - b).abs();
                        n += 1;
                    }
                }
            }
            sum / n.max(1) as f64 > 24.0
        };
        let mut subject: Vec<usize> = (0..PATCH_GRID * PATCH_GRID)
            .filter(|&p| is_subject(p))
            .collect();
        if subject.is_empty() {
            subject = (0..PATCH_GRID * PATCH_GRID).collect();
        }
        Self {
            width,
            share: subject.len() as f64 / (PATCH_GRID * PATCH_GRID) as f64,
            tokens: subject
                .into_iter()
                .map(|p| unit(&tokens[p * width..(p + 1) * width]))
                .collect(),
        }
    }

    /// For each subject patch of the source, the highest cosine similarity to any patch of the
    /// render, averaged: 1 for the source itself. It finds the same parts and materials wherever the
    /// subject stands in the new scene, so it tells this owl from another knitted owl. It is an
    /// object-instance score from a self-supervised encoder: it does not measure human face
    /// likeness, nor whether the parts are assembled correctly, nor image quality.
    pub fn score(&self, render_tokens: &[f32]) -> f64 {
        let render: Vec<Vec<f32>> = render_tokens.chunks_exact(self.width).map(unit).collect();
        self.tokens
            .iter()
            .map(|r| {
                render
                    .iter()
                    .map(|q| r.iter().zip(q).map(|(a, b)| a * b).sum::<f32>())
                    .fold(f32::MIN, f32::max) as f64
            })
            .sum::<f64>()
            / self.tokens.len() as f64
    }
}

fn find<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    match v {
        Value::Object(m) => m.get(key).or_else(|| m.values().find_map(|v| find(v, key))),
        Value::Array(a) => a.iter().find_map(|v| find(v, key)),
        _ => None,
    }
}

/// How many reference slots `execution` (a serialized execution identity) says were packed; 0 when
/// it lists none. `None` when the identity is unavailable, as Candle's is with an adapter loaded.
pub fn reported_slots(execution: &Value) -> Option<usize> {
    find(execution, "quality_policy").map(|policy| {
        find(policy, "h3_image_reference_slots")
            .and_then(|fact| find(fact, "slots"))
            .and_then(Value::as_array)
            .map_or(0, Vec::len)
    })
}

/// The share of the unblurred reference rows each step saw, from `execution`'s
/// `h3_image_reference_slots`; empty when it lists no slots.
pub fn reported_step_mixes(execution: &Value) -> Vec<f32> {
    find(execution, "h3_image_reference_slots")
        .and_then(|fact| find(fact, "step_mix_bits"))
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|bits| f32::from_bits(bits.as_u64().expect("f32 bits") as u32))
        .collect()
}

/// Tiles of [`TILE`] px, one row per inner slice, on white.
fn contact_sheet(rows: &[Vec<Image>]) -> image::RgbImage {
    let columns = rows.iter().map(Vec::len).max().unwrap_or(0) as u32;
    let mut sheet = image::RgbImage::from_pixel(
        (columns * TILE).max(1),
        (rows.len() as u32 * TILE).max(1),
        image::Rgb([255, 255, 255]),
    );
    for (r, row) in rows.iter().enumerate() {
        for (c, tile) in row.iter().enumerate() {
            let tile = image::imageops::resize(
                &to_rgb(tile),
                TILE,
                TILE,
                image::imageops::FilterType::Triangle,
            );
            image::imageops::replace(
                &mut sheet,
                &tile,
                i64::from(c as u32 * TILE),
                i64::from(r as u32 * TILE),
            );
        }
    }
    sheet
}

fn request(prompt: &str, seed: u64, conditioning: Vec<Conditioning>) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        width: RENDER_SIDE,
        height: RENDER_SIDE,
        count: 1,
        seed: Some(seed),
        conditioning,
        ..Default::default()
    }
}

fn refmod(artifact: &RefModArtifact, strength: f32) -> Conditioning {
    Conditioning::RefModLatent {
        latent: artifact.latent.clone(),
        strength,
        options: RefModEntryOptions::default(),
    }
}

/// The receipt, rewritten after every render so a later failure keeps what was measured.
struct Receipt {
    path: PathBuf,
    value: Value,
}

impl Receipt {
    fn push(&mut self, list: &str, entry: Value) {
        self.value[list]
            .as_array_mut()
            .expect("a receipt list")
            .push(entry);
        self.save();
    }

    fn save(&self) {
        std::fs::write(
            &self.path,
            serde_json::to_vec_pretty(&self.value).expect("receipt JSON"),
        )
        .expect("write the probe receipt");
    }
}

/// Renders one request at a time: scores it, records it, and checks the slots its own report lists.
struct Run<'a> {
    backend: &'a mut dyn ProbeBackend,
    reference: ReferencePatches,
    receipt: Receipt,
    failures: Vec<String>,
}

impl Run<'_> {
    fn render(
        &mut self,
        label: &str,
        load: ProbeLoad,
        mut request: GenerationRequest,
        slots: usize,
        curve: Option<StepCurveCase>,
    ) -> (Image, f64) {
        let seed = request.seed;
        if let Some(case) = curve {
            request.extensions.h3_mut().refmods = Some(RefModComposition {
                step_curve: Some(case.curve()),
                ..Default::default()
            });
        }
        let done = self.backend.render(label, load, request);
        let tokens = self.backend.patch_tokens(&done.image);
        let score = self.reference.score(&tokens);
        let reported = reported_slots(&done.execution);
        let mixes = reported_step_mixes(&done.execution);
        println!(
            "H3_IMAGE_REFMOD_PROBE {label}: identity score {score:.4} | {slots} reference slot(s) | \
             {} | {:.1} s | peak {:.2} GB",
            done.strategy,
            done.seconds,
            done.peak_bytes as f64 / 1e9
        );
        self.receipt.push(
            "renders",
            json!({
                "label": label, "file": format!("{label}.png"), "seed": seed,
                "identityScore": score, "referenceSlots": slots, "reportedSlots": reported,
                "stepMixes": &mixes,
                "memoryStrategy": done.strategy, "seconds": done.seconds,
                "peakBytes": done.peak_bytes, "execution": done.execution,
            }),
        );
        // Checked at the end of the run, so one wrong report does not lose the renders after it.
        if reported != Some(slots) && !(reported.is_none() && load == ProbeLoad::StreamedLora) {
            self.failures.push(format!(
                "{label}: the execution report lists {reported:?} reference slots, expected {slots}"
            ));
        }
        let expected = curve.unwrap_or(StepCurveCase::Flat);
        if !mixes.is_empty() && !expected.accepts(&mixes) || mixes.is_empty() && curve.is_some() {
            self.failures.push(format!(
                "{label}: the execution report's step mixes {mixes:?} are not {expected:?}'s"
            ));
        }
        (done.image, score)
    }
}

/// Run the whole probe and write `receipt.json` and `contact-sheet.png` under `out`.
pub fn run(backend: &mut dyn ProbeBackend, out: &Path) {
    std::fs::create_dir_all(out).expect("create the probe's output directory");
    let source_render = backend.render(
        "source",
        ProbeLoad::Plain,
        request(SOURCE_PROMPT, SOURCE_SEED, Vec::new()),
    );
    let source = source_render.image;
    let source_tokens = backend.patch_tokens(&source);
    let reference = ReferencePatches::new(&source, &source_tokens);
    let mut receipt = Receipt {
        path: out.join("receipt.json"),
        value: json!({
            "schemaVersion": 2,
            "items": ["SW-7366", "SW-7368"],
            "backend": backend.name(),
            "size": [RENDER_SIDE, RENDER_SIDE],
            "seeds": SEEDS,
            "source": {
                "origin": "rendered by this run with H3-Image text-to-image; no supplied image",
                "prompt": SOURCE_PROMPT, "seed": SOURCE_SEED, "file": "source.png",
                "seconds": source_render.seconds, "peakBytes": source_render.peak_bytes,
                "subjectPatchShare": reference.share,
            },
            "scenePrompt": SCENE_PROMPT,
            "scenePromptWithPictures": SCENE_WITH_PICTURES_PROMPT,
            "identityScore": {
                "encoder": ENCODER,
                "definition": "for each subject patch of the source render, the highest cosine \
                    similarity to any patch of the scored render, averaged",
                "shows": "whether this owl's parts, colours and materials appear in the new scene; \
                    `nothing` is the floor and the source itself scores 1",
                "doesNotShow": "human face likeness, correct assembly of the parts, or image quality",
                "gate": "none: reported only",
            },
            "refmods": [], "renders": [],
        }),
    };

    let extractor = backend.extractor();
    let mut artifacts = Vec::new();
    for case in ProbeCase::ALL {
        let Some((sources, recipe)) = case.extraction(&source) else {
            continue;
        };
        let extract = RefModExtractRequest {
            sources,
            mask: None,
            recipe,
            cancel: CancelFlag::default(),
        };
        extractor.validate(&extract).expect("a valid extraction");
        let started = Instant::now();
        let artifact = extractor
            .extract(&extract, &mut |_| {})
            .unwrap_or_else(|e| panic!("{}: extraction failed: {e}", case.name()));
        let seconds = started.elapsed().as_secs_f64();
        assert!(
            artifact.latent.data().iter().all(|v| v.is_finite()),
            "{}: non-finite latent",
            case.name()
        );
        assert_eq!(
            Some(artifact.latent.frames()),
            case.refmod_frames(),
            "{}: latent frames",
            case.name()
        );
        let file = format!("{}.safetensors", case.name());
        std::fs::write(out.join(&file), artifact.to_safetensors_bytes()).expect("write a RefMod");
        receipt.push(
            "refmods",
            json!({
                "case": case.name(), "file": file, "shape": artifact.latent.shape(),
                "kind": artifact.meta.kind, "mode": artifact.meta.mode, "seconds": seconds,
            }),
        );
        artifacts.push((case, artifact));
    }
    drop(extractor);
    let artifact = |case: ProbeCase| {
        &artifacts
            .iter()
            .find(|(c, _)| *c == case)
            .expect("an extracted case")
            .1
    };

    let mut run = Run {
        backend,
        reference,
        receipt,
        failures: Vec::new(),
    };
    let mut rows: Vec<Vec<Image>> = vec![vec![source.clone()]];
    let mut labels = vec![vec!["source".to_owned()]];
    let mut scores = vec![Vec::new(); ProbeCase::ALL.len()];
    for seed in SEEDS {
        let (mut row, mut names) = (Vec::new(), Vec::new());
        for (i, case) in ProbeCase::ALL.into_iter().enumerate() {
            let (load, conditioning, slots) = match case {
                ProbeCase::Nothing => (ProbeLoad::Plain, Vec::new(), 0),
                ProbeCase::NativeReference => (
                    ProbeLoad::Vision,
                    vec![Conditioning::MultiReference {
                        images: vec![source.clone()],
                    }],
                    1,
                ),
                _ => {
                    let a = artifact(case);
                    (ProbeLoad::Plain, vec![refmod(a, 1.0)], a.latent.frames())
                }
            };
            let label = format!("{}-seed{seed}", case.name());
            let (image, score) = run.render(
                &label,
                load,
                request(SCENE_PROMPT, seed, conditioning),
                slots,
                None,
            );
            scores[i].push(score);
            row.push(image);
            names.push(label);
        }
        rows.push(row);
        labels.push(names);
    }

    let encode = artifact(ProbeCase::Encode);
    let seed = SEEDS[0];
    let (zero, _) = run.render(
        "refmod-zero-strength",
        ProbeLoad::Plain,
        request(SCENE_PROMPT, seed, vec![refmod(encode, 0.0)]),
        0,
        None,
    );
    let (beside_natives, _) = run.render(
        "refmod-with-two-native-references",
        ProbeLoad::Vision,
        request(
            SCENE_WITH_PICTURES_PROMPT,
            seed,
            vec![
                refmod(encode, 1.0),
                Conditioning::MultiReference {
                    images: vec![shape_reference(false), shape_reference(true)],
                },
            ],
        ),
        3,
        None,
    );
    let (with_lora, _) = run.render(
        "refmod-with-lora-streamed",
        ProbeLoad::StreamedLora,
        request(SCENE_PROMPT, seed, vec![refmod(encode, 1.0)]),
        1,
        None,
    );
    let zero_is_text_to_image = zero.pixels == rows[1][0].pixels;
    rows.push(vec![zero, beside_natives, with_lora]);
    labels.push(
        [
            "refmod-zero-strength",
            "refmod-with-two-native-references",
            "refmod-with-lora-streamed",
        ]
        .map(String::from)
        .to_vec(),
    );
    let (mut row, mut names) = (Vec::new(), Vec::new());
    for case in StepCurveCase::ALL {
        let (load, conditioning, plain) = match case {
            StepCurveCase::NativeFadeOut => (
                ProbeLoad::Vision,
                Conditioning::MultiReference {
                    images: vec![source.clone()],
                },
                ProbeCase::NativeReference,
            ),
            _ => (ProbeLoad::Plain, refmod(encode, 1.0), ProbeCase::Encode),
        };
        let (image, _) = run.render(
            case.name(),
            load,
            request(SCENE_PROMPT, seed, vec![conditioning]),
            1,
            Some(case),
        );
        let without_curve = &rows[1][plain as usize];
        if (image.pixels == without_curve.pixels) != (case == StepCurveCase::Flat) {
            run.failures.push(format!(
                "{}: only a flat step curve may render the bytes of `{}` without one",
                case.name(),
                plain.name()
            ));
        }
        row.push(image);
        names.push(case.name().to_owned());
    }
    rows.push(row);
    labels.push(names);

    contact_sheet(&rows)
        .save(out.join("contact-sheet.png"))
        .expect("write the contact sheet");
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let receipt = &mut run.receipt;
    receipt.value["contactSheet"] = json!({ "file": "contact-sheet.png", "rows": labels });
    receipt.value["zeroStrengthEqualsTextToImage"] = json!(zero_is_text_to_image);
    receipt.value["meanIdentityScore"] = ProbeCase::ALL
        .iter()
        .zip(&scores)
        .map(|(case, s)| (case.name().to_owned(), json!(mean(s))))
        .collect::<serde_json::Map<_, _>>()
        .into();
    receipt.save();
    println!(
        "H3_IMAGE_REFMOD_PROBE mean identity score per case: {}",
        receipt.value["meanIdentityScore"]
    );
    if !zero_is_text_to_image {
        run.failures
            .push("a zero-strength RefMod must render the text-to-image bytes".into());
    }
    assert!(run.failures.is_empty(), "{}", run.failures.join("; "));
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::refmod::{
        plan_extraction, RefModEncoderGeometry, RefModMaskLayout, RefModPlanInput,
    };

    /// A dark square on a light backdrop.
    fn subject() -> Image {
        let pixels = (0..64 * 64)
            .flat_map(|p| {
                let inside = (16..48).contains(&(p % 64)) && (16..48).contains(&(p / 64));
                [if inside { 20u8 } else { 230 }; 3]
            })
            .collect();
        Image {
            width: 64,
            height: 64,
            pixels,
        }
    }

    /// Tokens whose direction is the patch index modulo `kinds`, plus `offset`.
    fn tokens(kinds: usize, offset: usize) -> Vec<f32> {
        (0..PATCH_GRID * PATCH_GRID)
            .flat_map(|p| {
                let mut t = vec![0.0; 8];
                t[p % kinds + offset] = 3.0;
                t
            })
            .collect()
    }

    #[test]
    fn the_identity_score_is_one_for_the_source_and_ignores_the_backdrop() {
        let reference = ReferencePatches::new(&subject(), &tokens(4, 0));
        assert!(
            (0.2..0.35).contains(&reference.share),
            "{}",
            reference.share
        );
        assert!((reference.score(&tokens(4, 0)) - 1.0).abs() < 1e-6);
        // The same patches in another place still match; unrelated ones do not.
        let mut moved = tokens(4, 0);
        moved.rotate_right(8 * 5);
        assert!((reference.score(&moved) - 1.0).abs() < 1e-6);
        assert!(reference.score(&tokens(4, 4)).abs() < 1e-6);
    }

    /// Every RefMod case plans the latent frames it declares, on the shipped H3 encoder.
    #[test]
    fn every_case_extracts_the_slots_it_declares() {
        let source = zoom(&subject(), 1.0, 0.0, RENDER_SIDE);
        for case in ProbeCase::ALL {
            let Some((sources, recipe)) = case.extraction(&source) else {
                assert_eq!(case.refmod_frames(), None);
                continue;
            };
            let infos: Vec<_> = sources
                .iter()
                .map(|s| RefModPlanInput::Media(s.info()))
                .collect();
            let plan = plan_extraction(
                &infos,
                RefModMaskLayout::None,
                &recipe,
                RefModEncoderGeometry::MINIMAX_H3,
            )
            .unwrap();
            let frames: usize = plan.sources.iter().map(|s| s.stored_latent[0]).sum();
            assert_eq!(Some(frames), case.refmod_frames(), "{}", case.name());
        }
    }

    #[test]
    fn the_reported_slots_come_from_the_render_s_own_report() {
        let fact = json!({ "slots": [{}, {}], "augmentation_seeds": [[1, 2]] });
        let mlx = json!({ "identity": { "quality_policy": { "value": {
            "h3_image_reference_slots": fact } } } });
        let candle = json!({ "identity": { "quality_policy": { "value": { "operations": {
            "h3_image_reference_slots": [{ "value": fact, "repetitions": 1 }] } } } } });
        assert_eq!(reported_slots(&mlx), Some(2));
        assert_eq!(reported_slots(&candle), Some(2));
        let without = json!({ "identity": { "quality_policy": { "value": {} } } });
        assert_eq!(reported_slots(&without), Some(0));
        assert_eq!(reported_slots(&json!({ "reason": {} })), None);
    }

    #[test]
    fn each_step_curve_case_accepts_only_its_own_reported_mixes() {
        let report = |mixes: &[f32]| {
            let bits: Vec<u32> = mixes.iter().map(|m| m.to_bits()).collect();
            json!({ "identity": { "quality_policy": { "value": { "operations": {
                "h3_image_reference_slots": [{ "value": { "slots": [{}], "step_mix_bits": bits } }]
            } } } } })
        };
        let (out, into, flat) = ([1.0, 0.75, 0.25], [0.0, 0.25, 0.75], [1.0; 3]);
        for case in StepCurveCase::ALL {
            let own = match case {
                StepCurveCase::FadeOut | StepCurveCase::NativeFadeOut => out,
                StepCurveCase::FadeIn => into,
                StepCurveCase::Flat => flat,
            };
            for mixes in [out, into, flat] {
                let reported = reported_step_mixes(&report(&mixes));
                assert_eq!(reported, mixes);
                assert_eq!(case.accepts(&reported), mixes == own, "{case:?} {mixes:?}");
            }
            assert!(!case.accepts(&[]));
            // The curve itself agrees, through the function the engine mixes with.
            let curve = case.curve();
            let mixes = [0.0, 0.25, 0.75]
                .map(|t| gen_core::refmod::step_curve_mix(&curve, t).unwrap_or(1.0));
            assert!(case.accepts(&mixes), "{case:?} {mixes:?}");
        }
        assert!(reported_step_mixes(&json!({ "quality_policy": {} })).is_empty());
    }

    #[test]
    fn the_contact_sheet_holds_one_tile_per_render() {
        let sheet = contact_sheet(&[vec![subject()], vec![subject(); 3]]);
        assert_eq!(sheet.dimensions(), (3 * TILE, 2 * TILE));
        assert_eq!(sheet.get_pixel(2 * TILE + TILE / 2, TILE / 2).0, [255; 3]);
        assert!(sheet.get_pixel(TILE / 2, TILE / 2).0[0] < 40);
    }
}
