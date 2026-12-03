//! SW-6062: **MiniMax-H3 RefMods on real weights (Candle/CUDA)** — the engine half of the SW-F281
//! terminal real-weight campaign. Every test is `#[ignore]`d and selected by name with `--exact`
//! plus a run-count assertion (`scripts/ci/real-weights/candle-minimax-h3-refmod/`).
//!
//! | claim | test | weights |
//! |---|---|---|
//! | the identity preset (encode, short edge 1024, 8192 tokens) extracts a finite, non-constant, deterministic RefMod from real `vae/`, and the artifact round-trips its bytes | `real_weight_refmod_identity_extraction_is_deterministic_and_portable` | `minimax-h3` slice |
//! | an ordered image + video + animated-image set with per-source masks extracts in pooled and refined mode at the planned geometry, and refinement moves the latent | `real_weight_refmod_mixed_media_pooled_and_refined_extraction` | `minimax-h3` slice |
//! | the same sources extract to the same artifact bytes and metadata from MiniMax-H3's `vae/` and MiniMax-H3-Image's `vae_diffusers/` (stills; a still + clip set, pooled and refined) | `real_weight_refmod_extraction_is_identical_from_the_h3_image_encoder` | the two VAE folders, staged by the registered proof |
//! | a real RefMod measurably conditions a seeded render on both the base and the reference route; zero strength equals no RefMod; a repeated seed reproduces within the measured noise floor | `real_weight_refmod_conditions_seeded_renders` | slice + `minimax-h3-dit` + `minimax-h3-text-encoder` |
//!
//! Inputs (environment):
//!
//! * `MINIMAX_H3_SNAPSHOT` (required) — the snapshot root holding `vae/`, `tokenizer/`, ….
//! * `MINIMAX_H3_REFMOD_VIDEO_VAE` + `MINIMAX_H3_REFMOD_IMAGE_VAE` — the MiniMax-H3 `vae/` and the
//!   MiniMax-H3-Image `vae_diffusers/` folder; read by the encoder-equality case (SW-7370) only, which
//!   reads no other input. The `model-inference-proofs` profile downloads and binds both.
//! * `MINIMAX_H3_REFMOD_DIT`, `MINIMAX_H3_REFMOD_TE` (optional) — staged tier components; the snapshot's own
//!   `transformer/` and `text_encoder/` otherwise. Runs on `candle_gen::default_device()`: CUDA on a
//!   `--features cuda` build.
//! * `MINIMAX_H3_REFMOD_ASSETS` + `MINIMAX_H3_REFMOD_SELECTION` (optional, together) — the
//!   operator's private asset root and its selection manifest
//!   (`{"source_root", "persons": {"<name>": {"creation": [{"file", ...}], "held_out": [...]}},
//!   "sha256": {"<relative file>": "<hex>"}}`, files relative to the root; the first person by name
//!   is used); every image used is SHA-256 verified. These are personal images: the
//!   workflow never uploads them or anything derived from them. Without them the tests use
//!   deterministic synthetic plates and say so. Synthetic plates prove the real-weight plumbing, never likeness — likeness
//!   is scored by the SceneWorks app campaign.
//! * `MINIMAX_H3_REFMOD_OUT` (optional) — a directory that receives the extracted artifacts, the
//!   render frame digests and a JSON summary per test, for the campaign evidence and the CPU
//!   upstream-exchange lane.
//! * `MINIMAX_H3_REFMOD_STEPS` (optional, default 8) — denoising steps per render.
//!
//! ```sh
//! MINIMAX_H3_SNAPSHOT=<root> cargo test --release -p candle-gen-minimax-h3 --features cuda --test integration \
//!   refmod_real::real_weight_refmod_identity_extraction_is_deterministic_and_portable \
//!   -- --exact --ignored --nocapture
//! ```

use std::path::{Path, PathBuf};

use candle_gen::gen_core::refmod::{
    RefModArtifact, RefModEntryOptions, RefModExtractRequest, RefModExtractor, RefModLatentTensor,
    RefModMask, RefModMaskInput, RefModRecipe, RefModSource, RefModSourceDtype,
    REFMOD_MAX_EXPANDED_TOKENS, REFMOD_PROGRESS_MAX_STEPS,
};
use candle_gen::gen_core::{
    CancelFlag, Conditioning, GenerationOutput, GenerationRequest, H3Checkpoint, Image, LoadSpec,
    Progress, WeightsSource,
};
use candle_gen_minimax_h3::refmod::load_refmod_extractor;
use candle_gen_minimax_h3::tier::{DIT_COMPONENT, TEXT_ENCODER_COMPONENT};
use sha2::{Digest, Sha256};

/// Render geometry: the smallest legal H3 clip at a 16:9 canvas the reference route accepts.
const WIDTH: u32 = 576;
const HEIGHT: u32 = 320;
const FRAMES: u32 = 124;
const SEED: u64 = 6062;
const PROMPT: &str = "A person with short dark hair looks into the camera and smiles, soft window \
                      light, steady close-up, natural colour.";
/// A RefMod must move the render by at least this mean |Δ| (0..255) and by 3x the repeat floor.
const MIN_CONDITIONING_DELTA: f64 = 0.5;

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var(key)
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
}

fn snapshot() -> PathBuf {
    let root = env_path("MINIMAX_H3_SNAPSHOT").expect("MINIMAX_H3_SNAPSHOT=<snapshot root>");
    assert!(
        root.join("vae").join("config.json").is_file(),
        "{} holds no vae/config.json",
        root.display()
    );
    root
}

/// The snapshot root around the VAE folder `key` names.
fn vae_folder_root(key: &str) -> PathBuf {
    let folder = env_path(key).unwrap_or_else(|| panic!("{key}=<VAE folder>"));
    folder.parent().expect("a snapshot root").to_path_buf()
}

fn out_dir() -> Option<PathBuf> {
    let dir = env_path("MINIMAX_H3_REFMOD_OUT")?;
    std::fs::create_dir_all(&dir).expect("create MINIMAX_H3_REFMOD_OUT");
    Some(dir)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A deterministic portrait-like plate: a skin-tone ellipse on a coloured ground, distinct per seed.
fn plate(width: u32, height: u32, seed: u32) -> Image {
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    let (cx, cy) = (width as f32 / 2.0, height as f32 * 0.45);
    let (rx, ry) = (width as f32 * 0.22, height as f32 * 0.3);
    for y in 0..height {
        for x in 0..width {
            let d = ((x as f32 - cx) / rx).powi(2) + ((y as f32 - cy) / ry).powi(2);
            let rgb = if d < 1.0 {
                [
                    (200 + seed * 7 % 40) as u8,
                    (150 + seed * 13 % 50) as u8,
                    (120 + seed * 3 % 40) as u8,
                ]
            } else {
                let t = (x + y + seed * 17) % 255;
                [
                    (30 + t / 4) as u8,
                    (60 + seed * 29 % 120) as u8,
                    (90 + t / 3) as u8,
                ]
            };
            pixels.extend_from_slice(&rgb);
        }
    }
    Image {
        width,
        height,
        pixels,
    }
}

/// The file name alone: operator asset roots and person folders never reach a log.
fn file_name(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

fn read_image(path: &Path) -> Image {
    let rgb = image::open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", file_name(path)))
        .to_rgb8();
    Image {
        width: rgb.width(),
        height: rgb.height(),
        pixels: rgb.into_raw(),
    }
}

/// The first three `creation` stills of the selection's first person, SHA-256 verified against
/// the manifest, or three synthetic plates of mixed size (one above the identity preset's 1024 short
/// edge, so the downscale runs).
fn identity_images() -> (Vec<Image>, &'static str) {
    let Some(root) = env_path("MINIMAX_H3_REFMOD_ASSETS") else {
        return (
            vec![
                plate(1536, 2048, 1),
                plate(1024, 1024, 2),
                plate(768, 1024, 3),
            ],
            "synthetic",
        );
    };
    let manifest = env_path("MINIMAX_H3_REFMOD_SELECTION")
        .expect("MINIMAX_H3_REFMOD_ASSETS needs MINIMAX_H3_REFMOD_SELECTION=<selection manifest>");
    let selection: serde_json::Value = serde_json::from_slice(
        &std::fs::read(&manifest).unwrap_or_else(|e| panic!("{}: {e}", file_name(&manifest))),
    )
    .expect("selection manifest is JSON");
    let persons = selection["persons"]
        .as_object()
        .expect("selection.persons is an object of persons");
    let (_, first) = persons
        .iter()
        .min_by(|a, b| a.0.cmp(b.0))
        .expect("the selection names at least one person");
    let digests = selection["sha256"]
        .as_object()
        .expect("selection.sha256 maps each relative path to its digest");
    let creation = first["creation"]
        .as_array()
        .expect("person.creation is a list of {file, ...}");
    let images = creation
        .iter()
        .take(3)
        .map(|entry| {
            let rel = entry["file"].as_str().expect("creation[].file");
            let want = digests[rel].as_str().unwrap_or_else(|| {
                panic!("{}: no sha256 in the manifest", file_name(Path::new(rel)))
            });
            assert!(
                !rel.starts_with('/') && !rel.split(['/', '\\']).any(|part| part == ".."),
                "selection entry {} must be relative inside the asset root",
                file_name(Path::new(rel))
            );
            let path = root.join(rel);
            let bytes =
                std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", file_name(&path)));
            assert_eq!(
                sha256_hex(&bytes),
                want.to_ascii_lowercase(),
                "{}: sha256 mismatch",
                file_name(Path::new(rel))
            );
            read_image(&path)
        })
        .collect::<Vec<_>>();
    assert!(
        !images.is_empty(),
        "the selection's first person has no creation images"
    );
    (images, "operator")
}

/// `frames` synthetic frames whose ellipse drifts right, so the clip carries motion.
fn moving_clip(frames: u32, width: u32, height: u32, seed: u32) -> Vec<Image> {
    (0..frames)
        .map(|i| {
            let mut img = plate(width, height, seed);
            let shift = (i * 3) as usize % width as usize;
            let row = width as usize * 3;
            for y in 0..height as usize {
                img.pixels[y * row..(y + 1) * row].rotate_right(shift * 3);
            }
            img
        })
        .collect()
}

/// A centred elliptical keep-mask (1 inside, 0 outside).
fn ellipse_mask(width: u32, height: u32) -> RefModMask {
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let values = (0..height)
        .flat_map(|y| {
            (0..width).map(move |x| {
                let d = ((x as f32 - cx) / (width as f32 * 0.35)).powi(2)
                    + ((y as f32 - cy) / (height as f32 * 0.4)).powi(2);
                if d < 1.0 {
                    1.0
                } else {
                    0.0
                }
            })
        })
        .collect();
    RefModMask {
        width,
        height,
        values,
    }
}

fn extract(
    extractor: &dyn RefModExtractor,
    sources: Vec<RefModSource>,
    mask: Option<RefModMaskInput>,
    recipe: RefModRecipe,
) -> RefModArtifact {
    let req = RefModExtractRequest {
        sources,
        mask,
        recipe,
        cancel: CancelFlag::default(),
    };
    extractor
        .validate(&req)
        .expect("the extractor accepts the request");
    // Progress: `Step { current, total }` over work units (encoder clips plus refinement steps),
    // one fixed total, `current` never decreasing and ending at `total`, every source ending on a
    // step and the rest thinned to at most REFMOD_PROGRESS_MAX_STEPS events.
    let mut steps: Vec<(u32, u32)> = Vec::new();
    let artifact = extractor
        .extract(&req, &mut |p| {
            if let Progress::Step { current, total } = p {
                steps.push((current, total));
            }
        })
        .expect("real-weight extraction");
    let total = steps
        .first()
        .map(|s| s.1)
        .expect("extraction reports Step progress");
    assert!(steps.iter().all(|s| s.1 == total), "one fixed Step total");
    assert!(
        steps.windows(2).all(|w| w[0].0 <= w[1].0),
        "Step current never decreases"
    );
    assert_eq!(steps.last().unwrap().0, total, "Step current ends at total");
    assert!(
        total as usize >= req.sources.len(),
        "at least one work unit per source"
    );
    assert!(
        steps.len() <= REFMOD_PROGRESS_MAX_STEPS as usize + req.sources.len(),
        "progress is thinned to at most {REFMOD_PROGRESS_MAX_STEPS} events plus one per source"
    );
    artifact
}

fn assert_plausible_latent(artifact: &RefModArtifact, what: &str) -> f64 {
    let data = artifact.latent.data();
    assert!(!data.is_empty(), "{what}: empty latent");
    assert!(
        data.iter().all(|v| v.is_finite()),
        "{what}: non-finite latent"
    );
    let mean = data.iter().map(|&v| v as f64).sum::<f64>() / data.len() as f64;
    let std =
        (data.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / data.len() as f64).sqrt();
    assert!(
        std > 1e-3,
        "{what}: the latent is ~constant (std {std:.3e})"
    );
    std
}

/// Serialize, read back and require identical tensor bytes and metadata; optionally keep the file.
fn assert_portable(artifact: &RefModArtifact, stem: &str) -> String {
    let bytes = artifact.to_safetensors_bytes();
    let back = RefModArtifact::read_safetensors_bytes(&bytes, None, stem).expect("read back");
    assert_eq!(
        back.latent.shape(),
        artifact.latent.shape(),
        "{stem}: shape"
    );
    assert!(
        back.latent
            .data()
            .iter()
            .zip(artifact.latent.data())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "{stem}: the latent must round-trip bit for bit"
    );
    assert_eq!(back.meta, artifact.meta, "{stem}: metadata must round-trip");
    if let Some(dir) = out_dir() {
        std::fs::write(dir.join(format!("{stem}.safetensors")), &bytes).expect("write artifact");
    }
    sha256_hex(&bytes)
}

fn write_summary(name: &str, value: serde_json::Value) {
    println!("SW6062_REFMOD {name} {value}");
    if let Some(dir) = out_dir() {
        std::fs::write(
            dir.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&value).unwrap(),
        )
        .expect("write summary");
    }
}

fn extractor() -> Box<dyn RefModExtractor> {
    extractor_at(snapshot())
}

fn extractor_at(root: PathBuf) -> Box<dyn RefModExtractor> {
    load_refmod_extractor(&LoadSpec::new(WeightsSource::Dir(root)))
        .expect("load the RefMod extractor")
}

fn identity_refmod(extractor: &dyn RefModExtractor) -> (RefModArtifact, &'static str) {
    let (images, provenance) = identity_images();
    let sources = images
        .into_iter()
        .enumerate()
        .map(|(i, img)| RefModSource::image(format!("identity {i}"), img))
        .collect();
    (
        extract(
            extractor,
            sources,
            None,
            RefModRecipe::identity("sw6062-identity"),
        ),
        provenance,
    )
}

#[test]
#[ignore = "SW-6062: needs MINIMAX_H3_SNAPSHOT (the minimax-h3 slice: vae/); real VAE encode"]
fn real_weight_refmod_identity_extraction_is_deterministic_and_portable() {
    let extractor = extractor();
    let (first, provenance) = identity_refmod(&*extractor);
    let (second, _) = identity_refmod(&*extractor);
    assert_eq!(
        first.meta.mode, "encode",
        "the identity preset is encode mode"
    );
    assert_eq!(first.meta.concept_type, "identity");
    assert!(
        first.token_count() > 0 && first.token_count() <= 8192,
        "8192-token budget"
    );
    let [_, _, h, w] = first.latent.shape();
    assert!(
        h.min(w) * 16 <= 1024,
        "short edge must be downscaled to at most 1024 px"
    );
    let std = assert_plausible_latent(&first, "identity");
    assert!(
        first
            .latent
            .data()
            .iter()
            .zip(second.latent.data())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "two extractions of the same sources must be bit-identical"
    );
    let sha = assert_portable(&first, "sw6062_identity_candle");
    write_summary(
        "identity_extraction_candle",
        serde_json::json!({
            "backend": "candle-cuda", "images": provenance, "shape": first.latent.shape(),
            "tokens": first.token_count(), "latent_std": std, "artifact_sha256": sha,
            "recipe": "identity", "deterministic": true,
        }),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED refmod_real::real_weight_refmod_identity_extraction_is_deterministic_and_portable");
}

#[test]
#[ignore = "SW-6062: needs MINIMAX_H3_SNAPSHOT (the minimax-h3 slice: vae/); real VAE encode + refinement"]
fn real_weight_refmod_mixed_media_pooled_and_refined_extraction() {
    let extractor = extractor();
    let (w, h) = (640u32, 384u32);
    let sources = || {
        vec![
            RefModSource::image("still", plate(w, h, 4)),
            RefModSource::video("clip", moving_clip(17, w, h, 5), 24.0),
            RefModSource::video("animated image", moving_clip(9, w, h, 6), 10.0),
        ]
    };
    let masks = || Some(RefModMaskInput::PerSource(vec![ellipse_mask(w, h); 3]));
    let pooled = extract(
        &*extractor,
        sources(),
        masks(),
        RefModRecipe::pooled("sw6062-pooled"),
    );
    let refined = extract(
        &*extractor,
        sources(),
        masks(),
        RefModRecipe::refined("sw6062-refined"),
    );
    for (artifact, what) in [(&pooled, "pooled"), (&refined, "refined")] {
        assert_eq!(artifact.meta.mode, "training", "{what}: training mode");
        assert!(
            artifact.latent.frames() > 1,
            "{what}: a video source makes a multi-frame RefMod"
        );
        assert_plausible_latent(artifact, what);
        let record = artifact
            .meta
            .provenance
            .as_ref()
            .and_then(|p| p.extraction.as_ref())
            .expect("the extractor records what it produced");
        assert_eq!(record.sources, 3, "{what}: every ordered source is encoded");
    }
    assert_eq!(
        pooled.latent.shape(),
        refined.latent.shape(),
        "same planned geometry"
    );
    let moved = pooled
        .latent
        .data()
        .iter()
        .zip(refined.latent.data())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        moved > 1e-3,
        "refinement must move the pooled latent (max |Δ| {moved:.3e})"
    );
    let pooled_sha = assert_portable(&pooled, "sw6062_mixed_pooled_candle");
    let refined_sha = assert_portable(&refined, "sw6062_mixed_refined_candle");
    write_summary(
        "mixed_extraction_candle",
        serde_json::json!({
            "backend": "candle-cuda", "shape": pooled.latent.shape(), "tokens": pooled.token_count(),
            "pooled_sha256": pooled_sha, "refined_sha256": refined_sha, "refine_max_delta": moved,
            "masks": "per-source ellipse", "sources": ["still", "clip(17f@24)", "animated(9f@10)"],
        }),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED refmod_real::real_weight_refmod_mixed_media_pooled_and_refined_extraction");
}

/// SW-7370: MiniMax-H3-Image's `vae_diffusers/` holds the same encoder as MiniMax-H3's `vae/`, so
/// the same sources must give the same artifact, byte for byte, metadata included. Always on
/// synthetic plates: this is an equality of two loads, not a likeness check.
#[test]
#[ignore = "SW-7370: needs MINIMAX_H3_REFMOD_VIDEO_VAE (vae/) and MINIMAX_H3_REFMOD_IMAGE_VAE (vae_diffusers/); model inference; explicit model-proof workflow"]
fn real_weight_refmod_extraction_is_identical_from_the_h3_image_encoder() {
    use gen_core_h3::h3_refmod::{refmod_vae_folder, RefModVaeFolder};
    let roots = [
        vae_folder_root("MINIMAX_H3_REFMOD_VIDEO_VAE"),
        vae_folder_root("MINIMAX_H3_REFMOD_IMAGE_VAE"),
    ];
    assert_eq!(
        roots
            .each_ref()
            .map(|root| refmod_vae_folder(root).unwrap()),
        [RefModVaeFolder::Video, RefModVaeFolder::Image],
        "each side must read its own folder"
    );
    let (w, h) = (640u32, 384u32);
    let stills = || {
        vec![
            RefModSource::image("large still", plate(1536, 2048, 1)),
            RefModSource::image("still", plate(768, 1024, 3)),
        ]
    };
    // 34 frames span two 17-frame encoder clips, so the temporal chunk plan runs on both configs.
    let mixed = || {
        vec![
            RefModSource::image("still", plate(w, h, 4)),
            RefModSource::video("clip", moving_clip(34, w, h, 5), 24.0),
        ]
    };
    // One extractor at a time, so the two VAEs are never resident together.
    let [video, image] = roots.map(|root| {
        let extractor = extractor_at(root);
        [
            (
                "identity",
                stills(),
                RefModRecipe::identity("sw7370-identity"),
            ),
            ("pooled", mixed(), RefModRecipe::pooled("sw7370-pooled")),
            ("refined", mixed(), RefModRecipe::refined("sw7370-refined")),
        ]
        .map(|(what, sources, recipe)| (what, extract(&*extractor, sources, None, recipe)))
    });
    let mut digests = serde_json::Map::new();
    for ((what, video), (_, image)) in video.iter().zip(&image) {
        assert_plausible_latent(video, what);
        assert_eq!(video.meta, image.meta, "{what}: metadata");
        let sha = assert_portable(video, &format!("sw7370_{what}_video_encoder_candle"));
        assert_eq!(
            sha,
            assert_portable(image, &format!("sw7370_{what}_image_encoder_candle")),
            "{what}: the two encoders must give the same artifact bytes"
        );
        digests.insert(
            what.to_string(),
            serde_json::json!({"shape": video.latent.shape(), "artifact_sha256": sha}),
        );
    }
    write_summary(
        "encoder_equality_candle",
        serde_json::json!({
            "backend": "candle-cuda", "images": "synthetic", "identical": true, "artifacts": digests,
        }),
    );
    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED refmod_real::real_weight_refmod_extraction_is_identical_from_the_h3_image_encoder");
}

fn frames_of(output: GenerationOutput) -> Vec<Image> {
    match output {
        GenerationOutput::Video { frames, .. } => frames,
        _ => panic!("MiniMax-H3 must return a video"),
    }
}

/// Mean |Δ| over every frame and channel, 0..255.
fn mean_abs_delta(a: &[Image], b: &[Image]) -> f64 {
    assert_eq!(a.len(), b.len(), "frame count");
    let (mut sum, mut n) = (0f64, 0usize);
    for (x, y) in a.iter().zip(b) {
        assert_eq!(x.pixels.len(), y.pixels.len(), "frame size");
        for (p, q) in x.pixels.iter().zip(&y.pixels) {
            sum += (*p as f64 - *q as f64).abs();
            n += 1;
        }
    }
    sum / n as f64
}

fn frames_sha256(frames: &[Image]) -> String {
    let mut h = Sha256::new();
    for f in frames {
        h.update(&f.pixels);
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
#[ignore = "SW-6062: needs MINIMAX_H3_SNAPSHOT + transformer/ + text_encoder/ (minimax-h3-dit and \
            minimax-h3-text-encoder rows); six seeded renders"]
fn real_weight_refmod_conditions_seeded_renders() {
    let root = snapshot();
    let steps: u32 = std::env::var("MINIMAX_H3_REFMOD_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let (refmod, provenance) = identity_refmod(&*extractor());
    let mut spec = LoadSpec::new(WeightsSource::Dir(root));
    if let Some(dit) = env_path("MINIMAX_H3_REFMOD_DIT") {
        spec = spec.with_component(DIT_COMPONENT, WeightsSource::Dir(dit));
    }
    if let Some(te) = env_path("MINIMAX_H3_REFMOD_TE") {
        spec = spec.with_component(TEXT_ENCODER_COMPONENT, WeightsSource::Dir(te));
    }
    // The staged tier the DiT/TE components carry (`q4` | `q8`; unset = the dense snapshot):
    // asserted at load, so a mis-staged directory fails instead of rendering another tier.
    let tier = std::env::var("MINIMAX_H3_REFMOD_TIER").unwrap_or_default();
    match tier.as_str() {
        "q4" => spec = spec.with_quant(candle_gen::gen_core::Quant::Q4),
        "q8" => spec = spec.with_quant(candle_gen::gen_core::Quant::Q8),
        "" | "bf16" => {}
        other => panic!("MINIMAX_H3_REFMOD_TIER must be q4, q8 or bf16, got {other}"),
    }
    println!(
        "SW6062_REFMOD_TIER {}",
        if tier.is_empty() { "bf16" } else { &tier }
    );
    let generator = candle_gen_minimax_h3::model::load(&spec).expect("load MiniMax-H3");
    // Every render states its checkpoint. Left unset, `h3_task::resolve_task` puts a RefMod-only
    // request on `transformer_ref/` while the empty one stays on `transformer/`, so each delta
    // below would mix a checkpoint change into the conditioning change it claims to measure. The
    // base comparisons all run on Base (RefMods compose on the base checkpoint, as the community
    // fl2va RefMod workflow does); the reference comparisons all run on Reference.
    let request = |checkpoint: H3Checkpoint, conditioning: Vec<Conditioning>| {
        let mut req = GenerationRequest {
            prompt: PROMPT.into(),
            width: WIDTH,
            height: HEIGHT,
            frames: Some(FRAMES),
            steps: Some(steps),
            seed: Some(SEED),
            conditioning,
            ..Default::default()
        };
        req.extensions.h3_mut().checkpoint = Some(checkpoint);
        req
    };
    let render = |checkpoint: H3Checkpoint, conditioning: Vec<Conditioning>| -> Vec<Image> {
        frames_of(
            generator
                .generate(&request(checkpoint, conditioning), &mut |_p: Progress| {})
                .expect("seeded render"),
        )
    };
    let with_refmod = |strength: f32| Conditioning::RefModLatent {
        latent: refmod.latent.clone(),
        strength,
        options: RefModEntryOptions::default(),
    };
    let reference = Conditioning::Reference {
        image: plate(WIDTH, HEIGHT, 9),
        strength: None,
    };

    let base = render(H3Checkpoint::Base, vec![]);
    let base_refmod = render(H3Checkpoint::Base, vec![with_refmod(1.0)]);
    let base_refmod_again = render(H3Checkpoint::Base, vec![with_refmod(1.0)]);
    let base_zero = render(H3Checkpoint::Base, vec![with_refmod(0.0)]);
    let ref_only = render(H3Checkpoint::Reference, vec![reference.clone()]);
    let ref_refmod = render(H3Checkpoint::Reference, vec![reference, with_refmod(1.0)]);

    // The expanded-token ceiling: one [24, 16, 128, 128] RefMod (65,536 tokens) at 7 copies is
    // 458,752 tokens, above REFMOD_MAX_EXPANDED_TOKENS (429,408), and is refused with the
    // engine's actionable TooManyTokens message rather than rendered.
    let oversized = RefModLatentTensor::new(
        [24, 16, 128, 128],
        (0..24 * 16 * 128 * 128)
            .map(|i| ((i % 97) as f32) / 97.0 - 0.5)
            .collect(),
        RefModSourceDtype::F16,
    )
    .expect("oversized latent");
    let seven_copies = RefModEntryOptions {
        copies: 7,
        ..RefModEntryOptions::default()
    };
    let refusal = match generator.generate(
        &request(
            H3Checkpoint::Reference,
            vec![Conditioning::RefModLatent {
                latent: oversized,
                strength: 1.0,
                options: seven_copies,
            }],
        ),
        &mut |_p: Progress| {},
    ) {
        Ok(_) => panic!("a stack above the token ceiling must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(
        refusal.contains(&(7 * 65_536).to_string())
            && refusal.contains(&REFMOD_MAX_EXPANDED_TOKENS.to_string())
            && refusal.contains("copies"),
        "the refusal must name the total, the ceiling and the remedy: {refusal}"
    );

    let repeat_floor = mean_abs_delta(&base_refmod, &base_refmod_again);
    let gate = MIN_CONDITIONING_DELTA.max(3.0 * repeat_floor);
    let base_delta = mean_abs_delta(&base, &base_refmod);
    let zero_delta = mean_abs_delta(&base, &base_zero);
    let reference_delta = mean_abs_delta(&ref_only, &ref_refmod);
    assert!(
        base_delta > gate,
        "a RefMod must condition the base route ({base_delta:.3} <= {gate:.3})"
    );
    assert!(
        reference_delta > gate,
        "a RefMod must condition the reference route ({reference_delta:.3} <= {gate:.3})"
    );
    assert!(
        zero_delta <= repeat_floor.max(1e-9) * 1.5,
        "zero strength must equal no RefMod ({zero_delta:.4} vs floor {repeat_floor:.4})"
    );
    if let Some(dir) = out_dir() {
        for (name, frames) in [
            ("base", &base),
            ("base_refmod", &base_refmod),
            ("ref_refmod", &ref_refmod),
        ] {
            for (label, frame) in [("first", &frames[0]), ("last", frames.last().unwrap())] {
                image::RgbImage::from_raw(frame.width, frame.height, frame.pixels.clone())
                    .expect("frame")
                    .save(dir.join(format!("render_candle_{name}_{label}.png")))
                    .expect("save frame");
            }
        }
    }
    write_summary(
        "render_candle",
        serde_json::json!({
            "backend": "candle-cuda", "tier": tier, "images": provenance, "width": WIDTH, "height": HEIGHT,
            "frames": FRAMES, "steps": steps, "seed": SEED, "prompt": PROMPT,
            "checkpoints": {"base_comparisons": "base", "reference_comparisons": "reference"},
            "refmod_shape": refmod.latent.shape(), "refmod_tokens": refmod.token_count(),
            "repeat_floor": repeat_floor, "gate": gate, "base_delta": base_delta,
            "zero_strength_delta": zero_delta, "token_ceiling_refusal": refusal, "reference_delta": reference_delta,
            "frames_sha256": {
                "base": frames_sha256(&base), "base_refmod": frames_sha256(&base_refmod),
                "base_refmod_repeat": frames_sha256(&base_refmod_again),
                "base_zero_strength": frames_sha256(&base_zero),
                "reference": frames_sha256(&ref_only), "reference_refmod": frames_sha256(&ref_refmod),
            },
        }),
    );
    #[cfg(feature = "model-inference-proof")]
    println!(
        "MODEL_INFERENCE_BODY_COMPLETED refmod_real::real_weight_refmod_conditions_seeded_renders"
    );
}
