//! Shared test-support helpers (sc-9055 / F-069) — the single home for the PPM read/write, cosine,
//! env-path, and GPU peak-VRAM helpers that had been hand-copied into ~16 `#[cfg(test)]` validation
//! modules across the provider crates.
//!
//! Why one home: the copies had already **drifted** — two PPM header tokenizers (one comment-tolerant,
//! one not) and an f32- vs f64-accumulating cosine. A comment-bearing PPM passed some harnesses and
//! failed others, and a methodology fix had to be mirrored by hand. Concentrating them here makes the
//! behaviour canonical.
//!
//! Weight snapshots are **not** resolved here: inference never self-fetches or derives an HF-cache
//! location (epic 13657); real-weight tests take explicit passed-in env paths.
//!
//! Behaviour is preserved for every caller:
//! * [`read_ppm`] is the **comment-tolerant** tokenizer (a strict superset — the non-tolerant callers only
//!   ever read comment-free `P6` files written by [`write_ppm`], for which the two agree byte-for-byte).
//! * [`cosine`] is the full normalized cosine (`0.0` when either input is the zero vector); [`cosine_dot`]
//!   is the bare dot product for callers whose inputs are already L2-normalized (SDXL/Kolors/FLUX IP).
//!
//! Gated behind the crate `testkit` feature so this test-only surface (and its `std::process` /
//! `nvidia-smi` dependency) never compiles into a production build. Provider crates enable it as a
//! dev-dependency feature: `candle-gen = { path = "...", features = ["testkit"] }` under
//! `[dev-dependencies]`, or `candle-gen/testkit` in a test-only feature.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use sha2::{Digest, Sha256};

use crate::candle_core::{DType, Device, Tensor};
use crate::gen_core::{
    Image, LoadShape, MemoryBackend, MemoryCalibrationIdentity, MemoryEvidenceKey,
    MemoryEvidenceLogRecord, MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryParityContract,
    MemoryParityResult, MemoryReferenceShape, MemoryStrategy, MemoryStrategyParameters,
};

// The backend-neutral slice metrics (`cosine_f64_sums`, `max_abs_diff_slices`, `peak_rel_slices`, …),
// IoU helpers and env resolvers (sc-27323), so a Candle test has one import path for both.
pub use gen_core_testkit::host::*;

/// Check the active image-attention path and the bounded score budget reported by the operations
/// that consumed them. Real-weight probes preserve their ordinary generation path when NAG is absent.
pub fn generate_with_nag_probe(
    generator: &dyn gen_core::Generator,
    req: &gen_core::GenerationRequest,
    progress: &mut dyn FnMut(gen_core::Progress),
    family: &str,
    bounded_budget: u64,
) -> gen_core::Result<gen_core::GenerationOutput> {
    if req.features.nag.is_none() {
        return generator.generate(req, progress);
    }
    generate_nag_probe_report(generator, req, progress, family, bounded_budget)?
        .output
        .ok_or_else(|| gen_core::Error::Msg("missing generated image".into()))
}

/// [`generate_with_nag_probe`] with the whole report, for callers that retain the receipt.
pub fn generate_nag_probe_report(
    generator: &dyn gen_core::Generator,
    req: &gen_core::GenerationRequest,
    progress: &mut dyn FnMut(gen_core::Progress),
    family: &str,
    bounded_budget: u64,
) -> gen_core::Result<gen_core::GenerationReport> {
    let attempt = crate::execution::Attempt::begin();
    let completed = generator.generate_with_report(req, progress)?;
    let operations = attempt.finish_probe_policies();
    let target_rows = format!("{family}/nag/shared_image_target_rows");
    let Some(config) = req
        .features
        .nag
        .as_ref()
        .filter(|config| config.is_active())
    else {
        assert!(
            completed.nag.is_none(),
            "inactive NAG emitted an execution receipt"
        );
        assert!(
            !operations.contains_key(&target_rows),
            "inactive NAG ran the attention branch"
        );
        return Ok(completed);
    };
    let receipt = completed
        .nag
        .as_ref()
        .expect("active NAG execution receipt");
    assert_eq!(*receipt, config.execution_report(receipt.active_steps));
    assert!(receipt.active_steps > 0);
    if req.conditioning.is_empty() {
        assert_eq!(Some(receipt.active_steps), req.steps);
    }
    let observed = &operations[&target_rows];
    assert!(observed.as_array().is_some_and(|rows| rows
        .iter()
        .any(|r| r["value"].as_u64().is_some_and(|n| n > 0))));
    if req.memory.as_ref().is_some_and(|m| m.chunk_attention) {
        let budgets = &operations[&format!("{family}/pipeline/attention_budget")];
        assert!(budgets.as_array().is_some_and(|b| b
            .iter()
            .any(
                |v| v["value"].as_str().and_then(|s| s.parse::<u64>().ok()) == Some(bounded_budget)
            )));
    }
    eprintln!("NAG_PROBE family={family} receipt={receipt:?} operations={operations:?}");
    Ok(completed)
}

/// Run fixed-seed bounded CUDA generations and retain the native output and per-arm observations.
#[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
pub fn run_bounded_nag_proof(
    generator: &dyn gen_core::Generator,
    family: &str,
    bounded_budget: u64,
    output: &Path,
) {
    const EDGE: u32 = 512;
    const STEPS: u32 = 4;
    let mut request = gen_core::GenerationRequest {
        prompt: "Studio photograph of a single red apple on a vivid blue background.".into(),
        width: EDGE,
        height: EDGE,
        guidance: Some(0.0),
        steps: Some(STEPS),
        seed: Some(1234),
        count: 1,
        memory: Some(gen_core::GenerationMemory {
            stage_residency: true,
            tile_vae_decode: true,
            chunk_attention: true,
            ..Default::default()
        }),
        ..Default::default()
    };
    let default = gen_core::NagConfig {
        negative_prompt: "Vivid blue background, deep cobalt blue wall and blue tabletop, saturated azure hues and blue reflected light behind the subject.".into(),
        ..Default::default()
    };
    let custom = gen_core::NagConfig {
        phi: 7.0,
        tau: 3.0,
        alpha: 0.40,
        ..default.clone()
    };
    let zero_phi = gen_core::NagConfig {
        phi: 0.0,
        ..default.clone()
    };
    let zero_alpha = gen_core::NagConfig {
        alpha: 0.0,
        ..default.clone()
    };

    let mut off_pixels = Vec::new();
    let mut default_pixels = Vec::new();
    let mut metrics = Vec::new();
    for (name, config) in [
        ("off", None),
        ("zero-phi", Some(zero_phi)),
        ("zero-alpha", Some(zero_alpha)),
        ("default", Some(default)),
        ("custom", Some(custom)),
    ] {
        request.features.nag = config;
        let mut probe = VramProbe::start_rendered();
        let phase = probe.phase();
        assert!(
            reset_cuda_mempool_high_water(0),
            "reset CUDA live-allocation peak"
        );
        let mut progress_steps = Vec::new();
        let mut stage_loads = 0;
        let started = std::time::Instant::now();
        let report = generate_nag_probe_report(
            generator,
            &request,
            &mut |progress| match progress {
                gen_core::Progress::Step { current, total } => {
                    assert_eq!(total, STEPS);
                    progress_steps.push(current);
                }
                gen_core::Progress::Loading(
                    gen_core::LoadPhase::TextEncoder | gen_core::LoadPhase::Renderer,
                ) => stage_loads += 1,
                _ => {}
            },
            family,
            bounded_budget,
        )
        .expect("complete a bounded native render");
        let seconds = started.elapsed().as_secs_f64();
        let peak_live_bytes =
            cuda_mempool_used_high_bytes(0).expect("read CUDA live-allocation peak");
        assert!(peak_live_bytes > 0);
        probe.end_gen(phase);
        // Later arms may reuse driver-reserved pages: sampled growth can be zero while
        // the CUDA allocator's reset, positive live peak above remains the native peak witness.
        let vram = probe.report();

        assert!(
            stage_loads >= 2,
            "expected staged text and denoise lifecycles"
        );
        assert!(progress_steps.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!((1..=STEPS).all(|step| progress_steps.contains(&step)));
        let Some(gen_core::GenerationOutput::Images(images)) = report.output else {
            panic!("expected generated images");
        };
        let [image] = images.as_slice() else {
            panic!("expected one image");
        };
        assert_eq!((image.width, image.height), (EDGE, EDGE));
        assert_eq!(image.pixels.len(), (EDGE * EDGE * 3) as usize);
        let (min, max) = image
            .pixels
            .iter()
            .fold((u8::MAX, u8::MIN), |(lo, hi), &v| (lo.min(v), hi.max(v)));
        assert!(max - min > 16, "{name}: degenerate render");
        match name {
            "off" => off_pixels.clone_from(&image.pixels),
            "zero-phi" | "zero-alpha" => assert_eq!(
                image.pixels, off_pixels,
                "{name}: bypass changed RGB output"
            ),
            "default" => {
                assert_ne!(image.pixels, off_pixels, "default NAG left RGB unchanged");
                default_pixels.clone_from(&image.pixels);
            }
            "custom" => {
                assert_ne!(image.pixels, off_pixels, "custom NAG left RGB unchanged");
                assert_ne!(
                    image.pixels, default_pixels,
                    "custom NAG matched the default RGB"
                );
            }
            _ => unreachable!("fixed proof arm"),
        }
        let blue = image
            .pixels
            .chunks_exact(3)
            .map(|p| f64::from(p[2].saturating_sub(p[0].max(p[1]))))
            .sum::<f64>()
            / f64::from(EDGE * EDGE);
        image::save_buffer(
            output.join(format!("{name}.png")),
            &image.pixels,
            EDGE,
            EDGE,
            image::ColorType::Rgb8,
        )
        .expect("retain comparison image");
        metrics.push(serde_json::json!({
            "arm": name,
            "requested": request.features.nag,
            "receipt": report.nag,
            "progress_steps": progress_steps,
            "stage_loads": stage_loads,
            "seconds": seconds,
            "cuda_pool_peak_live_bytes": peak_live_bytes,
            "sampled_device_peak_over_baseline_gb": vram.peak_gb,
            "sampled_device_baseline_gb": vram.baseline_gb,
            "mean_blue_dominance": blue,
        }));
    }
    let evidence = serde_json::json!({
        "provider": generator.descriptor().id,
        "prompt": request.prompt,
        "seed": request.seed,
        "width": EDGE,
        "height": EDGE,
        "steps": STEPS,
        "guidance": 0.0,
        "tier": "q4",
        "physical_gpu_index": probe_gpu(),
        "attention_scores_budget": bounded_budget,
        "arms": metrics,
    });
    std::fs::write(
        output.join("metrics.json"),
        serde_json::to_vec_pretty(&evidence).unwrap(),
    )
    .expect("retain NAG comparison metrics");
}

/// Typed inputs for one real-weight calibration observation.
pub struct MemoryEvidenceProbe<'a> {
    pub resolved_route: &'a str,
    pub declared_calibration: MemoryCalibrationIdentity,
    pub observed_calibration: MemoryCalibrationIdentity,
    pub tier: MemoryNumericTier,
    pub load_shape: LoadShape,
    pub mode: MemoryMode,
    pub overlay: Option<String>,
    pub geometry: MemoryGeometry,
    pub strategy: MemoryStrategy,
    pub engaged_composition: Vec<MemoryStrategy>,
    pub parameters: MemoryStrategyParameters,
    pub observed_peak_bytes: u64,
    pub harness_version: &'a str,
    pub output_bytes: &'a [u8],
}

/// The typed E2 evidence axes a probe can carry beyond its geometry.
///
/// Both default to "not supplied", which reproduces the pre-E2 record exactly: no frame rate, and
/// an opaque `legacy-untyped-reference-count-N` carrier shape. That default is only honest for a
/// **still-image** probe. A video probe (`geometry.frames > 1`) that leaves
/// [`frames_per_second`](Self::frames_per_second) unset would fold two genuinely different
/// calibration cells — e.g. Wan2.2 Ti2V-5B at 16 fps and at 24 fps, which admit disjoint frame
/// menus and different peaks — into a single key, so the emitters below refuse it rather than
/// stamp an ambiguous record.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryEvidenceAxes {
    /// The request's public frame rate. Required for a video probe; meaningless for a still.
    pub frames_per_second: Option<u32>,
    /// The typed carrier shape behind `geometry.reference_count`. `None` keeps the opaque legacy
    /// spelling, which is distinct from every typed shape and from a different count.
    pub reference_shape: Option<MemoryReferenceShape>,
}

/// Emit one strict `MEMORY_EVIDENCE_V1` line from a Candle real-weight probe.
///
/// The measurement establishes the prediction at this exact calibration cell, so the observed
/// high-water is written to both peak fields. A later out-of-sample validation must construct
/// [`MemoryEvidenceLogRecord`] directly with the previously promoted prediction.
pub fn memory_evidence_v1_line(probe: MemoryEvidenceProbe<'_>) -> String {
    memory_evidence_v1_line_with_parity(
        probe,
        MemoryParityContract::Exact,
        MemoryParityResult::NotRun,
    )
}

/// Emit one strict observation with the parity contract/result established by a provider-owned
/// real-weight comparator. The ordinary helper above remains conservative (`Exact` / `NotRun`) for
/// harnesses that only capture an output and leave comparison to a later verifier.
pub fn memory_evidence_v1_line_with_parity(
    probe: MemoryEvidenceProbe<'_>,
    parity: MemoryParityContract,
    parity_result: MemoryParityResult,
) -> String {
    memory_evidence_v1_line_with_axes(probe, parity, parity_result, MemoryEvidenceAxes::default())
}

/// Emit one strict observation with explicit typed E2 axes. See [`MemoryEvidenceAxes`].
///
/// # Panics
/// When a video probe (`geometry.frames > 1`) supplies no frame rate: the resulting record would
/// silently share one calibration cell with every other rate at the same geometry.
pub fn memory_evidence_v1_line_with_axes(
    probe: MemoryEvidenceProbe<'_>,
    parity: MemoryParityContract,
    parity_result: MemoryParityResult,
    axes: MemoryEvidenceAxes,
) -> String {
    assert!(
        probe.geometry.frames <= 1 || axes.frames_per_second.is_some(),
        "a {}-frame probe must supply MemoryEvidenceAxes::frames_per_second: without it the record \
         shares one evidence cell with every other frame rate at this geometry",
        probe.geometry.frames
    );
    assert!(
        axes.reference_shape
            .as_ref()
            .is_none_or(|shape| shape.is_none() == (probe.geometry.reference_count == 0)),
        "typed reference shape {:?} contradicts reference_count={}",
        axes.reference_shape,
        probe.geometry.reference_count
    );
    let output_sha256 = format!("{:x}", Sha256::digest(probe.output_bytes));
    MemoryEvidenceLogRecord {
        key: MemoryEvidenceKey {
            // Older probe call sites carry a resolved route but not a catalog-family token. Keeping
            // the route as this legacy record's family is conservative: it cannot share evidence
            // across routes, and new collectors can mint a distinct explicit family key directly.
            model_family: probe.resolved_route.to_owned(),
            resolved_route: probe.resolved_route.to_owned(),
            backend: MemoryBackend::Candle,
            tier: probe.tier,
            load_shape: probe.load_shape,
            mode: probe.mode,
            reference_shape: match axes.reference_shape {
                Some(shape) => shape,
                None if probe.geometry.reference_count == 0 => MemoryReferenceShape::None,
                // Do not silently label an old, shape-less probe as an image reference. The opaque
                // carrier keeps it distinct from every newly typed shape and from a different count.
                None => MemoryReferenceShape::Other(format!(
                    "legacy-untyped-reference-count-{}",
                    probe.geometry.reference_count
                )),
            },
            overlay: probe.overlay,
            geometry: probe.geometry,
            frames_per_second: axes.frames_per_second,
            strategy: probe.strategy,
            engaged_composition: probe.engaged_composition,
            parameters: probe.parameters,
        },
        declared_calibration: probe.declared_calibration,
        observed_calibration: probe.observed_calibration,
        predicted_peak_bytes: probe.observed_peak_bytes,
        observed_peak_bytes: probe.observed_peak_bytes,
        inference_revision: required_git_revision("INFERENCE_REVISION"),
        sceneworks_revision: required_git_revision("SCENEWORKS_REVISION"),
        model_revision: required_git_revision("MEMORY_MODEL_REVISION"),
        model_inventory_sha256: required_sha256("MEMORY_MODEL_INVENTORY_SHA256"),
        harness_version: probe.harness_version.to_owned(),
        output_sha256,
        parity,
        parity_result,
    }
    .to_json_line()
    .expect("real-weight probe must produce a valid MEMORY_EVIDENCE_V1 record")
}

fn required_sha256(name: &str) -> String {
    let value = std::env::var(name).unwrap_or_else(|_| panic!("set {name} to an exact SHA-256"));
    assert!(
        value.len() == 64
            && value
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "{name} must be an exact lowercase 64-character SHA-256"
    );
    value
}

/// The calibration identity the operator/workflow expected before loading the provider.
///
/// The observed identity comes from the provider's exported constant or executable contract and is
/// passed separately to [`MemoryEvidenceProbe`]. Keeping these sources distinct makes a stale runner
/// fail at the writer instead of stamping its expectation onto the observed record.
pub fn expected_memory_calibration(load_shape: LoadShape) -> MemoryCalibrationIdentity {
    let fingerprint = std::env::var("MEMORY_EXPECTED_FINGERPRINT")
        .expect("set MEMORY_EXPECTED_FINGERPRINT to the provider's exported fingerprint");
    let abi = std::env::var("MEMORY_EXPECTED_ABI")
        .expect("set MEMORY_EXPECTED_ABI to the provider's exported ABI")
        .parse::<u32>()
        .expect("MEMORY_EXPECTED_ABI must be an unsigned integer");
    MemoryCalibrationIdentity {
        abi,
        fingerprint,
        load_shape,
    }
}

fn required_git_revision(name: &str) -> String {
    let revision =
        std::env::var(name).unwrap_or_else(|_| panic!("set {name} to an exact Git commit"));
    assert!(
        revision.len() == 40
            && revision
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)),
        "{name} must be an exact lowercase 40-character Git commit"
    );
    revision
}

// ---------------------------------------------------------------------------------------------------
// Env paths
// ---------------------------------------------------------------------------------------------------

/// A required env-var path for an opt-in real-weight test. Panics with a clear message if unset —
/// these tests are `#[ignore]`d and only run when the caller exports the env var.
pub fn env_path(key: &str) -> PathBuf {
    PathBuf::from(std::env::var(key).unwrap_or_else(|_| {
        panic!("set ${key} (see the test module docs for the real-weight run)")
    }))
}

static PROCESS_ENV_MUTEX: Mutex<()> = Mutex::new(());

/// Serialize and restore one process-global environment variable for deterministic tests.
pub struct EnvVarGuard {
    _lock: MutexGuard<'static, ()>,
    key: &'static str,
    prior: Option<OsString>,
}

impl EnvVarGuard {
    pub fn set(key: &'static str, value: Option<&str>) -> Self {
        let lock = PROCESS_ENV_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let prior = std::env::var_os(key);
        match value {
            Some(value) => std::env::set_var(key, value),
            None => std::env::remove_var(key),
        }
        Self {
            _lock: lock,
            key,
            prior,
        }
    }
}

#[cfg(all(test, unix))]
mod env_tests {
    use super::*;

    #[test]
    fn env_guard_restores_non_utf8_value_exactly() {
        use std::os::unix::ffi::OsStringExt;

        const KEY: &str = "CANDLE_GEN_TESTKIT_NON_UTF8";
        let original = OsString::from_vec(vec![b'x', 0xff, b'y']);
        std::env::set_var(KEY, &original);
        {
            let _guard = EnvVarGuard::set(KEY, None);
            assert!(std::env::var_os(KEY).is_none());
        }
        assert_eq!(std::env::var_os(KEY), Some(original));
        std::env::remove_var(KEY);
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        match self.prior.take() {
            Some(value) => std::env::set_var(self.key, value),
            None => std::env::remove_var(self.key),
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// PPM image IO (codec-less — the harnesses own their image IO)
// ---------------------------------------------------------------------------------------------------

/// Minimal binary-`P6` PPM reader — `P6 <w> <h> <maxval>` header then `w*h*3` raw RGB bytes. Tolerant
/// of a single (or several) `#`-comment line and arbitrary header whitespace; enough for hand-prepared
/// reference images (the `image` dep in these crates is built codec-less).
///
/// This is the comment-tolerant tokenizer; on the comment-free files [`write_ppm`] produces it agrees
/// byte-for-byte with the older whitespace-only readers it replaced.
pub fn read_ppm(path: &Path) -> Image {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut i = 0usize;
    let mut tok = || -> String {
        // skip whitespace + comment lines
        loop {
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            } else {
                break;
            }
        }
        let start = i;
        while i < bytes.len() && !bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        String::from_utf8_lossy(&bytes[start..i]).to_string()
    };
    assert_eq!(tok(), "P6", "{} is not a binary (P6) PPM", path.display());
    let w: usize = tok().parse().expect("ppm width");
    let h: usize = tok().parse().expect("ppm height");
    let _max: usize = tok().parse().expect("ppm maxval");
    i += 1; // single whitespace after maxval, before the pixel block
    let pixels = bytes[i..i + w * h * 3].to_vec();
    #[cfg(feature = "model-inference-proof")]
    gen_core::model_input_proof::record_reader_paths(
        "candle-gen::testkit::read_ppm",
        gen_core::model_input_proof::InputRole::Reference,
        &[path],
    );
    Image {
        width: w as u32,
        height: h as u32,
        pixels,
    }
}

/// Write a binary-`P6` PPM (`P6\n<w> <h>\n255\n<rgb bytes>`). Convert to PNG out-of-band for viewing.
pub fn write_ppm(path: &Path, img: &Image) {
    let mut out = format!("P6\n{} {}\n255\n", img.width, img.height).into_bytes();
    out.extend_from_slice(&img.pixels);
    std::fs::write(path, out).unwrap_or_else(|e| panic!("write {}: {e}", path.display()));
}

/// SHA-256 of a file's bytes as lowercase hex, streamed (sc-27389: the real-weight tests' former
/// per-file `sha256_of` copies).
pub fn sha256_file(path: &Path) -> String {
    let mut file =
        std::fs::File::open(path).unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut hasher = Sha256::new();
    std::io::copy(&mut file, &mut hasher)
        .unwrap_or_else(|e| panic!("hash {}: {e}", path.display()));
    format!("{:x}", hasher.finalize())
}

/// Write packed RGB8 `pixels` (`width×height`) as a PNG at `path`, creating its parent directory
/// (sc-27389: the shared body of the real-weight tests' `save_png` helpers).
pub fn save_rgb8_png(path: &Path, pixels: &[u8], width: u32, height: u32) {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
    }
    let buf: image::RgbImage = image::ImageBuffer::from_raw(width, height, pixels.to_vec())
        .expect("frame buffer matches its dimensions");
    buf.save(path)
        .unwrap_or_else(|e| panic!("save {}: {e}", path.display()));
}

/// [`save_rgb8_png`] for an RGB8 [`Image`].
pub fn save_image_png(path: &Path, img: &Image) {
    save_rgb8_png(path, &img.pixels, img.width, img.height);
}

/// [`save_rgb8_png`] to `dir/file_name`, logging `  wrote <path>` to stderr — the preview
/// harnesses' review-artifact writer. Returns the written path.
pub fn save_rgb8_png_in(
    dir: &Path,
    file_name: &str,
    pixels: &[u8],
    width: u32,
    height: u32,
) -> PathBuf {
    let path = dir.join(file_name);
    save_rgb8_png(&path, pixels, width, height);
    eprintln!("  wrote {}", path.display());
    path
}

// ---------------------------------------------------------------------------------------------------
// Preview real-weight harness scaffolding (sc-27413)
// ---------------------------------------------------------------------------------------------------
//
// The per-provider `tests/preview_real_weights.rs` harnesses each carried their own copy of these, and
// the copies had drifted in exactly the places a gate must not: one input reader skipped where the
// others failed, one integer knob silently fell back on a typo, one correlation returned NaN on a flat
// frame. One copy now.

/// An input a real-weight row cannot run without. Missing means **fail**, not skip: a row that
/// early-returns on an unset variable still reports SUCCESS, and a skipped gate is indistinguishable in
/// a log from one that ran and proved something.
pub fn required_path(name: &str) -> PathBuf {
    env_path_opt(name).unwrap_or_else(|| {
        panic!(
            "{name} must be set for this row — skipping it would report success while proving \
             nothing"
        )
    })
}

/// An optional integer knob: `fallback` when unset, a **panic** when set but unparsable (a typo must
/// not silently run the default and report it as the requested configuration).
pub fn env_u32(name: &str, fallback: u32) -> u32 {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .parse()
                .unwrap_or_else(|_| panic!("{name} must parse as an integer, got {value:?}"))
        })
        .unwrap_or(fallback)
}

/// Where a harness writes its review artifacts: `$var` when set, else `temp_dir()/fallback`.
pub fn artifact_dir_or_temp(var: &str, fallback: &str) -> PathBuf {
    env_path_opt(var).unwrap_or_else(|| std::env::temp_dir().join(fallback))
}

/// The single image of a one-image render.
pub fn one_image(out: crate::gen_core::GenerationOutput) -> Image {
    let crate::gen_core::GenerationOutput::Images(mut images) = out else {
        panic!("expected GenerationOutput::Images");
    };
    assert_eq!(images.len(), 1, "these rows render a single image");
    images.pop().expect("one image")
}

/// A [`PreviewSink`](crate::gen_core::PreviewSink) that records every frame, plus the shared handle
/// to read them back.
pub fn collecting_sink() -> (
    crate::gen_core::PreviewSink,
    std::sync::Arc<Mutex<Vec<crate::gen_core::PreviewFrame>>>,
) {
    let frames = std::sync::Arc::new(Mutex::new(Vec::new()));
    let captured = std::sync::Arc::clone(&frames);
    let sink =
        crate::gen_core::PreviewSink::new(move |frame| crate::lock_recover(&captured).push(frame));
    (sink, frames)
}

/// Mean absolute per-channel distance between two equal-length RGB8 buffers.
pub fn mean_abs_delta(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "compared buffers must match in length");
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x as f64 - y as f64).abs())
        .sum::<f64>()
        / a.len() as f64
}

/// Pearson correlation between two equal-length RGB8 buffers over all channels; `0` when either is
/// flat (a constant frame correlates with nothing, rather than poisoning a gate with NaN).
pub fn correlation(a: &[u8], b: &[u8]) -> f64 {
    assert_eq!(a.len(), b.len(), "compared buffers must match in length");
    let n = a.len() as f64;
    let (ma, mb) = (
        a.iter().map(|&v| v as f64).sum::<f64>() / n,
        b.iter().map(|&v| v as f64).sum::<f64>() / n,
    );
    let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
    for (&x, &y) in a.iter().zip(b) {
        let (dx, dy) = (x as f64 - ma, y as f64 - mb);
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    if da == 0.0 || db == 0.0 {
        return 0.0;
    }
    num / (da.sqrt() * db.sqrt())
}

/// Area-average (box) downsample of a raw RGB8 buffer to `(w, h)`: each target pixel is the integer
/// mean of the source pixels its cell covers (at least one).
pub fn downsample_box_raw(pixels: &[u8], src_w: u32, src_h: u32, w: u32, h: u32) -> Vec<u8> {
    let (sw, sh) = (src_w as usize, src_h as usize);
    let (tw, th) = (w as usize, h as usize);
    let mut out = vec![0u8; tw * th * 3];
    for ty in 0..th {
        for tx in 0..tw {
            let (x0, x1) = (tx * sw / tw, ((tx + 1) * sw / tw).max(tx * sw / tw + 1));
            let (y0, y1) = (ty * sh / th, ((ty + 1) * sh / th).max(ty * sh / th + 1));
            for c in 0..3 {
                let (mut sum, mut n) = (0u32, 0u32);
                for y in y0..y1.min(sh) {
                    for x in x0..x1.min(sw) {
                        sum += pixels[(y * sw + x) * 3 + c] as u32;
                        n += 1;
                    }
                }
                out[(ty * tw + tx) * 3 + c] = (sum / n.max(1)) as u8;
            }
        }
    }
    out
}

/// [`downsample_box_raw`] of an [`Image`].
pub fn downsample_box(img: &Image, w: u32, h: u32) -> Vec<u8> {
    downsample_box_raw(&img.pixels, img.width, img.height, w, h)
}

/// Nearest-neighbour resample of a raw RGB8 buffer to `(w, h)`.
pub fn downsample_nearest_raw(pixels: &[u8], src_w: u32, src_h: u32, w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let sx = (x as u64 * src_w as u64 / w as u64) as u32;
            let sy = (y as u64 * src_h as u64 / h as u64) as u32;
            let idx = ((sy * src_w + sx) * 3) as usize;
            out.extend_from_slice(&pixels[idx..idx + 3]);
        }
    }
    out
}

/// [`downsample_nearest_raw`] of an [`Image`].
pub fn downsample_nearest(img: &Image, w: u32, h: u32) -> Vec<u8> {
    downsample_nearest_raw(&img.pixels, img.width, img.height, w, h)
}

/// Lay preview `frames` out side by side as one horizontal RGB8 contact sheet `(pixels, width,
/// height)`, so a reviewer sees the progression at a glance. Every frame must share the first's size.
pub fn preview_strip_sheet(frames: &[crate::gen_core::PreviewFrame]) -> (Vec<u8>, u32, u32) {
    assert!(!frames.is_empty(), "an empty strip cannot be written");
    let (w, h) = (
        frames[0].image.width as usize,
        frames[0].image.height as usize,
    );
    let strip_w = w * frames.len();
    let mut strip = vec![0u8; strip_w * h * 3];
    for (i, frame) in frames.iter().enumerate() {
        assert_eq!(
            (frame.image.width as usize, frame.image.height as usize),
            (w, h),
            "every strip frame must share one size"
        );
        for y in 0..h {
            let src = &frame.image.pixels[y * w * 3..(y + 1) * w * 3];
            let x0 = (y * strip_w + i * w) * 3;
            strip[x0..x0 + w * 3].copy_from_slice(src);
        }
    }
    (strip, strip_w as u32, h as u32)
}

/// Mean absolute per-byte difference between two equal-size RGB renders (the
/// injection-changes-the-output sanity metric). Panics on a size mismatch.
pub fn mean_abs_diff(a: &Image, b: &Image) -> f32 {
    assert_eq!(a.pixels.len(), b.pixels.len(), "render size mismatch");
    let sum: u64 = a
        .pixels
        .iter()
        .zip(&b.pixels)
        .map(|(x, y)| (*x as i32 - *y as i32).unsigned_abs() as u64)
        .sum();
    sum as f32 / a.pixels.len() as f32
}

// ---------------------------------------------------------------------------------------------------
// Cosine similarity
// ---------------------------------------------------------------------------------------------------

/// Cosine similarity of two equal-length embeddings, normalizing internally (inputs need NOT be
/// pre-normalized). Returns `0.0` when either input is the zero vector.
pub fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na * nb)
    }
}

/// Largest absolute elementwise difference between two same-shape f32 tensors (sc-27381).
pub fn tensor_max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
    assert_eq!(a.dims(), b.dims(), "max_abs_diff needs same-shape tensors");
    (a - b)
        .and_then(|d| d.abs())
        .and_then(|d| d.flatten_all())
        .and_then(|d| d.max(0))
        .and_then(|d| d.to_scalar::<f32>())
        .expect("f32 tensors")
}

/// The tensor cast to f32, flattened and read back to the host.
pub fn tensor_f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .expect("tensor reads back as f32")
}

fn scalar_f32(t: crate::candle_core::Result<Tensor>) -> f32 {
    t.and_then(|t| t.to_scalar::<f32>()).expect("f32 scalar")
}

/// `max|a − b|` with both inputs cast to f32 **before** the device subtraction (a bf16 difference
/// would otherwise round in bf16), then a device max.
pub fn tensor_max_abs_diff_f32(a: &Tensor, b: &Tensor) -> f32 {
    let a = a.to_dtype(DType::F32).expect("cast a to f32");
    let b = b.to_dtype(DType::F32).expect("cast b to f32");
    tensor_max_abs_diff(&a, &b)
}

/// `max|a − b|` as a host fold over the f32 read-backs ([`max_abs_diff_slices`], NaN-skipping).
pub fn tensor_max_abs_diff_host(a: &Tensor, b: &Tensor) -> f32 {
    max_abs_diff_slices(&tensor_f32_vec(a), &tensor_f32_vec(b))
}

/// `max|t|` as a device reduction (cast to f32 first; `abs`/`max` are exact in any dtype).
pub fn tensor_max_abs(t: &Tensor) -> f32 {
    scalar_f32(
        t.to_dtype(DType::F32)
            .and_then(|t| t.abs())
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.max(0)),
    )
}

/// `max|t|` as a host fold over the f32 read-back ([`max_abs_slice`], NaN-skipping).
pub fn tensor_max_abs_host(t: &Tensor) -> f32 {
    max_abs_slice(&tensor_f32_vec(t))
}

/// Peak relative error on the device: both inputs cast to f32, `max|got − want|` over `max|want|`
/// (raised to `floor` when given).
pub fn tensor_peak_rel(got: &Tensor, want: &Tensor, floor: Option<f32>) -> f32 {
    let peak = tensor_max_abs(want);
    tensor_max_abs_diff_f32(got, want) / floor.map_or(peak, |f| peak.max(f))
}

/// Peak relative error as an f32 **host** fold over the read-backs ([`peak_rel_slices`]).
pub fn tensor_peak_rel_host(got: &Tensor, want: &Tensor, floor: Option<f32>) -> f32 {
    peak_rel_slices(&tensor_f32_vec(got), &tensor_f32_vec(want), floor)
}

/// [`tensor_peak_rel_host`] with the floor and the division in f64 ([`peak_rel_slices_f64`]).
pub fn tensor_peak_rel_host_f64(got: &Tensor, want: &Tensor, floor: Option<f64>) -> f64 {
    peak_rel_slices_f64(&tensor_f32_vec(got), &tensor_f32_vec(want), floor)
}

/// `max|a − b| / max|b|` (both cast to f32, device reductions), except that an all-zero `b`
/// returns the raw `max|a − b|` instead of dividing by zero.
pub fn tensor_peak_rel_or_abs(a: &Tensor, b: &Tensor) -> f32 {
    let (diff, scale) = (tensor_max_abs_diff_f32(a, b), tensor_max_abs(b));
    if scale == 0.0 {
        diff
    } else {
        diff / scale
    }
}

/// Cosine from three device `sum_all`s of the flattened inputs in their own dtype (read back as
/// f32); the square roots, the guard and the division run on the host.
pub fn tensor_cosine_device_sums(a: &Tensor, b: &Tensor, denom: Denom) -> f32 {
    let a = a.flatten_all().expect("flatten a");
    let b = b.flatten_all().expect("flatten b");
    let dot = scalar_f32((&a * &b).and_then(|t| t.sum_all()));
    let na = scalar_f32((&a * &a).and_then(|t| t.sum_all())).sqrt();
    let nb = scalar_f32((&b * &b).and_then(|t| t.sum_all())).sqrt();
    dot / denom.apply_f32(na * nb)
}

/// Cosine accumulated in f32 on the host over the f32 read-backs ([`cosine_f32_sums`]).
pub fn tensor_cosine_f32_sums(a: &Tensor, b: &Tensor, denom: Denom) -> f32 {
    cosine_f32_sums(&tensor_f32_vec(a), &tensor_f32_vec(b), denom)
}

/// Intersection-over-union of two binary (0/1) mask tensors, from device f32 sums; two empty masks
/// are a perfect match (`1.0`).
pub fn tensor_iou(a: &Tensor, b: &Tensor) -> f32 {
    let af = a.to_dtype(DType::F32).expect("cast a to f32");
    let bf = b.to_dtype(DType::F32).expect("cast b to f32");
    let inter = scalar_f32((&af * &bf).and_then(|t| t.sum_all()));
    let union = scalar_f32(af.sum_all()) + scalar_f32(bf.sum_all()) - inter;
    if union <= 0.0 {
        1.0
    } else {
        inter / union
    }
}

/// Bare dot product of two equal-length vectors — the cosine metric when both inputs are already
/// L2-normalized (the SDXL / Kolors / FLUX IP-adapter feature extractors normalize before comparing).
pub fn cosine_dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Cosine similarity for Candle tensors, accumulated in `f64` to keep quantization fixture
/// comparisons stable. The tensors are cast to `f32`, flattened and read back on the CPU; `+1e-12` in
/// the denominator makes two zero tensors `0`. The provider unit tests' shared parity metric
/// (sc-27381).
pub fn tensor_cosine(a: &Tensor, b: &Tensor) -> f64 {
    let flat = |t: &Tensor| {
        t.to_dtype(crate::candle_core::DType::F32)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .expect("tensor reads back as f32")
    };
    let (a, b) = (flat(a), flat(b));
    assert_eq!(a.len(), b.len(), "cosine over tensors of different sizes");
    let (mut dot, mut na, mut nb) = (0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(&b) {
        dot += (*x as f64) * (*y as f64);
        na += (*x as f64) * (*x as f64);
        nb += (*y as f64) * (*y as f64);
    }
    dot / (na.sqrt() * nb.sqrt() + 1e-12)
}

/// Pack explicit four-bit codes into MLX's least-significant-nibble-first u32 words.
pub fn pack_mlx_q4(codes: &[u8]) -> Vec<u32> {
    assert_eq!(codes.len() % 8, 0);
    assert!(
        codes.iter().all(|&code| code <= 0xF),
        "Q4 fixture codes must fit in a nibble"
    );
    codes
        .chunks_exact(8)
        .map(|codes| {
            codes
                .iter()
                .enumerate()
                .fold(0u32, |word, (i, &code)| word | ((code as u32) << (4 * i)))
        })
        .collect()
}

/// Build the canonical MLX Q4 test fixture used by the sibling Candle providers.
pub fn q4_packed(
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
) -> (Tensor, Tensor, Tensor, Vec<f32>) {
    q4_packed_with(
        out_dim,
        in_dim,
        group_size,
        |i| ((i * 7 + i / 13) % 16) as u8,
        |group| 0.0625 * (group as f32 + 1.0),
        |group| -0.5 - 0.25 * group as f32,
    )
}

/// Build an MLX Q4 packed triple and its exact affine grid while allowing a test to retain its
/// fixture-specific code, scale, and bias patterns.
pub fn q4_packed_with<C, S, B>(
    out_dim: usize,
    in_dim: usize,
    group_size: usize,
    code: C,
    scale: S,
    bias: B,
) -> (Tensor, Tensor, Tensor, Vec<f32>)
where
    C: Fn(usize) -> u8,
    S: Fn(usize) -> f32,
    B: Fn(usize) -> f32,
{
    assert_eq!(in_dim % group_size, 0);
    assert_eq!(in_dim % 8, 0);
    let codes: Vec<u8> = (0..out_dim * in_dim).map(code).collect();
    let groups_per_row = in_dim / group_size;
    let groups = out_dim * groups_per_row;
    let scales: Vec<f32> = (0..groups).map(scale).collect();
    let biases: Vec<f32> = (0..groups).map(bias).collect();
    let grid = (0..out_dim * in_dim)
        .map(|i| {
            let group = (i / in_dim) * groups_per_row + (i % in_dim) / group_size;
            scales[group] * codes[i] as f32 + biases[group]
        })
        .collect();
    let words = pack_mlx_q4(&codes);
    let dev = Device::Cpu;
    (
        Tensor::from_vec(words, (out_dim, in_dim / 8), &dev).unwrap(),
        Tensor::from_vec(scales, (out_dim, groups_per_row), &dev).unwrap(),
        Tensor::from_vec(biases, (out_dim, groups_per_row), &dev).unwrap(),
        grid,
    )
}

#[cfg(test)]
mod preview_harness_tests {
    use super::*;
    use crate::gen_core::PreviewFrame;

    fn frame(current: u32, width: u32, height: u32, fill: u8) -> PreviewFrame {
        PreviewFrame {
            current,
            total: 2,
            image: Image {
                width,
                height,
                pixels: (0..width * height * 3)
                    .map(|i| fill.wrapping_add(i as u8))
                    .collect(),
            },
        }
    }

    #[test]
    fn strip_sheet_places_each_frame_row_beside_the_last() {
        let (a, b) = (frame(1, 2, 2, 0), frame(2, 2, 2, 100));
        let (sheet, w, h) = preview_strip_sheet(&[a.clone(), b.clone()]);
        assert_eq!((w, h), (4, 2));
        for y in 0..2usize {
            assert_eq!(
                &sheet[y * 12..y * 12 + 6],
                &a.image.pixels[y * 6..y * 6 + 6]
            );
            assert_eq!(
                &sheet[y * 12 + 6..y * 12 + 12],
                &b.image.pixels[y * 6..y * 6 + 6]
            );
        }
    }

    #[test]
    fn metrics_and_resamplers_behave_at_their_edges() {
        assert_eq!(mean_abs_delta(&[0, 10, 255], &[5, 0, 250]), 20.0 / 3.0);
        assert_eq!(
            correlation(&[7, 7, 7], &[1, 2, 3]),
            0.0,
            "flat input is 0, not NaN"
        );
        assert!((correlation(&[1, 2, 3], &[2, 4, 6]) - 1.0).abs() < 1e-12);
        // A 2×1 → 1×1 box average is the integer mean; nearest takes the first sample.
        let px = [10u8, 20, 30, 20, 40, 60];
        assert_eq!(downsample_box_raw(&px, 2, 1, 1, 1), vec![15, 30, 45]);
        assert_eq!(downsample_nearest_raw(&px, 2, 1, 1, 1), vec![10, 20, 30]);
    }

    #[test]
    fn integer_knobs_fail_on_garbage_instead_of_running_the_default() {
        let name = "CANDLE_GEN_TESTKIT_ENV_U32_PROBE";
        {
            let _unset = EnvVarGuard::set(name, None);
            assert_eq!(env_u32(name, 7), 7);
        }
        {
            let _set = EnvVarGuard::set(name, Some("12"));
            assert_eq!(env_u32(name, 7), 12);
        }
        let _bad = EnvVarGuard::set(name, Some("1two"));
        assert!(std::panic::catch_unwind(|| env_u32(name, 7)).is_err());
    }
}

#[cfg(test)]
mod quant_fixture_tests {
    use super::q4_packed_with;

    #[test]
    fn q4_packed_with_keeps_packed_codes_and_affine_grid_in_sync() {
        let (weight, scales, biases, grid) =
            q4_packed_with(1, 8, 8, |i| i as u8, |_| 2.0, |_| -1.0);

        assert_eq!(
            weight.flatten_all().unwrap().to_vec1::<u32>().unwrap(),
            [0x7654_3210]
        );
        assert_eq!(
            scales.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [2.0]
        );
        assert_eq!(
            biases.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            [-1.0]
        );
        assert_eq!(grid, [-1.0, 1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0]);
    }

    #[test]
    #[should_panic(expected = "Q4 fixture codes must fit in a nibble")]
    fn q4_packed_with_rejects_codes_above_four_bits() {
        let _ = q4_packed_with(1, 8, 8, |_| 0x10, |_| 1.0, |_| 0.0);
    }
}

// ---------------------------------------------------------------------------------------------------
// GPU peak-VRAM sampler (device-level `nvidia-smi memory.used`) — used by the video-VAE decode sweeps
// ---------------------------------------------------------------------------------------------------

pub use gpu_peak::{probe_gpu, used_mib, PeakSampler};
pub use vram_probe::{StableIdleConfig, VramProbe, VramReport};

/// The driver memory-pool probe moved to [`crate::cuda_mempool`] in SC-15792 so it is compiled and
/// linted by the CUDA lane (which enables `cuda` but not `testkit`) and so the rung-4 harnesses have
/// one implementation to share instead of a fork. Re-exported here unchanged for the provider
/// real-weight tests that already import it from `testkit`.
///
/// New code should reach for [`crate::cuda_mempool::MemPool`], which also exposes the RESERVED
/// counters an admission gate actually reads, the release threshold, and a non-default pool handle.
#[cfg(feature = "cuda")]
pub use crate::cuda_mempool::{cuda_mempool_used_high_bytes, reset_cuda_mempool_high_water};

mod vram_probe {
    //! sc-9094 — the per-tier VRAM measuring harness (epic 9083's packed-load rollout). Wraps the
    //! device-level [`PeakSampler`] into the three phase quantities the manifest's per-variant
    //! `minMemoryGb` gate is derived from:
    //!
    //! * **load peak** — the transient high-water mark *during* model load (weights → device,
    //!   packed-repack, CPU-staging). For flux2-dev this is the headline: the dense CPU-stage path
    //!   peaked ~105 GB; the packed Q4 load lands the quantized footprint on-device directly.
    //! * **steady resident** — device VRAM after load settles, *before* denoise — the persistent
    //!   weight + component footprint a job holds for its whole lifetime.
    //! * **overall peak** — the max across the whole generate (load + denoise + VAE decode). This is
    //!   the number the card must physically hold; `minMemoryGb` = this + headroom.
    //!
    //! All three are **device-level** `nvidia-smi memory.used` deltas over a recorded `baseline`
    //! (WDDM reports per-process `used_memory` as `[N/A]`, and the card must fit the *whole* device's
    //! resident bytes anyway). The GPU need not be idle (owner rule: no job requires an idle GPU):
    //! other processes — a desktop's graphics, an app holding a loaded model — may be resident, as
    //! long as their residency is STABLE across the baseline window, so peak − baseline is this
    //! run's own footprint. A co-tenant that changes during the run is the caller's to detect (the
    //! memory catalog walker re-samples the card after each case and retries a moved baseline).
    //! The report prints the baseline so a non-zero pre-run residency is visible. The sampler is an in-process helper thread (part of the
    //! measurement, not a background job) polling every ~40 ms — fast enough to catch a multi-hundred-ms
    //! load/decode transient.
    //!
    //! Usage from a provider example (load and generate are separate phases, so their peaks separate):
    //! ```ignore
    //! let mut probe = VramProbe::start_rendered(); // records the rendered GPU's idle baseline
    //! let load = probe.phase();                     // sample across load
    //! let gen = provider_registry.load(id, &spec)?; //   ... weights → device ...
    //! probe.end_load(load);                         // load peak recorded; steady sampled now
    //! let run = probe.phase();                      // sample across generate
    //! let out = gen.generate(&req, &mut cb)?;       //   ... denoise + decode ...
    //! probe.end_gen(run);                           // overall peak recorded
    //! println!("{}", probe.report());               // load-peak / steady / overall-peak (GB)
    //! ```

    use super::gpu_peak::{probe_gpu, used_mib, PeakSampler};
    use std::process::Command;
    use std::time::Duration;

    /// MiB → GB (10⁹ bytes — the manifest's `minMemoryGb` is base-10 GB, matching the MLX footprint
    /// numbers). `1 MiB = 2²⁰ bytes`.
    fn mib_to_gb(mib: u64) -> f64 {
        (mib as f64) * (1024.0 * 1024.0) / 1.0e9
    }

    /// The three phase quantities (GB) plus the idle baseline they were measured over.
    #[derive(Clone, Copy, Debug)]
    pub struct VramReport {
        /// Device VRAM already resident before the run (GB) — should be ~0 on an idle GPU.
        pub baseline_gb: f64,
        /// Transient high-water mark during load, over baseline (GB).
        pub load_peak_gb: f64,
        /// Resident VRAM after load settles, before denoise, over baseline (GB).
        pub steady_gb: f64,
        /// Max over the whole generate (load + denoise + decode), over baseline (GB).
        pub peak_gb: f64,
    }

    impl std::fmt::Display for VramReport {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(
                f,
                "load-peak {:.1} GB | steady {:.1} GB | overall-peak {:.1} GB (baseline {:.1} GB)",
                self.load_peak_gb, self.steady_gb, self.peak_gb, self.baseline_gb
            )
        }
    }

    impl VramReport {
        /// Fail rather than publish a peak sampled from an unreadable GPU. Returns `self` so a
        /// harness can validate and then print/use the same report value. `_max_baseline_gb` is kept
        /// for existing callers and no longer refuses: a resident co-tenant is not contamination
        /// (the baseline's stability is what makes the delta this run's own).
        pub fn assert_trustworthy(self, _max_baseline_gb: f64) -> Self {
            assert!(
                self.peak_gb > 0.0,
                "probe reported a 0.0 GB peak; nvidia-smi is unavailable or the query failed"
            );
            self
        }
    }

    /// A phase-scoped [`PeakSampler`] the caller starts around a load or generate call and hands back
    /// to the matching `end_*` to fold its peak into the report.
    pub struct Phase(PeakSampler);

    /// The per-run VRAM probe. [`start`](Self::start) records the idle baseline; each phase is bracketed
    /// by [`phase`](Self::phase) → the work → `end_load` / `end_gen`.
    pub struct VramProbe {
        gpu: usize,
        baseline_mib: u64,
        load_peak_mib: u64,
        steady_mib: u64,
        overall_peak_mib: u64,
    }

    /// Baseline-window configuration: `sample_count` readings `sample_interval_ms` apart must agree
    /// within `max_drift_mib` before the lowest becomes the delta baseline. `max_baseline_gb` is kept
    /// for existing callers and is only recorded: no baseline size or co-tenant process refuses.
    #[derive(Clone, Copy, Debug)]
    pub struct StableIdleConfig {
        pub max_baseline_gb: f64,
        pub sample_count: usize,
        pub max_drift_mib: u64,
        pub sample_interval_ms: u64,
    }

    impl StableIdleConfig {
        pub const fn new(
            max_baseline_gb: f64,
            sample_count: usize,
            max_drift_mib: u64,
            sample_interval_ms: u64,
        ) -> Self {
            Self {
                max_baseline_gb,
                sample_count,
                max_drift_mib,
                sample_interval_ms,
            }
        }
    }

    fn pure_compute_pids(pmon: &str, expected_gpu: usize) -> Result<Vec<u32>, String> {
        let mut pids = Vec::new();
        for line in pmon.lines().map(str::trim) {
            if line.is_empty()
                || line.starts_with('#')
                || line.eq_ignore_ascii_case("No running processes found")
            {
                continue;
            }
            let fields = line.split_whitespace().collect::<Vec<_>>();
            if fields.len() < 3 {
                return Err(format!("malformed nvidia-smi pmon row: {line}"));
            }
            let gpu = fields[0]
                .parse::<usize>()
                .map_err(|_| format!("malformed GPU ordinal in nvidia-smi pmon row: {line}"))?;
            if gpu != expected_gpu {
                return Err(format!(
                    "nvidia-smi pmon returned physical GPU {gpu}, expected {expected_gpu}; refusing cross-device evidence"
                ));
            }
            // An empty card prints one row of dashes (`0  -  -  -  -  -`): no process, nothing
            // to record. Only an all-dash row counts; a dash PID next to real metrics is malformed.
            if fields[1..].iter().all(|field| *field == "-") {
                continue;
            }
            let pid = fields[1]
                .parse::<u32>()
                .map_err(|_| format!("malformed PID in nvidia-smi pmon row: {line}"))?;
            match fields[2] {
                "C" => pids.push(pid),
                // WDDM desktop processes are reported as C+G even with zero SM/memory activity.
                // Their fixed device-level residency is handled by the stable baseline below.
                "C+G" | "G" => {}
                kind => {
                    return Err(format!(
                        "unknown process type {kind:?} in nvidia-smi pmon row: {line}"
                    ));
                }
            }
        }
        Ok(pids)
    }

    /// Window samples of the default baseline proof [`VramProbe::start`] and
    /// [`VramProbe::assert_idle`] use: (count, max drift MiB, interval ms).
    const DEFAULT_STABLE_WINDOW: (usize, u64, u64) = (5, 64, 200);
    /// How long [`VramProbe::start`] waits for a co-tenant to hold still before it refuses.
    const STABLE_BASELINE_WAIT: Duration = Duration::from_secs(600);

    fn validated_stable_baseline(samples: &[u64], config: StableIdleConfig) -> Result<u64, String> {
        if config.sample_count < 2 || samples.len() != config.sample_count {
            return Err(format!(
                "stable idle evidence needs exactly {} samples (at least 2), got {}",
                config.sample_count,
                samples.len()
            ));
        }
        let min = *samples.iter().min().expect("non-empty sample set");
        let max = *samples.iter().max().expect("non-empty sample set");
        if max.saturating_sub(min) > config.max_drift_mib {
            return Err(format!(
                "baseline drifted from {min} MiB to {max} MiB (allowed {} MiB); a co-tenant is \
                 changing the card, so the peak would be contaminated",
                config.max_drift_mib
            ));
        }
        // Subtract the lowest stable sample so the reported delta cannot be understated by a small
        // downward fluctuation between the baseline window and the measured phase.
        Ok(min)
    }

    impl VramProbe {
        /// Record the idle baseline on the physical GPU that Candle's logical `cuda:0` renders on.
        /// This derives the ordinal from `CUDA_VISIBLE_DEVICES` via [`probe_gpu`] so a multi-GPU run
        /// cannot silently render on one card while sampling another (sc-12107).
        pub fn start_rendered() -> Self {
            Self::start(probe_gpu())
        }

        /// Record the idle device baseline (used MiB) for GPU ordinal `gpu`.
        ///
        /// A failed query is fatal: treating it as a zero baseline would turn the absence of a
        /// measurement into a plausible low peak that could understate a manifest requirement.
        pub fn start(gpu: usize) -> Self {
            // The baseline is the lowest sample of a STABLE window, retried (and logged at most once a
            // minute) while a co-tenant is changing the card, so every probe -- including callers that
            // only check `assert_trustworthy` -- subtracts a baseline that held still.
            let (count, drift, interval) = DEFAULT_STABLE_WINDOW;
            let config = StableIdleConfig::new(0.0, count, drift, interval);
            let started = std::time::Instant::now();
            let mut logged: Option<std::time::Instant> = None;
            let baseline = loop {
                let mut samples = Vec::with_capacity(count);
                for index in 0..count {
                    if index > 0 {
                        std::thread::sleep(Duration::from_millis(interval));
                    }
                    samples.push(used_mib(gpu).unwrap_or_else(|| {
                        panic!(
                            "cannot read VRAM for physical GPU {gpu} with nvidia-smi; refusing to record an untrustworthy peak"
                        )
                    }));
                }
                match validated_stable_baseline(&samples, config) {
                    Ok(baseline) => break baseline,
                    Err(reason) if started.elapsed() < STABLE_BASELINE_WAIT => {
                        if logged.is_none_or(|at| at.elapsed() >= Duration::from_secs(60)) {
                            logged = Some(std::time::Instant::now());
                            eprintln!(
                                "[[CUDA_BASELINE_WAIT]] gpu={gpu} waited={}s reason={reason}",
                                started.elapsed().as_secs()
                            );
                        }
                    }
                    Err(reason) => panic!(
                        "no stable baseline on physical GPU {gpu} within {}s: {reason}",
                        STABLE_BASELINE_WAIT.as_secs()
                    ),
                }
            };
            Self {
                gpu,
                baseline_mib: baseline,
                load_peak_mib: baseline,
                steady_mib: baseline,
                overall_peak_mib: baseline,
            }
        }

        /// Prove a STABLE baseline with the default window (5 samples, 200 ms apart, <= 64 MiB
        /// drift) and use its lowest sample. The GPU need not be idle: `max_baseline_gb` is kept for
        /// existing callers and only recorded. Returns `self` so callers can keep the baseline.
        pub fn assert_idle(self, max_baseline_gb: f64) -> Self {
            let (samples, drift, interval) = DEFAULT_STABLE_WINDOW;
            self.assert_stable_idle(StableIdleConfig::new(
                max_baseline_gb,
                samples,
                drift,
                interval,
            ))
        }

        /// Prove a stable WDDM baseline with repeated samples and process evidence, then use the
        /// lowest stable sample as the delta baseline. Resident co-tenants (graphics, `C+G`, or a
        /// pure-compute process such as an app holding a loaded model) are recorded, never refused;
        /// only a moving baseline refuses, because then peak − baseline is not this run's own.
        pub fn assert_stable_idle(mut self, config: StableIdleConfig) -> Self {
            let mut samples = Vec::with_capacity(config.sample_count.max(1));
            samples.push(self.baseline_mib);
            for _ in 1..config.sample_count {
                std::thread::sleep(Duration::from_millis(config.sample_interval_ms));
                samples.push(used_mib(self.gpu).unwrap_or_else(|| {
                    panic!(
                        "cannot read repeated VRAM baseline for physical GPU {} with nvidia-smi",
                        self.gpu
                    )
                }));
            }

            let gpu = self.gpu.to_string();
            let nvidia_smi = crate::gpu::resolve_nvidia_smi().unwrap_or_else(|| {
                panic!(
                    "cannot resolve a trusted nvidia-smi executable for stable-idle process evidence"
                )
            });
            let output = Command::new(nvidia_smi)
                .args(["pmon", "-i", &gpu, "-c", "1", "-s", "um"])
                .output()
                .unwrap_or_else(|error| panic!("cannot run nvidia-smi pmon: {error}"));
            assert!(
                output.status.success(),
                "nvidia-smi pmon failed: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let pmon = String::from_utf8(output.stdout)
                .expect("nvidia-smi pmon output must be valid UTF-8");
            let compute = pure_compute_pids(&pmon, self.gpu)
                .unwrap_or_else(|error| panic!("untrustworthy GPU process evidence: {error}"));
            let baseline = validated_stable_baseline(&samples, config)
                .unwrap_or_else(|error| panic!("untrustworthy stable baseline: {error}"));
            eprintln!(
                "[[CUDA_STABLE_IDLE]] gpu={} samplesMiB={samples:?} maxDriftMiB={} maxBaselineGb={:.1} pureComputePids={compute:?} (co-tenants recorded, not refused)",
                self.gpu, config.max_drift_mib, config.max_baseline_gb
            );
            self.baseline_mib = baseline;
            self.load_peak_mib = baseline;
            self.steady_mib = baseline;
            self.overall_peak_mib = baseline;
            self
        }

        /// Begin sampling a phase (load or generate). Keep the returned [`Phase`] alive across the work
        /// and pass it to the matching `end_*`.
        pub fn phase(&self) -> Phase {
            Phase(PeakSampler::start(self.gpu))
        }

        /// Close an arbitrary observed sub-phase and return its device peak over this probe's idle
        /// baseline. Provider measurement harnesses use this to split a generate call into physical
        /// text/denoise/decode residency phases while the ordinary load/generate report continues to
        /// sample the whole call.
        pub fn end_observed(&self, phase: Phase) -> f64 {
            mib_to_gb(phase.0.stop().saturating_sub(self.baseline_mib))
        }

        /// Close the **load** phase: fold its peak into `load_peak`, and sample the settled resident
        /// (`steady`) right now (load done, denoise not started). Also seeds the overall peak.
        pub fn end_load(&mut self, phase: Phase) {
            let load_peak = phase.0.stop();
            self.load_peak_mib = self.load_peak_mib.max(load_peak);
            self.overall_peak_mib = self.overall_peak_mib.max(load_peak);
            // Steady = the instantaneous resident after load, before any denoise allocation.
            if let Some(m) = used_mib(self.gpu) {
                self.steady_mib = m;
                self.overall_peak_mib = self.overall_peak_mib.max(m);
            }
        }

        /// Close the **generate** phase: fold its peak into the overall peak.
        pub fn end_gen(&mut self, phase: Phase) {
            let gen_peak = phase.0.stop();
            self.overall_peak_mib = self.overall_peak_mib.max(gen_peak);
        }

        /// The three phase quantities in GB, over the idle baseline (clamped at 0 — a slightly-lower
        /// late sample must not read as negative usage).
        pub fn report(&self) -> VramReport {
            let over = |m: u64| mib_to_gb(m.saturating_sub(self.baseline_mib));
            VramReport {
                baseline_gb: mib_to_gb(self.baseline_mib),
                load_peak_gb: over(self.load_peak_mib),
                steady_gb: over(self.steady_mib),
                peak_gb: over(self.overall_peak_mib),
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn mib_to_gb_is_base10_gb() {
            // 1024 MiB = 2³⁰ bytes ≈ 1.0737 GB (base-10).
            assert!((mib_to_gb(1024) - 1.0737).abs() < 1e-3);
        }

        #[test]
        fn report_is_delta_over_baseline_and_nonnegative() {
            // A probe with a synthetic baseline: deltas subtract it, and a below-baseline sample
            // clamps to 0 rather than going negative.
            let mut p = VramProbe {
                gpu: 0,
                baseline_mib: 1000,
                load_peak_mib: 5000,
                steady_mib: 3000,
                overall_peak_mib: 6000,
            };
            let r = p.report();
            assert!((r.load_peak_gb - mib_to_gb(4000)).abs() < 1e-6);
            assert!((r.steady_gb - mib_to_gb(2000)).abs() < 1e-6);
            assert!((r.peak_gb - mib_to_gb(5000)).abs() < 1e-6);
            // A late sample below baseline must not underflow.
            p.steady_mib = 500;
            assert_eq!(p.report().steady_gb, 0.0);
        }

        #[test]
        fn trustworthy_report_rejects_only_an_unreadable_peak_never_a_resident_co_tenant() {
            let good = VramReport {
                baseline_gb: 0.2,
                load_peak_gb: 2.0,
                steady_gb: 1.5,
                peak_gb: 3.0,
            };
            assert_eq!(good.assert_trustworthy(1.0).peak_gb, 3.0);

            // A desktop app holding a 30 GB model: the delta above it is still this run's.
            let shared = VramReport {
                baseline_gb: 30.0,
                ..good
            };
            assert_eq!(shared.assert_trustworthy(1.0).peak_gb, 3.0);

            let unreadable = VramReport {
                peak_gb: 0.0,
                ..good
            };
            assert!(std::panic::catch_unwind(|| unreadable.assert_trustworthy(1.0)).is_err());
        }

        #[test]
        fn stable_baseline_admits_any_size_or_co_tenant_and_rejects_only_drift() {
            let config = StableIdleConfig::new(2.0, 4, 64, 0);
            assert_eq!(
                validated_stable_baseline(&[1_552, 1_552, 1_553, 1_552], config).unwrap(),
                1_552
            );
            // A resident 30 GiB model far above the old 2 GB ceiling: stable, so admitted.
            assert_eq!(
                validated_stable_baseline(&[31_000, 31_010, 31_000, 31_005], config).unwrap(),
                31_000
            );
            assert!(
                validated_stable_baseline(&[1_552, 1_552, 1_700, 1_552], config)
                    .unwrap_err()
                    .contains("drifted")
            );
            assert!(validated_stable_baseline(&[1_552; 3], config)
                .unwrap_err()
                .contains("exactly 4 samples"));
        }

        #[test]
        fn pmon_process_evidence_lists_compute_and_rejects_wrong_gpu_and_unknown_rows() {
            let wddm = "# gpu pid type sm mem\n1 3732 C+G - -\n1 6032 G - -\n";
            assert!(pure_compute_pids(wddm, 1).unwrap().is_empty());
            // An empty headless/TCC card prints one dash row: no process, not malformed.
            assert!(pure_compute_pids(
                "# gpu pid type sm mem\n    0      -     -     -     -\n",
                0
            )
            .unwrap()
            .is_empty());
            assert_eq!(pure_compute_pids("1 420 C 0 0\n", 1).unwrap(), vec![420]);
            assert!(pure_compute_pids("0 420 C 0 0\n", 1)
                .unwrap_err()
                .contains("expected 1"));
            assert!(pure_compute_pids("1 420 ? 0 0\n", 1)
                .unwrap_err()
                .contains("unknown process type"));
            // The full-width empty row from scripts/tests/test_yue2_empty_gpu0.py::PMON_EMPTY.
            let pmon_empty = "# gpu         pid   type     sm    mem    enc    dec    jpg    ofa     fb   ccpm    command\n\
                              # Idx           #    C/G      %      %      %      %      %      %     MB     MB    name\n    \
                              0          -     -      -      -      -      -      -      -      -      -    -\n";
            assert!(pure_compute_pids(pmon_empty, 0).unwrap().is_empty());
            assert!(pure_compute_pids("0 - - 12 3 - - - - - - -\n", 0)
                .unwrap_err()
                .contains("malformed PID"));
            assert!(pure_compute_pids("garbage\n", 1)
                .unwrap_err()
                .contains("malformed"));
        }
    }
}

mod gpu_peak {
    //! sc-7148 — shared `nvidia-smi` peak-VRAM sampler for the video-VAE decode sweeps. Polls
    //! device-level `memory.used` in a background thread and tracks the max while a decode runs.
    //!
    //! Device-level (not per-process) is deliberate: Windows WDDM reports per-process `used_memory` as
    //! `[N/A]`, and the budgeted decode's safe ceiling is *total* VRAM × 0.85, so the honest "did it
    //! fit" quantity is the whole device's used bytes during the decode. Run the sweep on an
    //! otherwise-idle GPU (the harness prints the pre-decode `baseline` so you can confirm nothing else
    //! was resident).

    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::Arc;
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    /// nvidia-smi poll cadence. ~40 ms is well under a multi-second VAE decode (so the peak is
    /// captured) while keeping the subprocess-spawn overhead negligible.
    const POLL: Duration = Duration::from_millis(40);

    fn is_gpu_uuid(value: &str) -> bool {
        let Some(uuid) = value.strip_prefix("GPU-") else {
            return false;
        };
        uuid.len() == 36
            && uuid.bytes().enumerate().all(|(index, byte)| {
                if [8, 13, 18, 23].contains(&index) {
                    byte == b'-'
                } else {
                    byte.is_ascii_hexdigit()
                }
            })
    }

    fn parse_probe_gpu(
        raw: Option<&str>,
        metadata: impl FnOnce() -> Option<String>,
    ) -> Result<usize, String> {
        let Some(raw) = raw else {
            return Ok(0);
        };
        let entries: Vec<_> = raw.split(',').map(str::trim).collect();
        if entries.iter().any(|entry| {
            entry.is_empty()
                || !(entry.bytes().all(|byte| byte.is_ascii_digit())
                    && entry.parse::<usize>().is_ok()
                    || is_gpu_uuid(entry))
        }) {
            return Err(format!(
                "CUDA_VISIBLE_DEVICES={raw:?} contains an invalid GPU selector"
            ));
        }
        let first = entries[0];
        if let Ok(ordinal) = first.parse::<usize>() {
            return Ok(ordinal);
        }
        // nvidia-smi ignores CUDA visibility. The reported physical index, never row position,
        // establishes identity. Missing/ambiguous metadata must not fall back to GPU zero.
        let rows = metadata().ok_or("cannot query physical GPU UUID/index metadata")?;
        let mut found = None;
        let mut indices = std::collections::HashSet::new();
        let mut uuids = std::collections::HashSet::new();
        for row in rows.lines().filter(|row| !row.trim().is_empty()) {
            let fields: Vec<_> = row.split(',').map(str::trim).collect();
            if fields.len() != 2 || !is_gpu_uuid(fields[1]) {
                return Err("malformed physical GPU UUID/index metadata".into());
            }
            let index = fields[0]
                .parse::<usize>()
                .map_err(|_| "invalid physical GPU ordinal in UUID metadata")?;
            if !indices.insert(index) || !uuids.insert(fields[1]) {
                return Err("ambiguous physical GPU UUID/index metadata".into());
            }
            if fields[1] == first {
                found = Some(index);
            }
        }
        found
            .ok_or_else(|| format!("visible GPU UUID {first} is absent from physical GPU metadata"))
    }

    /// Physical GPU ordinal sampled by `nvidia-smi` for Candle's rendered `cuda:0`.
    ///
    /// `CUDA_VISIBLE_DEVICES` remaps Candle's logical device indices but is ignored by `nvidia-smi`.
    /// Numeric visibility retains its physical mapping; full UUID visibility is verified against
    /// trusted nvidia-smi physical metadata. Unset defaults to GPU 0. Empty, malformed, MIG,
    /// missing or ambiguous UUID selectors panic instead of silently sampling the wrong card.
    pub fn probe_gpu() -> usize {
        let raw = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        parse_probe_gpu(raw.as_deref(), || {
            crate::gpu::query_gpu_field("index,uuid", None)
        })
        .unwrap_or_else(|message| panic!("{message}"))
    }

    /// Device-level used VRAM (MiB) for GPU ordinal `gpu` via `nvidia-smi`, or `None` if the query
    /// fails.
    pub fn used_mib(gpu: usize) -> Option<u64> {
        crate::gpu::query_gpu_field("memory.used", Some(gpu))?
            .lines()
            .next()?
            .trim()
            .parse::<u64>()
            .ok()
    }

    /// Background sampler: from [`PeakSampler::start`] until [`PeakSampler::stop`], polls
    /// `used_mib(gpu)` every [`POLL`] and keeps the running max (MiB).
    pub struct PeakSampler {
        stop: Arc<AtomicBool>,
        peak: Arc<AtomicU64>,
        handle: Option<JoinHandle<()>>,
    }

    impl PeakSampler {
        /// Start sampling the physical GPU that Candle's logical `cuda:0` renders on. Prefer this for
        /// generation harnesses; explicit [`start`](Self::start) remains for sweep tools with their own
        /// GPU-selection environment variables.
        pub fn start_rendered() -> Self {
            Self::start(probe_gpu())
        }

        pub fn start(gpu: usize) -> Self {
            let stop = Arc::new(AtomicBool::new(false));
            let peak = Arc::new(AtomicU64::new(0));
            let (s, p) = (stop.clone(), peak.clone());
            let handle = thread::spawn(move || {
                while !s.load(Ordering::Relaxed) {
                    if let Some(m) = used_mib(gpu) {
                        p.fetch_max(m, Ordering::Relaxed);
                    }
                    thread::sleep(POLL);
                }
                // One last sample after the stop signal — the true peak may land in the final window.
                if let Some(m) = used_mib(gpu) {
                    p.fetch_max(m, Ordering::Relaxed);
                }
            });
            Self {
                stop,
                peak,
                handle: Some(handle),
            }
        }

        /// Signal the sampler thread to stop, join it, and return the peak used VRAM (MiB).
        pub fn stop(mut self) -> u64 {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
            self.peak.load(Ordering::Relaxed)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::parse_probe_gpu;

        #[test]
        fn probe_gpu_defaults_to_zero_when_visibility_is_unset() {
            assert_eq!(
                parse_probe_gpu(None, || panic!("must not query metadata")),
                Ok(0)
            );
        }

        #[test]
        fn probe_gpu_uses_the_first_visible_physical_ordinal() {
            assert_eq!(parse_probe_gpu(Some(" 1,0 "), || None), Ok(1));
            assert_eq!(parse_probe_gpu(Some("7"), || None), Ok(7));
        }

        #[test]
        fn probe_gpu_rejects_empty_short_uuid_mig_and_junk_without_guessing() {
            for raw in [
                "",
                " ,1",
                "GPU-a1b2",
                "MIG-GPU-a/b/c",
                "wat",
                "1,",
                "1,wat",
                "-1",
            ] {
                assert!(
                    parse_probe_gpu(Some(raw), || None).is_err(),
                    "{raw:?} must fail"
                );
            }
        }

        #[test]
        fn uuid_visibility_resolves_exact_physical_gpu_one_without_compute() {
            let uuid = "GPU-e4b79931-7be6-f216-460a-f5405cfafffe";
            // Reverse rows deliberately: row position is not a physical ordinal.
            let rows = format!("1, {uuid}\n0, GPU-00000000-0000-0000-0000-000000000000\n");
            assert_eq!(parse_probe_gpu(Some(uuid), || Some(rows.clone())), Ok(1));
            assert_eq!(
                parse_probe_gpu(Some(&format!("{uuid},0")), || Some(rows.clone())),
                Ok(1)
            );
            assert!(parse_probe_gpu(Some(uuid), || None).is_err());
            assert!(parse_probe_gpu(Some(uuid), || Some(
                "0, GPU-00000000-0000-0000-0000-000000000000".into()
            ))
            .is_err());
            assert!(parse_probe_gpu(Some(uuid), || Some(format!("{rows}1, {uuid}\n"))).is_err());
            assert!(parse_probe_gpu(Some(uuid), || Some(format!("wat, {uuid}"))).is_err());
            assert!(parse_probe_gpu(Some(&format!("{uuid},wat")), || Some(rows)).is_err());
        }

        #[test]
        fn sampler_has_no_bare_nvidia_smi_spawn() {
            let source = include_str!("testkit.rs");
            let bare_spawn = ["Command", "::new(\"", "nvidia-smi", "\")"].concat();
            assert!(!source.contains(&bare_spawn));
        }
    }
}

#[cfg(test)]
mod semantic_variant_tests {
    use super::*;

    fn t(v: &[f32]) -> Tensor {
        Tensor::new(v, &Device::Cpu).unwrap()
    }

    /// The named variants differ exactly where their names say: cast placement, device vs host
    /// reduction, and the denominator guard (sc-27323). Pure arithmetic on tiny CPU tensors.
    #[test]
    fn tensor_variants_pin_cast_reduction_and_guard() {
        let a = t(&[1.0, 0.0, 0.0, 1.0]).reshape((2, 2)).unwrap();
        let c = t(&[0.0, 1.0, 1.0, 0.0]).reshape((2, 2)).unwrap();
        assert_eq!(tensor_f32_vec(&a), vec![1.0, 0.0, 0.0, 1.0]);
        // |v|·|v| = 25 exactly, so each guard's effect is exact.
        let v = t(&[3.0, 4.0]);
        assert_eq!(tensor_cosine_device_sums(&v, &v, Denom::Exact), 1.0);
        assert_eq!(tensor_cosine_device_sums(&a, &c, Denom::Exact), 0.0);
        assert_eq!(tensor_cosine_device_sums(&v, &v, Denom::FloorAt(50.0)), 0.5);
        assert_eq!(tensor_cosine_f32_sums(&v, &v, Denom::PlusEps(25.0)), 0.5);

        // bf16 cast placement: 256 − 1.5 = 254.5 needs 9 significant bits, so a bf16 difference
        // rounds it (ties-to-even) to 254 while the f32-first difference keeps 254.5.
        let x = t(&[256.0]).to_dtype(DType::BF16).unwrap();
        let y = t(&[1.5]).to_dtype(DType::BF16).unwrap();
        let native = (&x - &y).unwrap().to_dtype(DType::F32).unwrap();
        assert_eq!(tensor_max_abs(&native), 254.0);
        assert_eq!(tensor_max_abs_diff_f32(&x, &y), 254.5);
        assert_eq!(tensor_max_abs_diff_host(&x, &y), 254.5);

        assert_eq!(tensor_max_abs(&t(&[-3.0, 2.0])), 3.0);
        assert_eq!(tensor_max_abs_host(&t(&[f32::NAN, -3.0])), 3.0);

        let want = t(&[2.0, -4.0]);
        let got = t(&[2.5, -4.0]);
        assert_eq!(tensor_peak_rel(&got, &want, None), 0.125);
        assert_eq!(tensor_peak_rel(&got, &want, Some(8.0)), 0.0625);
        assert_eq!(tensor_peak_rel_host(&got, &want, Some(1e-12)), 0.125);
        assert_eq!(tensor_peak_rel_host_f64(&got, &want, Some(1e-12)), 0.125);
        let zero = t(&[0.0, 0.0]);
        assert_eq!(tensor_peak_rel_or_abs(&got, &zero), 4.0);
        assert_eq!(tensor_peak_rel_or_abs(&got, &want), 0.125);

        assert_eq!(tensor_iou(&a, &a), 1.0);
        assert_eq!(tensor_iou(&a, &c), 0.0);
        assert_eq!(tensor_iou(&zero, &zero), 1.0);
    }

    #[test]
    fn save_rgb8_png_in_writes_under_the_directory() {
        let dir = tempfile::tempdir().unwrap();
        let path = save_rgb8_png_in(dir.path(), "x.png", &[1, 2, 3], 1, 1);
        assert_eq!(path, dir.path().join("x.png"));
        assert_eq!(
            image::open(&path).unwrap().to_rgb8().get_pixel(0, 0).0,
            [1, 2, 3]
        );
    }
}

/// Capture only execution policy metadata for portable provider-boundary tests.
/// This injects fixture facts and never allocates tensors or runs a sampler/model.
pub fn execution_policy(body: impl FnOnce()) -> crate::gen_core::generator::ExecutionIdentity {
    use crate::gen_core::{Capabilities, Modality, ModelDescriptor};
    let descriptor = ModelDescriptor {
        id: "policy-fixture",
        family: "fixture",
        backend: "candle",
        modality: Modality::Image,
        encoder_contract: None,
        denoiser_output_latent_space: None,
        control_kinds: None,
        required_components: &[],
        capabilities: Capabilities::default(),
    };
    let attempt = crate::execution::Attempt::begin();
    body();
    crate::execution::draw("fixture", 1, 0);
    crate::execution::rng_scheme("fixture-metadata-v1");
    crate::execution::schedule("fixture", &[1.0, 0.0], "fixture");
    crate::execution::runtime(&Device::Cpu, DType::F32);
    attempt.finish_image(
        &descriptor,
        &crate::gen_core::GenerationOutput::Images(vec![Image {
            width: 1,
            height: 1,
            pixels: vec![0; 3],
        }]),
    )
}
