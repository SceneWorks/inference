//! SW-6062 AT2: the SceneWorks half of the RefMod file exchange with the frozen upstream
//! implementation (`Luisacaotica/ComfyUI-MiniMaxH3Mod@d0aea342`, `core.py`).
//!
//! Both tests are `#[ignore]`d phases of `scripts/ci/refmod_upstream_exchange.py`, run by the
//! CPU-only `refmod-upstream-exchange` job over one work directory (`REFMOD_EXCHANGE_DIR`). No
//! model runs here: this is file I/O through the same `RefModArtifact` reader and writer every
//! SceneWorks import and export goes through.
//!
//! * [`refmod_exchange_writes_sceneworks_exports`] writes `sceneworks_export/`: the writer's files
//!   over image/video, encode/training, f16/bf16/f32, provenance kept and stripped (`*_strip`),
//!   plus every real artifact in `REFMOD_EXCHANGE_SCENEWORKS_INPUT` (optional — the extracted
//!   RefMods of the real-weight lanes or the app campaign's exports) re-written both ways.
//! * [`refmod_exchange_reads_upstream_files`] reads what upstream wrote: its re-save of every
//!   export (bit-exact latent, equal metadata apart from the provenance upstream drops), the files
//!   upstream made itself, the legacy fixtures and the pinned community files, and re-exports each
//!   readable one to `sceneworks_reexport/` for upstream to read back. Writes
//!   `sceneworks_import_report.json`; the Python `compare` phase holds the verdicts against their
//!   declared expectations.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::numeric::{round_bf16, round_f16};
use gen_core::refmod::{
    RefModArtifact, RefModExtractionRecord, RefModKind, RefModLatentTensor, RefModMeta,
    RefModProvenance, RefModSourceDtype, RefModVaeIdentity, REFMOD_FORMAT_VERSION,
};
use serde_json::{json, Map, Value};

fn work() -> PathBuf {
    let dir = std::env::var("REFMOD_EXCHANGE_DIR")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .expect("REFMOD_EXCHANGE_DIR=<exchange work directory>");
    assert!(dir.is_dir(), "{} is not a directory", dir.display());
    dir
}

fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The `latent` payload bytes of a file this crate wrote (one tensor, payload after the header).
fn payload(bytes: &[u8]) -> &[u8] {
    let len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    &bytes[8 + len..]
}

fn latent(
    kind: RefModKind,
    h: usize,
    w: usize,
    dtype: RefModSourceDtype,
    seed: u32,
) -> RefModLatentTensor {
    let t = if kind == RefModKind::Image { 1 } else { 3 };
    let round: fn(f32) -> f32 = match dtype {
        RefModSourceDtype::F16 => round_f16,
        RefModSourceDtype::Bf16 => round_bf16,
        RefModSourceDtype::F32 => |x| x,
    };
    let data = (0..24 * t * h * w)
        .map(|i| round(((i as f32) * 0.0173 + seed as f32).sin() * 2.5))
        .collect();
    RefModLatentTensor::new([24, t, h, w], data, dtype).expect("latent")
}

fn provenance(backend: &str) -> RefModProvenance {
    RefModProvenance {
        source_fingerprints: vec!["a".repeat(64), "b".repeat(64)],
        recipe: Some(
            json!({"name": "exchange", "mode": "encode", "shortEdge": 1024, "maxTokens": 8192}),
        ),
        vae: Some(RefModVaeIdentity {
            repo: "MiniMaxAI/MiniMax-H3".into(),
            revision: "939557dc319dd91227e30195a763f272ba7f8765".into(),
        }),
        engine_revision: Some("sw6062-exchange".into()),
        backend: Some(backend.into()),
        extraction: Some(RefModExtractionRecord {
            latent_shape: vec![24, 1, 8, 6],
            tokens: 12,
            sources: 2,
            stacked_frames: 2,
            kept_frames: vec![0],
        }),
        extra: BTreeMap::new(),
    }
}

fn meta(
    name: &str,
    kind: RefModKind,
    latent: &RefModLatentTensor,
    mode: &str,
    keep: bool,
) -> RefModMeta {
    let mut extra = Map::new();
    if keep {
        // A key neither upstream nor this port models: SceneWorks preserves it, upstream drops it.
        extra.insert(
            "exchange_note".into(),
            json!("kept by SceneWorks, dropped by upstream"),
        );
    }
    RefModMeta {
        name: name.into(),
        kind,
        latent_h: latent.height(),
        latent_w: latent.width(),
        latent_t: latent.frames(),
        mode: mode.into(),
        source: if kind == RefModKind::Image {
            "image"
        } else {
            "video"
        }
        .into(),
        source_shape: format!("{}x{}x{}", latent.frames(), latent.height(), latent.width()),
        pool: if mode == "encode" {
            "full-res".into()
        } else {
            format!("{}x{}", latent.height(), latent.width())
        },
        optimize_steps: if mode == "training" { 500 } else { 0 },
        tags: vec!["sceneworks".into(), "exchange".into()],
        description: "a person with short dark hair — ünïcödé".into(),
        concept_type: if mode == "encode" {
            "identity"
        } else {
            "pose_motion"
        }
        .into(),
        format_version: Some(REFMOD_FORMAT_VERSION),
        provenance: keep.then(|| provenance("mlx")),
        extra,
    }
}

fn stripped(mut artifact: RefModArtifact) -> RefModArtifact {
    artifact.meta.provenance = None;
    artifact.meta.extra = Map::new();
    artifact
}

#[test]
#[ignore = "SW-6062: phase of scripts/ci/refmod_upstream_exchange.py (needs REFMOD_EXCHANGE_DIR)"]
fn refmod_exchange_writes_sceneworks_exports() {
    let out = work().join("sceneworks_export");
    std::fs::create_dir_all(&out).unwrap();
    let mut written = Vec::new();
    let mut put = |stem: String, artifact: &RefModArtifact| {
        let bytes = artifact.to_safetensors_bytes();
        std::fs::write(out.join(format!("{stem}.safetensors")), &bytes).unwrap();
        written.push(json!({"stem": stem, "tokens": artifact.token_count(),
                            "latent_sha256": sha256_hex(payload(&bytes))}));
    };
    let matrix = [
        (
            "sw_identity_image_encode_f16",
            RefModKind::Image,
            "encode",
            RefModSourceDtype::F16,
            8,
            6,
        ),
        (
            "sw_motion_video_training_f16",
            RefModKind::Video,
            "training",
            RefModSourceDtype::F16,
            4,
            4,
        ),
        (
            "sw_style_image_training_bf16",
            RefModKind::Image,
            "training",
            RefModSourceDtype::Bf16,
            4,
            6,
        ),
        (
            "sw_clip_video_encode_f32",
            RefModKind::Video,
            "encode",
            RefModSourceDtype::F32,
            6,
            4,
        ),
    ];
    for (i, (stem, kind, mode, dtype, h, w)) in matrix.into_iter().enumerate() {
        let tensor = latent(kind, h, w, dtype, i as u32 + 1);
        let keep =
            RefModArtifact::new(tensor.clone(), meta(stem, kind, &tensor, mode, true)).unwrap();
        put(format!("{stem}_keep"), &keep);
        put(format!("{stem}_strip"), &stripped(keep));
    }
    if let Some(input) = std::env::var("REFMOD_EXCHANGE_SCENEWORKS_INPUT")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
    {
        let mut files: Vec<PathBuf> = std::fs::read_dir(&input)
            .unwrap_or_else(|e| panic!("{}: {e}", input.display()))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        files.sort();
        assert!(
            !files.is_empty(),
            "{} holds no .safetensors",
            input.display()
        );
        for file in files {
            let artifact = RefModArtifact::read_path(&file)
                .unwrap_or_else(|e| panic!("{}: {e}", file.display()));
            let stem = file
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .replace(|c: char| !c.is_ascii_alphanumeric(), "_");
            put(format!("real_{stem}_keep"), &artifact);
            put(format!("real_{stem}_strip"), &stripped(artifact));
        }
    }
    std::fs::write(
        out.join("manifest.json"),
        serde_json::to_vec_pretty(&written).unwrap(),
    )
    .unwrap();
    println!("SW6062_EXCHANGE wrote {} SceneWorks exports", written.len());
}

/// The comparable view of a read artifact, as `scripts/ci/refmod_upstream_exchange.py` records it.
fn view(artifact: &RefModArtifact) -> Value {
    let bytes = artifact.to_safetensors_bytes();
    json!({
        "name": artifact.meta.name, "kind": artifact.meta.kind.as_str(),
        "latent_t": artifact.meta.latent_t, "latent_h": artifact.meta.latent_h,
        "latent_w": artifact.meta.latent_w, "mode": artifact.meta.mode,
        "concept_type": artifact.meta.concept_type, "description": artifact.meta.description,
        "tags": artifact.meta.tags, "tokens": artifact.token_count(),
        "dtype": format!("{:?}", artifact.latent.source_dtype()),
        "latent_sha256": sha256_hex(payload(&bytes)),
    })
}

fn read_one(path: &Path, reexport: &Path) -> Value {
    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
    match RefModArtifact::read_path(path) {
        Ok(artifact) => {
            std::fs::write(
                reexport.join(format!("{stem}.safetensors")),
                artifact.to_safetensors_bytes(),
            )
            .unwrap();
            json!({"stem": stem, "verdict": "load", "object": view(&artifact)})
        }
        Err(error) => json!({"stem": stem, "verdict": "refuse", "error": error.to_string()}),
    }
}

#[test]
#[ignore = "SW-6062: phase of scripts/ci/refmod_upstream_exchange.py (needs REFMOD_EXCHANGE_DIR)"]
fn refmod_exchange_reads_upstream_files() {
    let work = work();
    let reexport = work.join("sceneworks_reexport");
    std::fs::create_dir_all(&reexport).unwrap();

    // Direction 1 closes: upstream's re-save of every SceneWorks export reads back identically.
    let mut resaved = Vec::new();
    let mut exports: Vec<PathBuf> = std::fs::read_dir(work.join("sceneworks_export"))
        .expect("sceneworks_export/")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
        .collect();
    exports.sort();
    assert!(!exports.is_empty(), "no SceneWorks exports to compare");
    for export in exports {
        let stem = export.file_stem().unwrap().to_string_lossy().into_owned();
        let ours = RefModArtifact::read_path(&export).expect("our own export");
        let mut problems = Vec::new();
        match RefModArtifact::read_path(
            &work
                .join("upstream_resaved")
                .join(export.file_name().unwrap()),
        ) {
            Err(error) => problems.push(format!(
                "SceneWorks cannot read upstream's re-save: {error}"
            )),
            Ok(theirs) => {
                if theirs.latent.shape() != ours.latent.shape()
                    || theirs.latent.source_dtype() != ours.latent.source_dtype()
                    || theirs
                        .latent
                        .data()
                        .iter()
                        .zip(ours.latent.data())
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    problems.push("latent differs bit-wise".into());
                }
                // Upstream writes only its fourteen keys: the provenance and unknown keys go.
                let expected = stripped(ours.clone()).meta;
                if theirs.meta != expected {
                    problems.push(format!(
                        "metadata differs: {:?} vs {:?}",
                        theirs.meta, expected
                    ));
                }
            }
        }
        resaved.push(json!({"stem": stem, "ok": problems.is_empty(), "problems": problems}));
    }

    // Direction 2: what upstream made, the legacy fixtures and the community files.
    let mut files = Vec::new();
    for dir in ["upstream_made", "legacy", "community"] {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(work.join(dir))
            .unwrap_or_else(|e| panic!("{dir}/: {e}"))
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        for path in paths {
            let mut row = read_one(&path, &reexport);
            row["dir"] = json!(dir);
            files.push(row);
        }
    }
    let report = json!({"resaved": resaved, "files": files});
    std::fs::write(
        work.join("sceneworks_import_report.json"),
        serde_json::to_vec_pretty(&report).unwrap(),
    )
    .unwrap();
    println!(
        "SW6062_EXCHANGE read {} upstream re-saves and {} upstream files",
        resaved.len(),
        files.len()
    );
}
