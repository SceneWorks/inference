//! File identities from the authenticated official Hugging Face snapshot.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::runtime::ArtifactSeal;
use gen_core::safetensors_shards::snapshot_shard_roots;
use gen_core::{Error, LoadSpec, Result};

use super::{BF16_SOURCE_REPO, BF16_SOURCE_REVISION};

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PinnedSourceFile {
    pub path: &'static str,
    pub size: u64,
    pub sha256: &'static str,
}
/// Canonical dense input to the affine converter.
pub const CONVERSION_SOURCE_FILES: &[PinnedSourceFile] = &[
    PinnedSourceFile {
        path: "text_encoder/config.json",
        size: 1535,
        sha256: "24db0009fc4d7801f0d1698b489a8ac3a3f38de0330088fd18444ea274e6b756",
    },
    PinnedSourceFile {
        path: "text_encoder/model.safetensors",
        size: 16289676216,
        sha256: "25fbbf39d699700c285ea418f2d595429b4bd5274da8292331e906d9f23acbe4",
    },
    PinnedSourceFile {
        path: "transformer/config.json",
        size: 391,
        sha256: "ec2b29939ff55053e00c460fd966575230d39ebc109a8d37d3d4be2ee784f065",
    },
    PinnedSourceFile {
        path: "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        size: 9968337928,
        sha256: "22c7b8fcf6fd7c5dbf8241bdb6ff73ef7d0f98120f1e383678f1637fccc26902",
    },
    PinnedSourceFile {
        path: "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        size: 8595041952,
        sha256: "1b41f0da76c6f8cd1b017d922f250ee09fe8c7cecca96082542907aca2a93d0c",
    },
    PinnedSourceFile {
        path: "transformer/diffusion_pytorch_model.safetensors.index.json",
        size: 49143,
        sha256: "300a1ccd26837792d1fe95509c0c248b15c17bf8d988df8e0d8027614a045036",
    },
    PinnedSourceFile {
        path: "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL",
        size: 20598,
        sha256: "e964eeed3f8830082eb447afb4353a17969d3463da6c6cb8fad8737551957597",
    },
];

/// Unchanged runtime and agreement files sourced from the pinned gated snapshot.
pub const SHARED_SOURCE_FILES: &[PinnedSourceFile] = &[
    PinnedSourceFile {
        path: "scheduler/scheduler_config.json",
        size: 487,
        sha256: "d7e7bcf1c640297a8e0126cdd0358365c3150b7d1a0bf9f67a1ccad6114aea3a",
    },
    PinnedSourceFile {
        path: "tokenizer/chat_template.jinja",
        size: 5292,
        sha256: "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    },
    PinnedSourceFile {
        path: "tokenizer/tokenizer.json",
        size: 11422650,
        sha256: "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    },
    PinnedSourceFile {
        path: "tokenizer/tokenizer_config.json",
        size: 694,
        sha256: "8fa82a4ba512c8bee7c1c5e82b9a71ddbef362e4665be5c8f7ce0afd78af129a",
    },
    PinnedSourceFile {
        path: "vae/config.json",
        size: 808,
        sha256: "4835cc89ed8330dcfbbee14b9a991ad473bea45fda423600cb41bcb710ea4061",
    },
    PinnedSourceFile {
        path: "vae/diffusion_pytorch_model.safetensors",
        size: 168121390,
        sha256: "ddb597247f1b1bf54d91d11303054fa8b05debe74018597b466fd36305d7ceaa",
    },
    PinnedSourceFile {
        path: "model_index.json",
        size: 419,
        sha256: "7a9391f23172c46912f5a7381190adc2214c071070ab7c04cb8a8dbd5a1d3d1c",
    },
    PinnedSourceFile {
        path: "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL",
        size: 20598,
        sha256: "e964eeed3f8830082eb447afb4353a17969d3463da6c6cb8fad8737551957597",
    },
];

/// Canonical BF16 tower and upstream Magic Prompt assets. Separate from affine image conditioning.
pub const MAGIC_PROMPT_SOURCE_FILES: &[PinnedSourceFile] = &[
    PinnedSourceFile {
        path: "magic_prompt_lora/adapter_config.json",
        size: 1309,
        sha256: "aa5eafb6b5d0b05514ea83b27bd207ead404893c678de8062f3a26e425bfdad1",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/adapter_model.safetensors",
        size: 1679911936,
        sha256: "a73f2f972b45270be668b60a94346869c9f9d57936a8e33961434390faf92f26",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/chat_template.jinja",
        size: 5292,
        sha256: "3636d0f0bd6bef02654cdffdc447b79cb2cef8ab02cc75267345946291a489e4",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/generation_config.json",
        size: 241,
        sha256: "e91b1b3b4218564247f8e446a130b1ffa5d8a8a998855d25a81d228be3046888",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/lm_head.safetensors",
        size: 1244659808,
        sha256: "5bc71a4e4ba78a9b820717c518cca0af6e94418e1fc018c239f60a8732a3e339",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/processor_config.json",
        size: 1191,
        sha256: "d89ef49ce9cd37fbf510158e13c1ef063d9286411c1ec9049932dbe0487143b1",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/system_prompts.json",
        size: 3589,
        sha256: "470b1f690dbc569fe71ac3362267ba0eafbe6030bbde608d097586c0eac8fe71",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/tokenizer.json",
        size: 11422650,
        sha256: "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    },
    PinnedSourceFile {
        path: "magic_prompt_lora/tokenizer_config.json",
        size: 735,
        sha256: "79a246d4ee3e09970c14b4b66a422db5f6df15837dcd78870c43bac5df3261de",
    },
    PinnedSourceFile {
        path: "text_encoder/config.json",
        size: 1535,
        sha256: "24db0009fc4d7801f0d1698b489a8ac3a3f38de0330088fd18444ea274e6b756",
    },
    PinnedSourceFile {
        path: "text_encoder/model.safetensors",
        size: 16289676216,
        sha256: "25fbbf39d699700c285ea418f2d595429b4bd5274da8292331e906d9f23acbe4",
    },
];

/// Retain the admitted file token and reject paths outside the selected snapshot or its own
/// Hub blobs. A direct library load without a prepared inventory still pins the local file.
pub fn bind_file(spec: &LoadSpec, root: &Path, path: &Path) -> Result<ArtifactSeal> {
    let path = std::path::absolute(path)?;
    let roots = snapshot_shard_roots(root)?;
    let target = std::fs::canonicalize(&path)?;
    if !target.is_file() || !roots.iter().any(|root| target.starts_with(root)) {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 asset {} escapes its snapshot",
            path.display()
        )));
    }
    let from_inventory = spec
        .source_inventory()
        .map(|inventory| inventory.member_pin(&path))
        .transpose()?
        .flatten();
    let pin = if let Some(pin) = from_inventory.or_else(|| spec.prepared_file_pins().get(&path)) {
        pin.clone()
    } else if spec.source_inventory().is_some() || spec.prepared_file_pins().is_prepared() {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 asset {} is missing from the admitted source inventory",
            path.display()
        )));
    } else {
        ArtifactSeal::pin(&path)?
    };
    if pin.canonical_target_path() != target {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 asset {} moved during binding",
            path.display()
        )));
    }
    pin.verify_unchanged()?;
    Ok(pin)
}

/// The exact published record for one of the source files the runtime selects.
pub fn pinned_bf16_file(relative: &str) -> Result<PinnedSourceFile> {
    CONVERSION_SOURCE_FILES
        .iter()
        .chain(SHARED_SOURCE_FILES)
        .chain(MAGIC_PROMPT_SOURCE_FILES)
        .find(|file| file.path == relative)
        .copied()
        .ok_or_else(|| {
            Error::Msg(format!(
                "Undeclared Ideogram 4.6 BF16 source member {relative}"
            ))
        })
}

pub fn verify_file_identity(pin: &ArtifactSeal, bytes: u64, sha256: &str) -> Result<()> {
    let size = pin.read_unchanged(|path| Ok::<_, Error>(std::fs::metadata(path)?.len()))?;
    if size != bytes || pin.content_sha256_hex().as_deref() != Some(sha256) {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 asset {} differs from its exact published identity",
            pin.loader_path().display()
        )));
    }
    Ok(())
}

pub fn bind_bf16_file(spec: &LoadSpec, root: &Path, relative: &str) -> Result<ArtifactSeal> {
    let expected = pinned_bf16_file(relative)?;
    let pin = bind_file(spec, root, &root.join(expected.path))?;
    verify_file_identity(&pin, expected.size, expected.sha256)?;
    Ok(pin)
}

/// Bind the optional publisher BF16 encoder and Magic Prompt only when enhancement is requested.
pub fn bind_magic_prompt_files(spec: &LoadSpec, root: &Path) -> Result<Vec<ArtifactSeal>> {
    MAGIC_PROMPT_SOURCE_FILES
        .iter()
        .map(|file| bind_bf16_file(spec, root, file.path))
        .collect()
}

/// Seal a one-off conversion input against the exact publisher bytes before packing.
pub fn verify_source_files(
    root: &Path,
    expected: &[PinnedSourceFile],
) -> Result<BTreeMap<&'static str, PathBuf>> {
    Ok(seal_source_files(root, expected)?
        .into_iter()
        .map(|(name, seal)| (name, seal.canonical_target_path().to_path_buf()))
        .collect())
}

pub(super) fn seal_source_files(
    root: &Path,
    expected: &[PinnedSourceFile],
) -> Result<BTreeMap<&'static str, ArtifactSeal>> {
    let roots = snapshot_shard_roots(root)?;
    let mut verified = BTreeMap::new();
    for file in expected {
        let path = root.join(file.path);
        let canonical = std::fs::canonicalize(&path).map_err(|error| {
            Error::Msg(format!(
                "Install gated {BF16_SOURCE_REPO}@{BF16_SOURCE_REVISION} to obtain {}: {error}",
                file.path
            ))
        })?;
        if !roots.iter().any(|root| canonical.starts_with(root))
            || !canonical.is_file()
            || std::fs::metadata(&canonical)?.len() != file.size
        {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 source {} has the wrong location or size",
                path.display()
            )));
        }
        let seal = ArtifactSeal::pin(&canonical)?;
        if seal.canonical_target_path() != canonical
            || seal.content_sha256_hex().as_deref() != Some(file.sha256)
        {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 source {} failed pinned SHA-256 verification",
                path.display()
            )));
        }
        verified.insert(file.path, seal);
    }
    Ok(verified)
}

#[cfg(test)]
mod runtime_tests {
    use super::*;
    use gen_core::WeightsSource;

    #[test]
    fn selected_file_retains_a_replacement_sensitive_identity() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path().join("app-pinned-revision");
        std::fs::create_dir(&root)?;
        let source = root.join("license-original");
        let member = root.join("license");
        std::fs::write(&source, b"same bytes")?;
        std::fs::hard_link(&source, &member)?;
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let pin = bind_file(&spec, &root, &member)?;
        let digest = pin.content_sha256_hex().expect("retained digest");
        verify_file_identity(&pin, 10, &digest)?;
        assert!(verify_file_identity(&pin, 10, &"0".repeat(64)).is_err());
        std::fs::remove_file(&member)?;
        std::fs::write(&member, b"same bytes")?;
        assert!(pin.verify_unchanged().is_err());
        Ok(())
    }

    #[cfg(unix)]
    #[test]
    fn hub_blob_links_stay_in_the_selected_repository() -> Result<()> {
        use std::os::unix::fs::symlink;
        let temp = tempfile::tempdir()?;
        let repo = temp.path().join("models--vendor--model");
        let root = repo.join("snapshots").join(BF16_SOURCE_REVISION);
        let blobs = repo.join("blobs");
        std::fs::create_dir_all(&root)?;
        std::fs::create_dir(&blobs)?;
        std::fs::write(blobs.join("digest"), b"authorized blob")?;
        let outside = temp.path().join("outside-blob");
        std::fs::write(&outside, b"authorized blob")?;
        let member = root.join("member");
        symlink(blobs.join("digest"), &member)?;
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        assert!(bind_file(&spec, &root, &member).is_ok());
        std::fs::remove_file(&member)?;
        symlink(outside, &member)?;
        assert!(bind_file(&spec, &root, &member).is_err());
        Ok(())
    }
}
