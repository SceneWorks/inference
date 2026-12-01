//! The checkpoint weight facts of a RefMod extractor's resident encoder (SW-6062).
//!
//! A RefMod extractor keeps the H3 video VAE's **encode half** resident across extractions
//! ([`super::ResidentEncoder`]). Admission has to see that residency, through the same
//! [`CheckpointWeightFacts`] every other loaded model reports
//! ([`super::RefModExtractor::checkpoint_weight_facts_by_source`]). The shared logical-weight
//! readers publish facts only for encoded (quantized) sources; the H3 VAE is a dense checkpoint, so
//! its load records nothing on either backend. [`encoder_weight_facts`] builds the facts for it:
//!
//! * **source** — a [`crate::checkpoint_codec::LogicalWeightPlan`] compiled from each shard's
//!   header (every tensor in the file, decode half included: that is what the file stores);
//! * **receipt** — one dense row per tensor the encoder load selected (the `prefixes` the backend
//!   loads, at the backend's compute width), so `resident_bytes` is the **encode half only**,
//!   split per source codec (`dense-f32-v1` for the published VAE);
//! * **capability** — dense only: neither backend executes a VAE tensor packed.
//!
//! The facts are not bound to a source pin: pinning hashes the shard, which a 9.7 GiB VAE load must
//! not pay for a residency report. A directory load through the registry has no binding either.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::checkpoint_codec::{
    plan_safetensors, CheckpointCodecRegistry, DenseResidencyPolicy, IdentityKeyMapping,
};
use crate::{
    CheckpointReadAccounting, CheckpointWeightFacts, ExecutionRepresentation,
    NativeExecutionCapability, Result,
};

/// The sorted, non-hidden `.safetensors` shards of a component directory (the set both backends'
/// VAE loaders read).
pub fn component_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .map_err(|e| crate::Error::Msg(format!("refmod: reading {}: {e}", dir.display())))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .filter(|p| !crate::weightsmeta::is_hidden_file(p))
        .collect();
    files.sort();
    Ok(files)
}

/// The weight facts of an encoder loaded from `shards`: every tensor whose key starts with one of
/// `prefixes` is resident at `element_bytes` per element (2 for bf16/f16, 4 for f32). One
/// [`CheckpointWeightFacts`] per shard that holds at least one selected tensor, in shard order.
pub fn encoder_weight_facts(
    shards: &[PathBuf],
    prefixes: &[&str],
    element_bytes: usize,
) -> Result<Vec<CheckpointWeightFacts>> {
    encoder_weight_facts_matching(
        shards,
        &|key| prefixes.iter().any(|p| key.starts_with(p)),
        element_bytes,
    )
}

/// [`encoder_weight_facts`] for an encoder that loads an exact tensor set: every tensor whose key
/// `loaded` accepts is resident at `element_bytes` per element.
pub fn encoder_weight_facts_matching(
    shards: &[PathBuf],
    loaded: &dyn Fn(&str) -> bool,
    element_bytes: usize,
) -> Result<Vec<CheckpointWeightFacts>> {
    let codecs = CheckpointCodecRegistry::weight_plan_default();
    let mut facts = Vec::new();
    for shard in shards {
        let plan = plan_safetensors(shard, &IdentityKeyMapping, &codecs, &DenseResidencyPolicy)?;
        let selected: Vec<(String, Vec<usize>)> = plan
            .tensors
            .iter()
            .filter(|t| loaded(&t.logical_key))
            .map(|t| (t.logical_key.clone(), t.shape.clone()))
            .collect();
        if selected.is_empty() {
            continue;
        }
        let accounting = CheckpointReadAccounting::create(
            Arc::new(plan),
            NativeExecutionCapability::dense_only(),
        );
        for (key, shape) in &selected {
            let bytes = shape
                .iter()
                .try_fold(element_bytes as u64, |n, &d| n.checked_mul(d as u64))
                .ok_or_else(|| crate::Error::Msg(format!("refmod: {key}: size overflow")))?;
            accounting.declare_dense_layout(key, shape, element_bytes)?;
            accounting.record(key, ExecutionRepresentation::DenseFallback, bytes)?;
        }
        facts.push(accounting.facts()?);
    }
    Ok(facts)
}

/// Write an all-zero F32 safetensors shard holding `tensors` (test fixture).
#[cfg(test)]
pub(crate) fn test_shard(path: &Path, tensors: &[(&str, Vec<usize>)]) {
    let payloads: Vec<(String, Vec<usize>, Vec<u8>)> = tensors
        .iter()
        .map(|(k, s)| {
            let n: usize = s.iter().product();
            (k.to_string(), s.clone(), vec![0u8; n * 4])
        })
        .collect();
    let views: Vec<(String, safetensors::tensor::TensorView<'_>)> = payloads
        .iter()
        .map(|(k, s, b)| {
            (
                k.clone(),
                safetensors::tensor::TensorView::new(safetensors::Dtype::F32, s.clone(), b)
                    .unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, &None, path).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The facts describe the whole file as the source and only the encode half as resident, at
    /// the compute width, per shard; a shard with no encoder tensor contributes nothing.
    #[test]
    fn encoder_facts_report_only_the_encode_half_at_the_compute_width() {
        let tmp = tempfile::tempdir().unwrap();
        let vae = tmp.path().join("vae");
        std::fs::create_dir_all(&vae).unwrap();
        test_shard(
            &vae.join("a.safetensors"),
            &[
                ("encoder.conv_in.weight", vec![8, 3, 1, 3, 3]),
                ("encoder.conv_in.bias", vec![8]),
                ("decoder.conv_out.weight", vec![3, 8, 1, 3, 3]),
            ],
        );
        test_shard(
            &vae.join("b.safetensors"),
            &[
                ("quant_conv.weight", vec![48, 48, 1, 1, 1]),
                ("post_quant_conv.weight", vec![24, 24, 1, 1, 1]),
            ],
        );
        test_shard(
            &vae.join("c.safetensors"),
            &[("decoder.norm.weight", vec![16])],
        );
        std::fs::write(vae.join(".hidden.safetensors"), b"junk").unwrap();
        let shards = component_shards(&vae).unwrap();
        assert_eq!(shards.len(), 3, "hidden files are skipped: {shards:?}");

        let facts = encoder_weight_facts(&shards, &["encoder.", "quant_conv."], 2).unwrap();
        assert_eq!(
            facts.len(),
            2,
            "the decoder-only shard holds nothing resident"
        );
        let encoder_a = (8 * 3 * 9 + 8) as u64;
        let encoder_b = (48 * 48) as u64;
        assert_eq!(facts[0].resident_bytes(), encoder_a * 2);
        assert_eq!(facts[1].resident_bytes(), encoder_b * 2);
        assert_eq!(
            facts[0].source().tensor_count,
            3,
            "the source is the whole file"
        );
        assert_eq!(facts[0].receipt().tensor_count, 2);
        assert!(!facts[0].is_complete(), "the decode half is not resident");
        let row = facts[0]
            .materialized_as("dense-f32-v1", ExecutionRepresentation::DenseFallback)
            .unwrap();
        assert_eq!(row.tensor_count, 2);
        assert_eq!(row.source_bytes, encoder_a * 4);
        assert!(!facts[0].executes_natively("dense-f32-v1"));

        let f32_facts = encoder_weight_facts(&shards, &["encoder.", "quant_conv."], 4).unwrap();
        assert_eq!(f32_facts[0].resident_bytes(), encoder_a * 4);
        assert!(encoder_weight_facts(&shards, &["nothing."], 2)
            .unwrap()
            .is_empty());
    }
}
