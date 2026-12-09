//! Workload facts derived from the same files, tensor projections and tokenizer as the renderer.
use super::*;
use gen_core::{
    AutoencoderWeightFacts, MemoryPhaseFacts, StagedWeightSchedule, StreamedWeightFacts,
};

/// Count the exact Qwen chat framing for the effective caption using only the pinned tokenizer.
/// Pass the resolved caption after Magic Prompt; its future sampled length is unknown at preflight.
pub fn prompt_token_count(
    spec: &LoadSpec,
    prompt: &str,
    has_references: bool,
) -> gen_core::Result<usize> {
    validate_load_shape(MODEL_ID_DEV, spec)?;
    selected_tier(spec)?;
    let WeightsSource::Dir(root) = &spec.weights else {
        unreachable!("validated Dev directory")
    };
    validate_snapshot_binding(root, route_identity(MODEL_ID_DEV, root)?)?;
    let expected = gen_core_family::ideogram_4_6::artifacts::SHARED_SOURCE_FILES
        .iter()
        .find(|file| file.path == "tokenizer/tokenizer.json")
        .expect("pinned Dev tokenizer");
    let pin = prepared_or_current_pin(spec, &root.join(expected.path))?;
    let allowed = gen_core::safetensors_shards::snapshot_shard_roots(root)?;
    if !allowed
        .iter()
        .any(|dir| pin.canonical_target_path().starts_with(dir))
        || hex_lower(&sealed_digest(&pin)?) != expected.sha256
    {
        return Err(gen_core::Error::Unsupported(
            "Ideogram 4.6 tokenizer differs from the pinned snapshot".into(),
        ));
    }
    pin.read_unchanged(|path| {
        let tokenizer = crate::pipeline::build_tokenizer_file(path)?;
        Ok(crate::pipeline::dev::tokenize_dev(&tokenizer, prompt, has_references)?.len())
    })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct WeightGroups {
    blocks: BTreeMap<usize, u64>,
    encoder: u64,
    decoder: u64,
}

impl WeightGroups {
    // The caller has already checked the sum of all projected tensor bytes for overflow.
    pub(super) fn record(&mut self, name: &str, bytes: u64) {
        if bytes == 0 {
            return;
        }
        if let Some((index, _)) = name
            .strip_prefix("layers.")
            .and_then(|leaf| leaf.split_once('.'))
        {
            if let Ok(index) = index.parse::<usize>() {
                *self.blocks.entry(index).or_default() += bytes;
            }
        } else if name.starts_with("encoder.") || name.starts_with("quant_conv.") {
            self.encoder += bytes;
        } else if name.starts_with("decoder.") || name.starts_with("post_quant_conv.") {
            self.decoder += bytes;
        }
    }
}

pub(super) fn phase_facts(receipt: &IdeogramLoadReceipt) -> Option<MemoryPhaseFacts> {
    component_phases(
        receipt.components,
        crate::config::Ideogram4DitConfig::v4().num_layers,
        receipt.transformer.iter().map(|shard| &shard.groups),
        receipt.vae.iter().map(|shard| &shard.groups),
    )
}

fn component_phases<'a>(
    components: ComponentBytes,
    blocks: usize,
    transformer: impl Iterator<Item = &'a WeightGroups>,
    mut vae: impl Iterator<Item = &'a WeightGroups>,
) -> Option<MemoryPhaseFacts> {
    let mut stack = vec![0u64; blocks];
    for shard in transformer {
        for (&index, &bytes) in &shard.blocks {
            let block = stack.get_mut(index)?;
            *block = block.checked_add(bytes)?;
        }
    }
    let block_bytes = stack.iter().try_fold(0u64, |sum, b| sum.checked_add(*b))?;
    let trunk = components
        .conditional_transformer
        .checked_sub(block_bytes)?;
    let (encoder, decoder) = vae.try_fold((0u64, 0u64), |(e, d), shard| {
        Some((e.checked_add(shard.encoder)?, d.checked_add(shard.decoder)?))
    })?;
    if stack.contains(&0)
        || trunk == 0
        || encoder == 0
        || decoder == 0
        || encoder.checked_add(decoder)? != components.vae
    {
        return None;
    }
    let mut facts = MemoryPhaseFacts::staged(StagedWeightSchedule::ThreeStage);
    facts.transformer_stream = Some(StreamedWeightFacts {
        resident_bytes: trunk,
        stacks: vec![stack],
    });
    facts.autoencoder = Some(AutoencoderWeightFacts {
        encoder_bytes: encoder,
        decoder_bytes: decoder,
    });
    Some(facts)
}

pub(super) fn hash_dev_inventory(
    digest: &mut Sha256,
    companion: &Path,
    dev: &DevWeights,
    inventory: &[(PathBuf, gen_core::PinnedWeightsFile, [u8; 32])],
) {
    // Resolution bound these roots and every selected relative member before the receipt was built.
    let component_root = dev
        .transformer
        .dir
        .parent()
        .expect("validated transformer component");
    let selected = if matches!(dev.tier, DevTier::Affine(_)) {
        component_root.parent().expect("validated affine tier")
    } else {
        component_root
    };
    let mut members = Vec::with_capacity(inventory.len());
    for (path, _, hash) in inventory {
        let (role, relative) = artifact_member(path, companion, selected);
        let member = relative
            .components()
            .map(|component| component.as_os_str().to_string_lossy())
            .collect::<Vec<_>>()
            .join("/");
        members.push((role, member, hash));
    }
    members.sort_unstable();
    for (role, member, hash) in members {
        update_framed(digest, role.as_bytes());
        update_framed(digest, member.as_bytes());
        update_framed(digest, hash);
    }
}

/// A pack can be installed inside the companion snapshot, or vice versa. Bind a path to its
/// closest declared root so moving the same pack does not change its identity.
fn artifact_member<'a>(
    path: &'a Path,
    companion: &Path,
    selected: &Path,
) -> (&'static str, &'a Path) {
    match (path.strip_prefix(companion), path.strip_prefix(selected)) {
        (Ok(_), Ok(member)) if selected != companion && selected.starts_with(companion) => {
            ("selected", member)
        }
        (Ok(member), _) => ("companion", member),
        (_, Ok(member)) => ("selected", member),
        _ => unreachable!("selected artifact member escaped both validated roots"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_ordered_sharded_blocks_and_separate_codec_halves() {
        let mut first = WeightGroups::default();
        first.record("layers.1.attention.o.weight", 9);
        first.record("layers.0.attention.o.weight", 6);
        first.record("layers.0.attention.comfy_attention.config", 0);
        let mut second = WeightGroups::default();
        second.record("layers.0.attention.o.weight_scale", 3);
        second.record("layers.2.attention.o.weight", 11);
        second.record("input_proj.weight", 5);
        let mut vae = WeightGroups::default();
        vae.record("encoder.conv_in.weight", 15);
        vae.record("quant_conv.weight", 4);
        vae.record("decoder.conv_in.weight", 21);
        vae.record("post_quant_conv.weight", 6);
        vae.record("bn.running_mean", 0);
        let mut components = ComponentBytes {
            conditional_transformer: 34,
            vae: 46,
            ..Default::default()
        };
        let phases = |components, layers| {
            component_phases(
                components,
                layers,
                [&first, &second].into_iter(),
                [&vae].into_iter(),
            )
        };
        let facts = phases(components, 3).unwrap();
        let stream = facts.transformer_stream.unwrap();
        assert_eq!(stream.resident_bytes, 5);
        assert_eq!(stream.stacks, vec![vec![9, 9, 11]]);
        assert_eq!(stream.peak_bytes(None), components.conditional_transformer);
        let codec = facts.autoencoder.unwrap();
        assert_eq!((codec.encoder_bytes, codec.decoder_bytes), (19, 27));
        assert!(phases(components, 4).is_none());
        assert!(phases(components, 2).is_none());
        components.vae += 1;
        assert!(phases(components, 3).is_none());
    }

    #[test]
    fn artifact_names_survive_nested_or_separate_installations() {
        let companion = Path::new("base");
        for selected in [Path::new("packs"), Path::new("base/local-pack")] {
            let file = selected.join("q4/transformer/model.safetensors");
            assert_eq!(
                artifact_member(&file, companion, selected),
                ("selected", Path::new("q4/transformer/model.safetensors"))
            );
            assert_eq!(
                artifact_member(
                    Path::new("base/tokenizer/tokenizer.json"),
                    companion,
                    selected
                ),
                ("companion", Path::new("tokenizer/tokenizer.json"))
            );
        }
        assert_eq!(
            artifact_member(Path::new("base/vae/model"), companion, companion),
            ("companion", Path::new("vae/model"))
        );
    }
}
