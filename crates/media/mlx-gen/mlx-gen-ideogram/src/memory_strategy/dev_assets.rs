//! Header-derived ownership of the selected Dev files. These are payload sizes, not peak usage.

use std::collections::BTreeMap;
use std::path::PathBuf;

use gen_core_family::ideogram_4_6::artifacts::AffineComponent;

use mlx_gen::asset_facts::{
    indexed_block_key, layerwise_decoder_workspace, streamed_weight_facts, ResidentTensorBytes,
};
use mlx_gen::gen_core::{
    self,
    weight_plan::WeightPlan,
    weightsmeta::{safetensors_path_tensor_headers, SafetensorsTensorHeader},
    AutoencoderWeightFacts, Error, MemoryAssetFacts, MemoryComponentKind, MemoryComponentResidency,
    MemoryPhaseFacts, MemoryResidentComponent, Result, RouteMemoryRuntimeFacts,
    StagedWeightSchedule, TransformerComponent,
};
use mlx_gen::{LoadSpec, WeightsSource};

use crate::loader::{ComponentSource, DevSnapshot};

const RECEIPT_PREFIX: &str = "ideogram.physical.sha256:";

pub(super) fn runtime_facts(
    spec: &LoadSpec,
    snapshot: &DevSnapshot,
) -> Result<RouteMemoryRuntimeFacts> {
    let mut identity = Vec::new();
    let text = read_selected(spec, "text_encoder", &snapshot.text, &mut identity)?;
    let dit = read_selected(spec, "transformer", &snapshot.transformer, &mut identity)?;
    let vae = read_selected(spec, "vae", &snapshot.vae, &mut identity)?;

    let text_rows = select_plan_payload(
        &text.rows,
        &crate::weight_plan::ideogram_text_encoder_plan_for(true),
    )?;
    let text_bytes = byte_total(text_rows.iter().map(|row| row.resident_bytes))?;
    let dit_rows = select_plan_payload(
        &dit.rows,
        &crate::weight_plan::ideogram_transformer_plan_for("transformer", true),
    )?;
    let dit_bytes = byte_total(dit_rows.iter().map(|row| row.resident_bytes))?;
    let transformer_stream =
        streamed_weight_facts(&dit_rows, |key| indexed_block_key(key, "layers."))?;
    let vae_weights = vae_payload(&vae.rows)?;
    let vae_bytes = byte_total([vae_weights.encoder_bytes, vae_weights.decoder_bytes])?;

    let mut phases = MemoryPhaseFacts::staged(StagedWeightSchedule::TwoStage);
    phases.transformer_stream = transformer_stream;
    phases.autoencoder = Some(vae_weights);
    phases.decoder_workspace =
        layerwise_decoder_workspace(&vae.rows, "decoder.up_blocks.", &[8, 4, 2, 1], 2);

    let resident_components = if text.sealed && dit.sealed && vae.sealed {
        vec![MemoryResidentComponent {
            id: format!(
                "{RECEIPT_PREFIX}{}",
                gen_core::vector::sha256_hex(&identity)
            ),
            kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
            resident_bytes: dit_bytes,
            // The identity applies to every load shape. Stream window pricing lives in
            // transformer_stream, since a resident load cannot engage that rung.
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        }]
    } else {
        vec![]
    };

    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: byte_total([text_bytes, dit_bytes, vae_bytes])?,
            conditioning_bytes: text_bytes,
            transformer_bytes: dit_bytes,
            // The MLX heavy bundle retains both VAE halves even when there are no references.
            decoder_bytes: vae_bytes,
            overlay_bytes: 0,
        },
        resident_components,
        phase_facts_override: Some(Some(phases)),
        ..Default::default()
    })
}

struct SelectedHeaders {
    rows: Vec<SafetensorsTensorHeader>,
    sealed: bool,
}

struct SelectedPaths<'a> {
    directory: PathBuf,
    shards: Vec<(PathBuf, &'a gen_core::safetensors_shards::ResolvedShardPath)>,
}

/// The selected consumer paths keep their safetensors extension even in a Hub cache.
pub(super) fn files(spec: &LoadSpec, snapshot: &DevSnapshot) -> Result<Vec<PathBuf>> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(Error::Msg(
            "Dev admission requires a snapshot directory".into(),
        ));
    };
    let mut files = vec![std::path::absolute(root.join("tokenizer/tokenizer.json"))?];
    for (component, source, affine) in [
        (
            "text_encoder",
            &snapshot.text,
            Some(AffineComponent::TextEncoder),
        ),
        (
            "transformer",
            &snapshot.transformer,
            Some(AffineComponent::Transformer),
        ),
        ("vae", &snapshot.vae, None),
    ] {
        let SelectedPaths {
            directory: declared,
            shards,
        } = selected_paths(spec, component, source)?;
        files.extend(shards.into_iter().map(|(path, _)| path));
        if let Some(affine) = affine.filter(|_| spec.quantize.is_some()) {
            files.push(declared.join("config.json"));
            files.push(declared.join(affine.index_name()));
        } else if spec.quantize.is_none() {
            let stem = affine.map_or("diffusion_pytorch_model", AffineComponent::stem);
            let index = declared.join(format!("{stem}.safetensors.index.json"));
            if index.is_file() {
                files.push(index);
            }
        }
    }
    files.sort_unstable();
    files.dedup();
    Ok(files)
}

fn selected_paths<'a>(
    spec: &LoadSpec,
    component: &str,
    source: &'a ComponentSource,
) -> Result<SelectedPaths<'a>> {
    let ComponentSource::Dev { dir, shards, .. } = source else {
        return Err(Error::Msg(format!("missing selected Dev {component}")));
    };
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(Error::Msg(
            "Dev admission requires a snapshot directory".into(),
        ));
    };
    let declared = match spec.components.get(component) {
        Some(WeightsSource::Dir(path)) => path.clone(),
        _ => root.join(component),
    };
    let declared = std::path::absolute(declared)?;
    // This is the same shard selection and integrity check used by the native reader.
    source.file_bytes()?;
    let files = shards
        .iter()
        .map(|shard| {
            let leaf = shard.loader_path.strip_prefix(dir).map_err(|_| {
                Error::Msg(format!(
                    "selected Dev {component} shard is outside its component"
                ))
            })?;
            Ok((declared.join(leaf), shard))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(SelectedPaths {
        directory: declared,
        shards: files,
    })
}

fn read_selected(
    spec: &LoadSpec,
    component: &str,
    source: &ComponentSource,
    identity: &mut Vec<u8>,
) -> Result<SelectedHeaders> {
    let SelectedPaths { directory, shards } = selected_paths(spec, component, source)?;
    let mut output = SelectedHeaders {
        rows: Vec::new(),
        sealed: true,
    };
    for (path, shard) in shards {
        let prepared = spec.prepared_file_pins().get(&path);
        let pin = if let Some(inventory) = spec.source_inventory() {
            inventory.member_pin(&path)?.or(prepared)
        } else {
            prepared
        };
        if let Some(pin) = pin {
            if pin.canonical_target_path() != shard.canonical_path {
                return Err(Error::Msg(format!(
                    "prepared Dev {component} pin does not bind {}",
                    path.display()
                )));
            }
            pin.verify_unchanged()?;
        }
        let rows = safetensors_path_tensor_headers(&shard.canonical_path)?;
        if let Some(pin) = pin {
            pin.verify_unchanged()?;
            let leaf = path.strip_prefix(&directory).expect("declared shard");
            // This identifies the selected seals. A producer-identity seal does not attest the
            // bytes' SHA-256. Neither path hashes any checkpoint payload at admission.
            for part in [
                component.as_bytes(),
                leaf.as_os_str().as_encoded_bytes(),
                &pin.content_or_identity_digest(),
            ] {
                identity.extend_from_slice(&(part.len() as u64).to_le_bytes());
                identity.extend_from_slice(part);
            }
        } else {
            output.sealed = false;
        }
        output.rows.extend(rows);
    }
    source.file_bytes()?;
    Ok(output)
}

fn select_plan_payload(
    headers: &[SafetensorsTensorHeader],
    plan: &WeightPlan,
) -> Result<Vec<ResidentTensorBytes>> {
    let mut rows = BTreeMap::new();
    for header in headers {
        if rows.insert(header.name.as_str(), header).is_some() {
            return Err(Error::Msg(format!("duplicate Dev tensor {}", header.name)));
        }
    }
    let mut selected = Vec::new();
    for key in &plan.components[0].expectations.required_keys {
        let name = &key.logical_key;
        let row = rows
            .get(name.as_str())
            .ok_or_else(|| Error::Msg(format!("selected Dev source is missing {name}")))?;
        selected.push(ResidentTensorBytes {
            name: name.clone(),
            resident_bytes: row.data_bytes,
        });
        // Stored affine weights retain both companions at their original byte width. The selected
        // tier's artifact validator has already verified these grids and their dtypes.
        if row.dtype == gen_core::weightsmeta::Dtype::U32 {
            let Some(stem) = name.strip_suffix(".weight") else {
                return Err(Error::Msg(format!("unexpected affine Dev tensor {name}")));
            };
            for suffix in ["scales", "biases"] {
                let companion = format!("{stem}.{suffix}");
                let row = rows.get(companion.as_str()).ok_or_else(|| {
                    Error::Msg(format!("selected affine Dev source is missing {companion}"))
                })?;
                selected.push(ResidentTensorBytes {
                    name: companion,
                    resident_bytes: row.data_bytes,
                });
            }
        }
    }
    Ok(selected)
}

fn vae_payload(headers: &[SafetensorsTensorHeader]) -> Result<AutoencoderWeightFacts> {
    let owned = |header: &SafetensorsTensorHeader, namespace: &str, pointwise: &str| {
        header.name.starts_with(namespace) || header.name.starts_with(pointwise)
    };
    let bytes = |namespace, pointwise| {
        byte_total(
            headers
                .iter()
                .filter(|header| owned(header, namespace, pointwise))
                .map(|header| header.data_bytes),
        )
    };
    let encoder_bytes = bytes("encoder.", "quant_conv.")?;
    let decoder_bytes = bytes("decoder.", "post_quant_conv.")?;
    if encoder_bytes == 0 || decoder_bytes == 0 {
        return Err(Error::Msg(
            "selected Dev VAE is missing encoder or decoder weights".into(),
        ));
    }
    // The Dev codec omits stored BatchNorm statistics and uses pinned external normalization.
    Ok(AutoencoderWeightFacts {
        encoder_bytes,
        decoder_bytes,
    })
}

fn byte_total(bytes: impl IntoIterator<Item = u64>) -> Result<u64> {
    bytes.into_iter().try_fold(0_u64, |total, bytes| {
        total
            .checked_add(bytes)
            .ok_or_else(|| Error::Msg("selected Dev weight byte total overflow".into()))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::weightsmeta::Dtype;

    fn header(name: &str, dtype: Dtype, data_bytes: u64) -> SafetensorsTensorHeader {
        SafetensorsTensorHeader {
            name: name.into(),
            dtype,
            shape: vec![usize::try_from(data_bytes).unwrap() / dtype.size()],
            data_bytes,
        }
    }

    #[test]
    fn exact_payload_verifies_affine_companions_and_ignores_unused_tensors() {
        let mut plan = crate::weight_plan::ideogram_transformer_plan_for("transformer", true);
        plan.components[0]
            .expectations
            .required_keys
            .retain(|key| key.logical_key == "ref_latent_proj.weight");
        assert_eq!(plan.components[0].expectations.required_keys.len(), 1);
        let rows = [
            header("ref_latent_proj.weight", Dtype::U32, 8),
            header("ref_latent_proj.scales", Dtype::BF16, 6),
            header("ref_latent_proj.biases", Dtype::F32, 12),
            header("unused.weight", Dtype::BF16, 100),
        ];
        let selected = select_plan_payload(&rows, &plan).unwrap();
        assert_eq!(
            byte_total(selected.iter().map(|row| row.resident_bytes)).unwrap(),
            26,
        );
        assert!(select_plan_payload(&rows[..2], &plan).is_err());
    }

    #[test]
    fn codec_payload_separates_halves_without_counting_unused_batch_norm() {
        let rows = [
            header("encoder.conv_in.weight", Dtype::BF16, 14),
            header("quant_conv.weight", Dtype::BF16, 22),
            header("decoder.conv_in.weight", Dtype::BF16, 32),
            header("post_quant_conv.weight", Dtype::BF16, 8),
            header("bn.running_mean", Dtype::F32, 20),
        ];
        assert_eq!(
            vae_payload(&rows).unwrap(),
            AutoencoderWeightFacts {
                encoder_bytes: 36,
                decoder_bytes: 40,
            },
        );
        assert!(vae_payload(&rows[..2]).is_err());
    }
}
