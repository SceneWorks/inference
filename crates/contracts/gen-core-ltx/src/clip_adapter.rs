//! Admission for LTX-2.3's decoded in-context guide path.

use std::collections::BTreeMap;

use gen_core::{AdapterKind, AdapterSpec, Error, GenerationRequest, PinnedWeightsFile, Result};

// Content identities of the LTX-2.3 IC-LoRAs in SceneWorks' pinned built-in
// catalog. These files predate the explicit native header role declaration.
// The byte counts avoid hashing unrelated unmarked adapters.
const CATALOG: [(u64, &str); 4] = [
    (
        654_465_352,
        "a1b888a87f661d27f08b394ae559e8e1050be33900bcc36a5cdf659e48f88d18",
    ), // Union Control
    (
        327_309_314,
        "e279807ee3aa3db1ce60188d665ff83342860367dcd6bac19f8bd5a99a9e1dca",
    ), // Motion Track
    (
        327_309_312,
        "c56bfa0f2e4461a8b2f318f494c61c5bf97f462f2220e31ece93ea7851ca871e",
    ), // HDR
    (
        2_466_665_072,
        "fc415b12cb639e78511bc264f85080c2f7b188e334c1d9fade76b310e2bc419c",
    ), // DubIt
];

fn stage_one_active(adapter: &AdapterSpec) -> bool {
    let scale = match adapter.pass_scales.as_deref() {
        None => adapter.scale,
        Some([stage_one, stage_two]) if stage_two.is_finite() => *stage_one,
        _ => return false,
    };
    adapter.kind == AdapterKind::Lora
        && adapter.moe_expert.is_none()
        && scale.is_finite()
        && scale != 0.0
}

fn declared_ic_lora(metadata: &BTreeMap<String, String>) -> bool {
    metadata.get("conditioning_role").is_some_and(|role| {
        role.trim().eq_ignore_ascii_case("ic_lora") || role.trim().eq_ignore_ascii_case("ic-lora")
    }) && metadata
        .get("model_version")
        .is_some_and(|version| version == "2.3" || version.starts_with("2.3."))
}

fn declared_factors(file: &gen_core::weightsmeta::SafetensorsFileLayout) -> bool {
    let factors = file
        .tensors
        .iter()
        .map(|item| (&item.header.name, &item.header))
        .collect::<BTreeMap<_, _>>();
    file.tensors.iter().any(|item| {
        let down = &item.header;
        [(".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight")]
            .into_iter().any(|(suffix, partner)| {
                let Some(stem) = down.name.strip_suffix(suffix) else { return false; };
                let Some(up) = factors.get(&format!("{stem}{partner}")) else { return false; };
                matches!((down.shape.as_slice(), up.shape.as_slice()),
                    ([rank, input], [output, up_rank]) if rank == up_rank && *rank > 0 && *input > 0 && *output > 0)
                    && down.is_float() && up.is_float()
            })
    })
}

/// Require an active LTX-2.3 IC-LoRA before either provider encodes a decoded
/// clip. The native installer still checks the actual targets and dimensions.
pub fn validate_clip_adapters(request: &GenerationRequest, adapters: &[AdapterSpec]) -> Result<()> {
    if request.video_clips().is_empty() && request.control_clip().is_none() {
        return Ok(());
    }
    for adapter in adapters.iter().filter(|adapter| stage_one_active(adapter)) {
        if request.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let file = gen_core::safetensors_file_tensor_locations(&adapter.path)?;
        let metadata = gen_core::weightsmeta::safetensors_metadata_from_json(
            &adapter.path,
            &file.header_json,
        )?;
        if declared_ic_lora(&metadata) && declared_factors(&file) {
            return Ok(());
        }
        if let Some((_, expected)) = CATALOG.iter().find(|(size, _)| *size == file.file_len) {
            let pin = PinnedWeightsFile::pin_with_check(&adapter.path, || {
                if request.cancel.is_cancelled() {
                    Err(Error::Canceled)
                } else {
                    Ok(())
                }
            })?;
            if pin.content_sha256_hex().as_deref() == Some(*expected) {
                return Ok(());
            }
        }
    }
    Err(Error::Unsupported(
        "LTX-2.3 decoded clip conditioning requires a compatible IC-LoRA with nonzero stage-one strength".into(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_loras_and_zero_first_stage_do_not_qualify() {
        assert!(!declared_ic_lora(&BTreeMap::new()));
        let mut metadata = BTreeMap::from([
            ("conditioning_role".into(), "ic_lora".into()),
            ("model_version".into(), "2.5.0".into()),
        ]);
        assert!(!declared_ic_lora(&metadata));
        metadata.insert("model_version".into(), "2.3.0".into());
        assert!(declared_ic_lora(&metadata));
        let adapter = AdapterSpec::new("unused.safetensors".into(), 1.0, AdapterKind::Lora);
        assert!(stage_one_active(&adapter));
        assert!(!stage_one_active(&adapter.with_pass_scales(vec![0.0, 1.0])));
    }

    #[test]
    fn native_carry_needs_no_ic_lora_but_decoded_guide_does() {
        let mut request = GenerationRequest::default();
        assert!(validate_clip_adapters(&request, &[]).is_ok());
        request
            .conditioning
            .push(gen_core::Conditioning::VideoClip {
                frames: Vec::new(),
                frame_idx: 0,
                strength: 1.0,
            });
        assert!(matches!(
            validate_clip_adapters(&request, &[]),
            Err(Error::Unsupported(_))
        ));
    }
}
