//! Admission for LTX-2.3's decoded in-context guide path.

use std::collections::BTreeMap;

use gen_core::{
    AdapterKind, AdapterSpec, Error, GenerationRequest, LoadSpec, PinnedWeightsFile, Result,
};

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
        [(".lora_A.weight", ".lora_B.weight"), (".lora_down.weight", ".lora_up.weight"), (".lora_A.default.weight", ".lora_B.default.weight"), (".lora_down.default.weight", ".lora_up.default.weight")]
            .into_iter().any(|(suffix, partner)| {
                let Some(stem) = down.name.strip_suffix(suffix) else { return false; };
                let Some(up) = factors.get(&format!("{stem}{partner}")) else { return false; };
                matches!((down.shape.as_slice(), up.shape.as_slice()),
                    ([rank, input], [output, up_rank]) if rank == up_rank && *rank > 0 && *input > 0 && *output > 0)
                    && down.is_float() && up.is_float()
            })
    })
}

fn require_lora_factors(file: &gen_core::weightsmeta::SafetensorsFileLayout) -> Result<()> {
    let mut keys = file
        .tensors
        .iter()
        .map(|tensor| tensor.header.name.as_str());
    let mixed = gen_core::weightsmeta::keys_contain_lokr(keys.clone())
        || gen_core::weightsmeta::keys_contain_loha(keys.by_ref());
    if mixed || !declared_factors(file) {
        return Err(Error::Unsupported(
            "LTX-2.3 IC-LoRA must contain actual LoRA pairs without LoKr or LoHa factors".into(),
        ));
    }
    Ok(())
}

fn compatible_declaration(
    path: &std::path::Path,
    file: &gen_core::weightsmeta::SafetensorsFileLayout,
) -> Result<bool> {
    let metadata = gen_core::weightsmeta::safetensors_metadata_from_json(path, &file.header_json)?;
    Ok(declared_ic_lora(&metadata) && declared_factors(file))
}

/// Require an active LTX-2.3 IC-LoRA before either provider encodes a decoded
/// clip. The native installer still checks the actual targets and dimensions.
pub fn validate_clip_adapters(request: &GenerationRequest, adapters: &[AdapterSpec]) -> Result<()> {
    seal_clip_adapter(request, adapters).map(|_| ())
}

/// Return the recognized adapter's immutable content binding for use at the
/// native load boundary and in model component cache identities.
pub fn seal_clip_adapter(
    request: &GenerationRequest,
    adapters: &[AdapterSpec],
) -> Result<Option<PinnedWeightsFile>> {
    seal_clip_adapter_impl(request, adapters, None)
}

/// As [`seal_clip_adapter`], with the trusted caller's optional installed-asset roles.
pub fn seal_clip_adapter_with_spec(
    request: &GenerationRequest,
    adapters: &[AdapterSpec],
    spec: &LoadSpec,
) -> Result<Option<PinnedWeightsFile>> {
    seal_clip_adapter_impl(request, adapters, Some(spec))
}

fn seal_clip_adapter_impl(
    request: &GenerationRequest,
    adapters: &[AdapterSpec],
    spec: Option<&LoadSpec>,
) -> Result<Option<PinnedWeightsFile>> {
    if request.video_clips().is_empty() && request.control_clip().is_none() {
        return Ok(None);
    }
    for adapter in adapters.iter().filter(|adapter| stage_one_active(adapter)) {
        let check_cancel = || {
            if request.cancel.is_cancelled() {
                Err(Error::Canceled)
            } else {
                Ok(())
            }
        };
        check_cancel()?;
        if let Some(pin) = spec
            .map(|spec| spec.ltx23_ic_lora_pin(&adapter.path))
            .transpose()?
            .flatten()
        {
            let header = gen_core::safetensors_file_tensor_locations(pin.loader_path())?;
            require_lora_factors(&header)?;
            pin.ensure_unchanged()?;
            return Ok(Some(pin.clone()));
        }
        let file = gen_core::safetensors_file_tensor_locations(&adapter.path)?;
        let catalog = CATALOG.iter().find(|(size, _)| *size == file.file_len);
        let declared = compatible_declaration(&adapter.path, &file)?;
        if catalog.is_none() && !declared {
            continue;
        }
        let pin = PinnedWeightsFile::pin_with_check(&adapter.path, check_cancel)?;
        if catalog
            .is_some_and(|(_, expected)| pin.content_sha256_hex().as_deref() == Some(*expected))
        {
            require_lora_factors(&file)?;
            pin.ensure_unchanged()?;
            return Ok(Some(pin));
        }
        // The first header was a cheap filter before hashing. Confirm role and
        // factor shapes on the pinned bytes in case the source changed in between.
        if declared {
            pin.ensure_unchanged()?;
            let bound_header = gen_core::safetensors_file_tensor_locations(pin.loader_path())?;
            let declared = compatible_declaration(pin.loader_path(), &bound_header)?;
            pin.ensure_unchanged()?;
            if declared {
                require_lora_factors(&bound_header)?;
                return Ok(Some(pin));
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

    #[test]
    fn a_role_and_real_factor_headers_are_bound_to_the_bytes() {
        use std::io::Write;
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("adapter.safetensors");
        let fixture = |role: &str| {
            let header = serde_json::json!({
                "__metadata__": {"conditioning_role": role, "model_version": "2.3.0"},
                "transformer_blocks.0.attn1.to_q.lora_A.weight": {"dtype": "F32", "shape": [1, 2], "data_offsets": [0, 8]},
                "transformer_blocks.0.attn1.to_q.lora_B.weight": {"dtype": "F32", "shape": [2, 1], "data_offsets": [8, 16]},
            }).to_string();
            let mut file = std::fs::File::create(&path).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes())
                .unwrap();
            file.write_all(header.as_bytes()).unwrap();
            file.write_all(&[1; 16]).unwrap();
        };
        let request = GenerationRequest {
            conditioning: vec![gen_core::Conditioning::VideoClip {
                frames: Vec::new(),
                frame_idx: 0,
                strength: 1.0,
            }],
            ..Default::default()
        };
        let adapters = [AdapterSpec::new(path.clone(), 0.8, AdapterKind::Lora)];
        fixture("ic_lora");
        let pinned = seal_clip_adapter(&request, &adapters).unwrap().unwrap();
        fixture("ordinary");
        assert!(pinned.ensure_unchanged().is_err());
        assert!(matches!(
            seal_clip_adapter(&request, &adapters),
            Err(Error::Unsupported(_))
        ));
        let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(directory.path().into()))
            .with_adapters(adapters.to_vec());
        spec.set_ltx23_ic_lora(PinnedWeightsFile::pin(&path).unwrap())
            .unwrap();
        spec.prepare_file_sources().unwrap();
        let community = seal_clip_adapter_with_spec(&request, &adapters, &spec)
            .unwrap()
            .expect("authenticated community weights need no IC-LoRA header");
        assert_eq!(community.loader_path(), std::path::absolute(&path).unwrap());
        fixture("replaced");
        assert!(seal_clip_adapter_with_spec(&request, &adapters, &spec).is_err());
    }
}
