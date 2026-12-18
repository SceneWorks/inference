//! Z-Image adapter consumption (sc-2602). The model-specific piece is the key→module map (the
//! top-level `AdaptableHost for ZImageTransformer`, the Rust analog of the fork's `ZImageLoRAMapping`,
//! in `transformer.rs`); everything else — per-file LoKr/LoRA dispatch, LoRA-prefix detection,
//! stacking + mixed, and the strict no-silent-drop policy — is the shared core seam (sc-2534).

use mlx_gen::adapters::loader::{
    apply_adapters_with_policy, has_diff_patch_key_names, ApplyReport,
};
use mlx_gen::adapters::AdaptableHost;
use mlx_gen::runtime::AdapterSpec;
use mlx_gen::{Error, Result};

/// Apply every adapter in `specs` onto a Z-Image transformer `host` (stacked, mixed LoRA/LoKr/DoRA/BoRA),
/// enforcing the Z-Image route's [`mlx_gen::gen_core::AdapterSurface`] install policy and deterministic
/// ordered fold (`WGT-3`, `DEC-13`).
///
/// A ComfyUI diff-patch (`.diff` / `.diff_b`) file is refused before anything is installed: the
/// shared policy applier (since SW-6994) folds such deltas straight into the dense base without
/// recording them, so a `ZImageBlockStream` that re-materializes a block from the snapshot (rung 4)
/// could not replay them and every streamed block would silently diverge from its resident twin.
pub fn apply_z_image_adapters(
    host: &mut impl AdaptableHost,
    specs: &[AdapterSpec],
) -> Result<ApplyReport> {
    refuse_diff_patch_adapters(specs)?;
    let surface = crate::model::route_turbo().structure.adapters;
    let (_plan, report) = apply_adapters_with_policy(host, &surface, "z_image", specs, false)?;
    Ok(report)
}

/// Refuse any adapter file carrying diff-patch (`.diff` / `.diff_b`) keys, read from its safetensors
/// header only. The Z-Image adapter surface is LoRA / LoKr / LoHa / DoRA / BoRA: forward-time
/// residuals and recorded ordered folds, both of which the block stream captures and replays.
fn refuse_diff_patch_adapters(specs: &[AdapterSpec]) -> Result<()> {
    use mlx_gen::gen_core::weightsmeta as wmeta;
    for spec in specs {
        let headers = wmeta::safetensors_path_tensor_headers(&spec.path).map_err(Error::from)?;
        if has_diff_patch_key_names(headers.iter().map(|h| h.name.as_str())) {
            return Err(Error::Unsupported(format!(
                "z_image: adapter {} is a ComfyUI diff-patch (`.diff`/`.diff_b`) file; a diff patch \
                 folds into the dense base, which a streamed (re-materialized) block cannot replay, \
                 so the Z-Image adapter surface is low-rank and ordered-fold adapters only",
                spec.path.display()
            )));
        }
    }
    Ok(())
}

/// Base-provider wrapper. Global dispatch across both Z-Image providers must call the explicit
/// `_for` form; a configured ControlNet is not activated just by Some(spec.control) on base Z.
pub fn configured_overlay_semantic_facts(
    spec: &mlx_gen::gen_core::LoadSpec,
) -> Result<serde_json::Value> {
    configured_overlay_semantic_facts_for(crate::model::MODEL_ID, spec)
}

/// Actual provider-selected overlay graph. Uses native target aliases/packing rules and headers;
/// only an indispensable bounded alpha control may read payload bytes. No model/Array/media.
pub fn configured_overlay_semantic_facts_for(
    provider: &str,
    spec: &mlx_gen::gen_core::LoadSpec,
) -> Result<serde_json::Value> {
    use mlx_gen::adapters::facts::{dtype_name, linear_header_facts, native_header_dtype};
    use mlx_gen::gen_core::SafetensorsTensorHeader;
    use mlx_gen::ios_pricing::inventory::HeaderInventory;
    use mlx_rs::Dtype;
    let (root, control) = if provider == crate::model::MODEL_ID {
        (
            crate::model::resolve_precision_and_root(
                spec,
                crate::model::PRECISION_ERROR,
                crate::model::FILE_ERROR,
            )?,
            None,
        )
    } else if provider == crate::model_control::MODEL_ID {
        let (root, source) = crate::model_control::resolve_control_base_and_control(
            spec,
            provider,
            crate::model_control::PRECISION_ERROR,
        )?;
        (root, Some(source))
    } else {
        return Err(mlx_gen::Error::Unsupported(format!(
            "Z-Image overlay facts: unknown provider {provider}"
        )));
    };
    let pid = spec
        .pid
        .as_ref()
        .map(|pid| -> Result<serde_json::Value> {
            let facts =
                mlx_gen_pid::engine::configured_header_facts(pid, crate::model::PID_BACKBONE)?;
            let parameters =
                |headers: &[SafetensorsTensorHeader]| -> Result<Vec<serde_json::Value>> {
                    headers
                        .iter()
                        .map(|h| {
                            Ok(serde_json::json!({"parameter":h.name,
                "shape":h.shape,"dtype":dtype_name(native_header_dtype(h.dtype)?)}))
                        })
                        .collect()
                };
            Ok(
                serde_json::json!({"kind":"pid_flux_student","v1pt5":facts.v1pt5,
            "latent_channels":facts.config.lq_latent_channels,
            "latent_spatial_down_factor":facts.config.latent_spatial_down_factor,
            "sr_scale":facts.config.sr_scale,"caption_dtype":"BF16",
            "student":parameters(&facts.student)?,"gemma":parameters(&facts.gemma)?}),
            )
        })
        .transpose()?;
    let load_quantize = if let Some(quant) = spec.quantize {
        // The real load calls transformer.quantize even on a matching packed component. Each
        // packed leaf is a no-op, but a dense leaf in a mixed snapshot still converts.
        mlx_gen::quant::needs_load_time_quant(root, "transformer", quant.bits(), provider)?;
        Some(quant.bits())
    } else {
        None
    };
    let headers = HeaderInventory::read_raw(&root.join("transformer"))?;
    for header in &headers {
        native_header_dtype(header.dtype)?;
    }
    let mut headers = headers
        .into_iter()
        .map(|header| (header.name.clone(), header))
        .collect::<std::collections::BTreeMap<_, _>>();
    crate::loader::remap_transformer_header_keys(&mut headers);
    let cfg = crate::transformer::ZImageTransformerConfig::turbo();
    let (adapters, _) = configured_z_adapter_facts(spec, &headers, &cfg, load_quantize)?;
    let quantization_parents = configured_z_quantization_parents(&headers, &cfg, load_quantize)?;
    let lazy_parent_projections = quantization_parents
        .iter()
        .map(|(path, _)| path)
        .collect::<Vec<_>>();
    let control = if let Some(source) = control {
        let component = crate::quantum_pricing::Component::read(source)?;
        let headers = component
            .headers
            .into_iter()
            .map(|header| (header.name.clone(), header))
            .collect::<std::collections::BTreeMap<_, _>>();
        let quantized_targets = crate::quantum_pricing::control_quantization_targets()
            .into_iter()
            .map(|(path, _)| path)
            .collect::<std::collections::BTreeSet<_>>();
        let mut parameters = Vec::new();
        for header in headers.values() {
            let dtype = native_header_dtype(header.dtype)?;
            if header.name.ends_with(".scales") || header.name.ends_with(".biases") {
                continue;
            }
            let block_matrix = header
                .name
                .strip_suffix(".weight")
                .is_some_and(|path| quantized_targets.contains(path));
            if block_matrix {
                let base = header.name.strip_suffix(".weight").unwrap();
                // The actual composed loader always quantizes ControlNet blocks at requested bits;
                // its control_x_embedder stays dense because its input width is not group aligned.
                let facts = linear_header_facts(
                    &headers,
                    base,
                    mlx_gen::quant::DEFAULT_GROUP_SIZE,
                    spec.quantize.map(|q| q.bits()),
                )?;
                let retained_dtype = if facts.is_quantized {
                    headers
                        .get(&format!("{base}.scales"))
                        .map(|h| native_header_dtype(h.dtype))
                        .transpose()?
                        .unwrap_or(Dtype::Bfloat16)
                } else {
                    dtype
                };
                parameters.push(
                    serde_json::json!({"parameter":base,"shape":facts.base_shape,
                    "layout":if facts.is_quantized {"affine_packed_linear"} else {"dense_linear"},
                    "dtype":dtype_name(retained_dtype)}),
                );
            } else {
                parameters.push(
                    serde_json::json!({"parameter":header.name,"shape":header.shape,
                    "layout":"dense_parameter","dtype":dtype_name(dtype)}),
                );
            }
        }
        Some(
            serde_json::json!({"kind":"fun_controlnet_union","parameters":parameters,
            "main_places":crate::control_transformer::CONTROL_LAYERS_PLACES,
            "refiner_places":crate::control_transformer::CONTROL_REFINER_PLACES,
            "context_dtype":"F32","embedder_quantized":false}),
        )
    } else {
        None
    };
    Ok(
        serde_json::json!({"schema":"z_image_configured_overlay_semantics_v1","adapters":adapters,"control":control,"pid":pid,
            "load_quantization":{"bits":if lazy_parent_projections.is_empty() {None} else {load_quantize},"lazy_parent_projections":lazy_parent_projections}}),
    )
}

/// Known logical source parents of the actual DiT load-time pack. The returned bytes are a
/// non-subtractive source-owner upper only; this does not complete the load/first-use profile.
/// Already packed leaves contribute no conversion parents, even in a mixed component.
fn configured_z_quantization_parents(
    headers: &std::collections::BTreeMap<String, mlx_gen::gen_core::SafetensorsTensorHeader>,
    cfg: &crate::transformer::ZImageTransformerConfig,
    bits: Option<i32>,
) -> Result<Vec<(String, u64)>> {
    let Some(bits) = bits else {
        return Ok(Vec::new());
    };
    let source = crate::quantum_pricing::Component {
        files: Vec::new(),
        headers: headers.values().cloned().collect(),
    };
    let targets = crate::transformer::adapter_header_targets(cfg, true)
        .into_iter()
        .map(|(_, header)| (header, false))
        .collect::<Vec<_>>();
    let (_, conversions) =
        source.load_quantized_with_bias(&targets, bits, crate::quant::dit_quantization_has_bias)?;
    conversions
        .into_iter()
        .map(|(path, old, _, casts)| {
            Ok((
                path,
                old.checked_add(casts).ok_or_else(|| {
                    mlx_gen::Error::Unsupported(
                        "quantization parent ownership exceeds byte range".into(),
                    )
                })?,
            ))
        })
        .collect()
}

fn configured_z_adapter_facts(
    spec: &mlx_gen::gen_core::LoadSpec,
    headers: &std::collections::BTreeMap<String, mlx_gen::gen_core::SafetensorsTensorHeader>,
    cfg: &crate::transformer::ZImageTransformerConfig,
    load_quantize: Option<i32>,
) -> Result<(
    serde_json::Value,
    Vec<(String, mlx_gen::adapters::facts::AdapterFacts)>,
)> {
    use mlx_gen::adapters::facts::linear_header_facts;
    let kohya = crate::transformer::adapter_header_targets(cfg, false)
        .into_iter()
        .map(|(path, _)| path)
        .collect::<Vec<_>>();
    let mut projections = std::collections::BTreeMap::new();
    for (path, header) in crate::transformer::adapter_header_targets(cfg, true) {
        projections.insert(
            path,
            linear_header_facts(
                headers,
                &header,
                mlx_gen::quant::DEFAULT_GROUP_SIZE,
                load_quantize,
            )?,
        );
    }
    mlx_gen::adapters::loader::configured_adapter_facts(
        &spec.adapters,
        &kohya,
        mlx_gen::adapters::DEFAULT_LYCORIS_DTYPE,
        |path| {
            let Some(canonical) = crate::transformer::canonical_adapter_path(cfg, path) else {
                return Ok(None);
            };
            Ok(projections
                .get(&canonical)
                .cloned()
                .map(|facts| (canonical, facts)))
        },
    )
}
