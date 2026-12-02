//! Load-exact Candle Wan TI2V-5B video memory-strategy contract (SC-19223).
//!
//! This route is intentionally narrow. It covers the real text-to-video path at 24 fps with no
//! conditioning, auxiliary components, or adapters; unsupported generator surfaces continue to
//! load without a contract so caller-side admission fails open. The loaded generator owns the
//! production contract and the registry resolves the same header-derived declaration. A separate
//! zero-byte identity exists only for weights-free catalog behavior checks.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::weightsmeta::Dtype;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts, MemoryCalibrationIdentity,
    MemoryContractSurfaceSelector, MemoryContractSurfaceTier, MemoryFormulaVariable,
    MemoryNumericTier, MemoryProviderContract, MemoryRequestScope, MemoryRunContext,
    MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport, OffloadPolicy, Precision, Quant,
    ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteCudaCapabilityMode, RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryDerivationMode, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RouteStagedResidencyMode, RouteSynchronizedPhaseRelease, WeightsSource,
};
use candle_gen::gen_core::{MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryMode};
use candle_gen::{CandleError, Result as CandleResult};

use crate::config::{
    TransformerConfig, DEFAULT_FPS, DEFAULT_FRAMES, MAX_AREA_5B, MIN_SIZE, MODEL_ID, SIZE_MULTIPLE,
};
use crate::MAX_WAN_FRAMES;

/// The **`bf16` / `Resident`** production cell of the Candle TI2V-5B ladder (SC-19223).
///
/// Retained byte-for-byte by [`production_calibration_fingerprint`]: this string is `pub` and has
/// been published since SC-19223, so it keeps naming exactly the cell it always named. Before
/// sc-22736 it named *every* tier at `Resident`, which is the defect that story closes — a q4 load
/// and a dense bf16 load published one identity, so an anchor measured under either priced both.
pub const CALIBRATION_FINGERPRINT_RESIDENT: &str =
    "sc-19223-wan2-2-ti2v-5b-candle-resident-load-v1";
/// The same production cell under [`OffloadPolicy::Sequential`]. Retained byte-for-byte for the
/// same reason as [`CALIBRATION_FINGERPRINT_RESIDENT`].
pub const CALIBRATION_FINGERPRINT_SEQUENTIAL: &str =
    "sc-19223-wan2-2-ti2v-5b-candle-sequential-load-v1";
/// The tier the two retained strings above are folded into — the dense `Wan-AI/Wan2.2-TI2V-5B-
/// Diffusers` snapshot. Every other shipped tier (`SceneWorks/wan2.2-ti2v-5b-candle` q4 and q8)
/// mints its own string, so no packed cell can inherit the dense cell's identity.
pub const CALIBRATED_TIER: Option<Quant> = None;
/// Namespace every weights-free (registry-conformance) identity lives in.
///
/// No production string may start with this prefix — that is what keeps a fixture contract from
/// being mistaken for measured evidence of the cell it describes, and it is asserted directly.
const WEIGHTS_FREE_FINGERPRINT_PREFIX: &str = "sc-19223-wan2-2-ti2v-5b-candle-registry-";
/// The weights-free `bf16` / `Resident` cell, retained byte-for-byte for the same reason as the
/// production pair.
const STATIC_CALIBRATION_FINGERPRINT_RESIDENT: &str =
    "sc-19223-wan2-2-ti2v-5b-candle-registry-resident-v1";
/// The weights-free `bf16` / `Sequential` cell, retained byte-for-byte.
const STATIC_CALIBRATION_FINGERPRINT_SEQUENTIAL: &str =
    "sc-19223-wan2-2-ti2v-5b-candle-registry-sequential-v1";

pub const DECODE_OVERLAP: u32 = 64;
/// Every production candidate is below Wan's 480-pixel minimum side, so selecting rung 2 always
/// exercises the spatial tiler instead of silently falling through to the automatic single pass.
pub const DECODE_TILE_EDGES: &[u32] = &[448, 384, 320, 256, 192];
const PACK_GROUP_SIZE: usize = crate::candle_tier_build::TIER_GROUP_SIZE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct NumericAssets {
    facts: MemoryAssetFacts,
    tier: MemoryNumericTier,
    /// Whether the artifact on disk **proved** `tier` rather than merely being priced consistently
    /// with it (sc-22736). Only a proven tier may be turned into a calibration identity; see
    /// [`production_calibration_identity`].
    tier_proven: bool,
}

/// A transformer artifact's resident pricing together with its tier proof (sc-22736).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct TransformerAssets {
    /// Resident bytes of the representation the Wan loader materializes.
    bytes: u64,
    /// The tier that representation is in: `None` dense, `Some(quant)` affine-packed.
    tier: Option<Quant>,
    /// Whether the ARTIFACT proved that tier. `false` only for a dense transformer whose
    /// `transformer/quantize_config.json` is present but unreadable or self-inconsistent: the Wan
    /// loader never opens that file (it packed-detects from the `.scales`/`.biases` companions,
    /// `lib.rs`), so the dense pricing is still exact and the load is unaffected — but the artifact
    /// has stopped describing itself, so no identity may be published off it.
    tier_proven: bool,
}

fn checked_sum(label: &str, values: impl IntoIterator<Item = u64>) -> gen_core::Result<u64> {
    gen_core::checked_byte_total(MODEL_ID, &format!("{label} resident"), values)
}

fn tensor_elements(
    component: &str,
    tensor: &gen_core::weightsmeta::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    let elements = tensor.shape.iter().try_fold(1_u64, |total, &dimension| {
        let dimension = u64::try_from(dimension).map_err(|_| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: {component} tensor {} has an unrepresentable dimension",
                tensor.name
            ))
        })?;
        total.checked_mul(dimension).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: {component} tensor {} element count overflows u64",
                tensor.name
            ))
        })
    })?;
    let stored = elements
        .checked_mul(tensor.dtype.size() as u64)
        .ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: {component} tensor {} stored byte count overflows u64",
                tensor.name
            ))
        })?;
    if stored != tensor.data_bytes {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: {component} tensor {} declares {} bytes but its dtype/shape require {stored}",
            tensor.name, tensor.data_bytes
        )));
    }
    Ok(elements)
}

fn component_headers(
    path: &Path,
    component: &str,
) -> gen_core::Result<Vec<gen_core::weightsmeta::SafetensorsTensorHeader>> {
    // Mirror `component_vb` exactly: only direct, non-hidden children selected by the shared
    // lexical shard resolver participate, and later shards win duplicate tensor keys. The generic
    // weightsmeta directory helper is intentionally recursive and therefore is not load-exact for
    // this provider.
    let files = candle_gen::sorted_safetensors(path, component).map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: {component} is not a complete safetensors component at {}: {error}",
            path.display()
        ))
    })?;
    let mut by_name = BTreeMap::new();
    for file in files {
        if !std::fs::metadata(&file)
            .map_err(|error| {
                gen_core::Error::Unsupported(format!(
                    "{MODEL_ID}: {component} shard {} is unreadable: {error}",
                    file.display()
                ))
            })?
            .is_file()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: {component} shard {} is not a file",
                file.display()
            )));
        }
        let headers =
            gen_core::weightsmeta::safetensors_path_tensor_headers(&file).map_err(|error| {
                gen_core::Error::Unsupported(format!(
                    "{MODEL_ID}: {component} shard {} is not header-readable: {error}",
                    file.display()
                ))
            })?;
        for tensor in headers {
            by_name.insert(tensor.name.clone(), tensor);
        }
    }
    let headers = by_name.into_values().collect::<Vec<_>>();
    if headers.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: {component} has no tensors at {}",
            path.display()
        )));
    }
    for tensor in &headers {
        tensor_elements(component, tensor)?;
    }
    Ok(headers)
}

fn projected_dense_component_bytes(
    path: &Path,
    component: &str,
    float_bytes: u64,
) -> gen_core::Result<u64> {
    let headers = component_headers(path, component)?;
    if let Some(tensor) = headers.iter().find(|tensor| {
        is_packed_leaf(&tensor.name)
            || (tensor.dtype == Dtype::U32 && tensor.name.ends_with(".weight"))
    }) {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated {component} is dense, but {} is an affine-packed tensor leaf",
            tensor.name
        )));
    }
    headers.iter().try_fold(0_u64, |total, tensor| {
        // FP8 posture: `is_float` excludes `F8_E4M3`, so a scaled-fp8 component is refused here
        // rather than priced at `float_bytes`. That is deliberate — the calibrated route is the
        // snapshot directory (`validate_contract_route`), whose loader casts float storage to the
        // compute dtype; the ComfyUI scaled-fp8 seam in `crate::comfyui` dequantizes through its own
        // `.scale_weight` companions and is a different, uncalibrated route.
        if !tensor.is_float() {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: calibrated dense {component} tensor {} must use a floating source dtype; the loader would cast {:?} to its resident compute dtype",
                tensor.name, tensor.dtype
            )));
        }
        let bytes = tensor_elements(component, tensor)?
            .checked_mul(float_bytes)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{MODEL_ID}: {component} tensor {} projected byte count overflows u64",
                    tensor.name
                ))
            })?;
        total.checked_add(bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: {component} projected resident byte total overflows u64"
            ))
        })
    })
}

/// The transformer's packed tier and the stored-GGML width declaration (`bits` plus any
/// `overrides`, SW-7285) its `quantize_config.json` makes, resolved against that tier.
type PackedMarker = (Quant, candle_gen::quant::stored_ggml::StoredGgmlWidths);

fn packed_marker(transformer: &Path) -> gen_core::Result<Option<PackedMarker>> {
    let path = transformer.join("quantize_config.json");
    if !path.is_file() {
        return Ok(None);
    }
    let json: serde_json::Value =
        serde_json::from_slice(&candle_gen::gen_core::__model_input_reader!(
std::fs::read(&path),
"crates/media/candle-gen/candle-gen-wan/src/memory_strategy.rs::packed_marker::std::fs::read@11155",
ArtifactInput,
&path,
|__model_input_path| std::fs::read(__model_input_path)
)?)
        .map_err(|error| {
            gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: invalid transformer quantize_config.json at {}: {error}",
                path.display()
            ))
        })?;
    let bits = json.get("bits").and_then(serde_json::Value::as_u64);
    let group = json
        .get("quantization")
        .and_then(|value| value.get("group_size"))
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(PACK_GROUP_SIZE as u64);
    if group != PACK_GROUP_SIZE as u64 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: transformer packed marker declares group size {group}; the Wan loader consumes group {PACK_GROUP_SIZE}"
        )));
    }
    let quant = match bits {
        Some(4) => Quant::Q4,
        Some(8) => Quant::Q8,
        _ => {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: transformer packed marker must declare top-level bits 4 or 8"
            )))
        }
    };
    let widths = candle_gen::quant::stored_ggml::StoredGgmlWidths::declared(
        Some(&json),
        quant.bits() as usize,
    )
    .map_err(|error| {
        gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: transformer quantize_config.json at {}: {error}",
            path.display()
        ))
    })?;
    Ok(Some((quant, widths)))
}

fn is_packed_leaf(name: &str) -> bool {
    name.ends_with(".scales") || name.ends_with(".biases")
}

fn validate_packed_triple(
    base: &str,
    weight: &gen_core::weightsmeta::SafetensorsTensorHeader,
    scales: &gen_core::weightsmeta::SafetensorsTensorHeader,
    biases: &gen_core::weightsmeta::SafetensorsTensorHeader,
    quant: Quant,
) -> gen_core::Result<u64> {
    if weight.dtype != Dtype::U32 || weight.shape.len() != 2 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base}.weight must be rank-2 U32 codes"
        )));
    }
    // FP8 posture: an affine-packed grid's scales/biases are read as real floats, never as fp8
    // codes, so `is_float`'s exclusion of `F8_E4M3` is the intended refusal here.
    if !scales.is_float()
        || !biases.is_float()
        || scales.shape.len() != 2
        || biases.shape.len() != 2
        || scales.shape != biases.shape
        || scales.shape.first() != weight.shape.first()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base} scales/biases must be matching rank-2 floating grids with the code-row count"
        )));
    }
    let input = scales.shape[1]
        .checked_mul(PACK_GROUP_SIZE)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: packed transformer {base} logical input overflows usize"
            ))
        })?;
    let packed_width = weight.shape[1].checked_mul(32).ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base} code width overflows usize"
        ))
    })?;
    if input == 0 || !packed_width.is_multiple_of(input) {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base} has inconsistent code/scales geometry"
        )));
    }
    let packed_bits = packed_width.checked_div(input).ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base} has inconsistent code/scales geometry"
        ))
    })?;
    if packed_bits != quant.bits() as usize {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base} encodes Q{packed_bits}, but the sidecar declares Q{}",
            quant.bits()
        )));
    }
    let elements = u64::try_from(weight.shape[0])
        .ok()
        .and_then(|rows| {
            u64::try_from(input)
                .ok()
                .and_then(|cols| rows.checked_mul(cols))
        })
        .ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: packed transformer {base} logical element count overflows u64"
            ))
        })?;
    if !elements.is_multiple_of(32) {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: packed transformer {base} logical element count {elements} is not GGML block aligned"
        )));
    }
    // The real loader converts the affine source triple into resident GGML Q4_1 (20 bytes/32
    // elements) or Q8_0 (34 bytes/32 elements). The source codes/scales/biases are temporary and are
    // therefore not counted a second time.
    let block_bytes = match quant {
        Quant::Q4 => 20_u64,
        Quant::Q8 => 34_u64,
        Quant::Nvfp4 => {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: NVFP4 is not a Wan affine-packed tier"
            )))
        }
        Quant::Fp8Rowwise => {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: FP8 rowwise is not a Wan affine-packed tier"
            )))
        }
    };
    (elements / 32).checked_mul(block_bytes).ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{MODEL_ID}: packed transformer {base} resident byte count overflows u64"
        ))
    })
}

/// Resident bytes of a **dense** transformer: every leaf cast to the loader's bf16 compute dtype.
fn dense_transformer_bytes(
    tensors: &BTreeMap<String, gen_core::weightsmeta::SafetensorsTensorHeader>,
) -> gen_core::Result<u64> {
    tensors.values().try_fold(0_u64, |total, tensor| {
        // FP8 posture: `is_float` excludes `F8_E4M3`, so a scaled-fp8 DiT is refused instead of
        // being priced at the bf16 width its `.scale_weight` companions would only reach through
        // the separate `crate::comfyui` dequant seam.
        if !tensor.is_float() {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: calibrated dense transformer tensor {} must use a floating source dtype; the loader would cast {:?} to bf16",
                tensor.name, tensor.dtype
            )));
        }
        let bytes = tensor_elements("transformer", tensor)?
            .checked_mul(2)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{MODEL_ID}: transformer projected byte count overflows u64"
                ))
            })?;
        total.checked_add(bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: transformer resident byte total overflows u64"
            ))
        })
    })
}

fn transformer_assets(root: &Path) -> gen_core::Result<TransformerAssets> {
    let path = root.join("transformer");
    let headers = component_headers(&path, "transformer")?;
    let tensors = headers
        .into_iter()
        .map(|tensor| (tensor.name.clone(), tensor))
        .collect::<BTreeMap<_, _>>();
    // A Candle-native GGML tier's stored block weights (SW-7285) are packed leaves too.
    let carries_packed_leaves = tensors.values().any(|tensor| {
        is_packed_leaf(&tensor.name)
            || (tensor.name.ends_with(".weight")
                && (tensor.dtype == Dtype::U32 || tensor.is_stored_ggml_block()))
    });

    let marker = match packed_marker(&path) {
        Ok(marker) => marker,
        // sc-22736: an unreadable or self-inconsistent marker beside a transformer that carries no
        // packed leaves cannot change what the loader materializes — the Wan loader never opens
        // `quantize_config.json`, it packed-detects from the `.scales`/`.biases` companions — so the
        // dense pricing stays exact and the LOAD is untouched. What is lost is the artifact's own
        // account of itself, so the tier is left UNPROVEN and the identity is withheld rather than
        // the contract read failing. A transformer that *does* carry packed leaves is a different
        // case: the marker is load-bearing for pricing the triples, so it stays a hard error and
        // `contract_for_loaded` turns that into `Ok(None)` — fail-closed, still fail-open for the
        // load.
        Err(_) if !carries_packed_leaves => {
            return Ok(TransformerAssets {
                bytes: dense_transformer_bytes(&tensors)?,
                tier: None,
                tier_proven: false,
            });
        }
        Err(error) => return Err(error),
    };

    let Some((quant, widths)) = marker else {
        if carries_packed_leaves {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: dense transformer contains affine-packed leaves without a valid quantize_config.json"
            )));
        }
        return Ok(TransformerAssets {
            bytes: dense_transformer_bytes(&tensors)?,
            tier: None,
            tier_proven: true,
        });
    };

    for tensor in tensors
        .values()
        .filter(|tensor| is_packed_leaf(&tensor.name))
    {
        let suffix = if tensor.name.ends_with(".scales") {
            ".scales"
        } else {
            ".biases"
        };
        let base = tensor.name.strip_suffix(suffix).expect("suffix checked");
        if !tensors.contains_key(&format!("{base}.weight")) {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: transformer has orphan packed leaf {}",
                tensor.name
            )));
        }
    }

    let mut packed_bases = BTreeSet::new();
    let mut packed_bytes = 0_u64;
    // Stored GGML block projections (SW-7285): built as published, resident at their own stored
    // bytes (a declared Q8_0 override included), at a width the marker declares (`bits` or an
    // override, the shared rule), and never also carrying an affine triple.
    widths.admit_headers(tensors.values()).map_err(|error| {
        gen_core::Error::Unsupported(format!("{MODEL_ID}: transformer: {error}"))
    })?;
    for weight in tensors
        .values()
        .filter(|tensor| tensor.name.ends_with(".weight") && tensor.is_stored_ggml_block())
    {
        let base = weight.name.strip_suffix(".weight").expect("suffix checked");
        if tensors.contains_key(&format!("{base}.scales"))
            || tensors.contains_key(&format!("{base}.biases"))
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: stored GGML transformer weight {base} is not a block weight stored \
                 one way"
            )));
        }
        packed_bytes = packed_bytes.checked_add(weight.data_bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: packed transformer resident byte total overflows u64"
            ))
        })?;
        packed_bases.insert(base.to_owned());
    }
    for weight in tensors
        .values()
        .filter(|tensor| tensor.name.ends_with(".weight") && tensor.shape.len() == 2)
    {
        let base = weight.name.strip_suffix(".weight").expect("suffix checked");
        let scales = tensors.get(&format!("{base}.scales"));
        let biases = tensors.get(&format!("{base}.biases"));
        let (Some(scales), Some(biases)) = (scales, biases) else {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: packed transformer has an unpacked or partial rank-2 weight {base}"
            )));
        };
        packed_bytes = packed_bytes
            .checked_add(validate_packed_triple(base, weight, scales, biases, quant)?)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{MODEL_ID}: packed transformer resident byte total overflows u64"
                ))
            })?;
        packed_bases.insert(base.to_owned());
    }
    if packed_bases.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: transformer quantization marker has no packed rank-2 weights"
        )));
    }

    let dense_bytes = tensors.values().try_fold(0_u64, |total, tensor| {
        if is_packed_leaf(&tensor.name) {
            return Ok(total);
        }
        if let Some(base) = tensor.name.strip_suffix(".weight") {
            if packed_bases.contains(base) {
                return Ok(total);
            }
        }
        if tensor.dtype == Dtype::U32 && tensor.name.ends_with(".weight") {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: transformer contains unaccounted packed weight {}",
                tensor.name
            )));
        }
        // FP8 posture: `is_float` excludes `F8_E4M3`, so the only non-float storage a packed
        // transformer may retain is the U32 code grid accounted above — a stray fp8 leaf is refused.
        if !tensor.is_float() {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: packed transformer ordinary tensor {} must use a floating source dtype; only an exact packed triple may retain U32 codes",
                tensor.name
            )));
        }
        let bytes = tensor_elements("transformer", tensor)?
            .checked_mul(2)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{MODEL_ID}: transformer projected byte count overflows u64"
                ))
            })?;
        total.checked_add(bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{MODEL_ID}: transformer resident byte total overflows u64"
            ))
        })
    })?;
    Ok(TransformerAssets {
        bytes: checked_sum("transformer", [packed_bytes, dense_bytes])?,
        tier: Some(quant),
        tier_proven: true,
    })
}

fn validate_contract_route(spec: &LoadSpec) -> gen_core::Result<&Path> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory admission requires the snapshot directory used by the loader"
        )));
    };
    if spec.load_shape != LoadShape::EagerMaterialization {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: the provider has no deferred block loader; calibrated admission requires EagerMaterialization"
        )));
    }
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: the calibrated Candle route uses the provider-native bf16 tier"
        )));
    }
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.adapters.is_empty()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory admission covers the plain TI2V-5B route without controls, PiD, external components, or adapters"
        )));
    }
    Ok(root)
}

fn production_assets(
    spec: &LoadSpec,
    dit_source: &crate::DitSource,
) -> gen_core::Result<NumericAssets> {
    let root = validate_contract_route(spec)?;
    if let crate::DitSource::NativeGguf(path) = dit_source {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: the native-GGUF DiT source at {} has no calibrated memory contract",
            path.display()
        )));
    }
    let conditioning_bytes =
        projected_dense_component_bytes(&root.join("text_encoder"), "text_encoder", 2)?;
    let transformer = transformer_assets(root)?;
    let decoder_bytes = projected_dense_component_bytes(&root.join("vae"), "vae", 4)?;
    let base_bytes = checked_sum(
        "base model",
        [conditioning_bytes, transformer.bytes, decoder_bytes],
    )?;
    Ok(NumericAssets {
        facts: MemoryAssetFacts {
            base_bytes,
            conditioning_bytes,
            transformer_bytes: transformer.bytes,
            decoder_bytes,
            overlay_bytes: 0,
        },
        tier: MemoryNumericTier {
            precision: Precision::Bf16,
            quant: transformer.tier,
            component_precision_floors: &[],
        },
        tier_proven: transformer.tier_proven,
    })
}

const fn policy_label(policy: OffloadPolicy) -> &'static str {
    match policy {
        OffloadPolicy::Resident => "resident",
        OffloadPolicy::Sequential => "sequential",
    }
}

/// Label of a Wan numeric tier. Total over `Option<Quant>` so the weights-free namespace can name
/// every selector the registry may hand it; [`production_calibration_fingerprint`] refuses the
/// tiers this family does not ship rather than relying on this label to be partial.
const fn tier_label(quant: Option<Quant>) -> &'static str {
    Quant::tier_label(quant)
}

/// **The production calibration TABLE, keyed on `(tier, offload_policy)` — not the binding.**
///
/// Only `production_calibration_identity`, which proves the tier against the artifact on disk
/// first, may turn one of these strings into a contract identity. Calling this function with a tier
/// nobody has read off `transformer/` produces a string for a cell that was never loaded, which is
/// exactly the defect sc-22736 closes; it is `pub` so a measurement harness can *name* a cell, never
/// so a caller can mint one.
///
/// `candle-gen-wan` serves exactly one provider (`config::MODEL_ID`), and the route axis is already
/// pinned by `validate_contract_route` (snapshot directory, `EagerMaterialization`, `Bf16`, no
/// controls/adapters/components), so `(tier, policy)` is the whole key. The load shape is carried
/// separately by [`MemoryCalibrationIdentity::load_shape`].
///
/// The two SC-19223 strings are folded into the [`CALIBRATED_TIER`] (`bf16`) cell **byte-identical**
/// — they are `pub`, published, and named the dense cell all along. `Nvfp4` gets no production
/// string: no Wan artifact can prove it (`validate_packed_triple` refuses it), so there is no cell
/// to name.
pub fn production_calibration_fingerprint(
    tier: Option<Quant>,
    policy: OffloadPolicy,
) -> Option<String> {
    if tier == Some(Quant::Nvfp4) {
        return None;
    }
    Some(
        MEMORY_PROFILE
            .fingerprint?
            .render(policy_label(policy), tier_label(tier)),
    )
}

/// The Candle Wan 2.2 TI2V-5B memory profile (sc-27307): this route's plain text-to-video gate
/// inside the shared pipeline, the `(tier, policy)` fingerprint spelling, and the snapshot-guarded
/// architecture facts. The registry resolves its weights-free tier through
/// [`REGISTERED_MEMORY_PROFILE`].
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    gates: gen_core::MemoryProfileGates::within(route_gate),
    fingerprint: Some(gen_core::MemoryFingerprintTable {
        // The table's route axis carries the offload policy: one provider, keyed `(tier, policy)`.
        template: "sc-19223-wan2-2-ti2v-5b-candle-{tier}-{route}-load-v1",
        routes: &[],
        // The two SC-19223 strings, folded into the [`CALIBRATED_TIER`] (`bf16`) cell byte-identical.
        pins: &[
            gen_core::MemoryFingerprintPin {
                route: policy_label(OffloadPolicy::Resident),
                tier: tier_label(CALIBRATED_TIER),
                fingerprint: CALIBRATION_FINGERPRINT_RESIDENT,
            },
            gen_core::MemoryFingerprintPin {
                route: policy_label(OffloadPolicy::Sequential),
                tier: tier_label(CALIBRATED_TIER),
                fingerprint: CALIBRATION_FINGERPRINT_SEQUENTIAL,
            },
        ],
    }),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

/// The weights-free registry-conformance TABLE: the same `(tier, policy)` coordinate inside the
/// isolated [`WEIGHTS_FREE_FINGERPRINT_PREFIX`] namespace, which no production string can enter.
///
/// A registry fixture describes a load that never happened, so it must never be mistakable for
/// measured evidence of the cell it names. The two SC-19223 `-registry-` strings are folded into the
/// [`CALIBRATED_TIER`] cell byte-identical, and the packed tiers get distinct siblings so the
/// weights-free surface is per-tier too — otherwise a fixture handshake minted for one tier would
/// satisfy a contract built for another.
#[cfg(test)]
fn weights_free_calibration_fingerprint(tier: Option<Quant>, policy: OffloadPolicy) -> String {
    if tier == CALIBRATED_TIER {
        return match policy {
            OffloadPolicy::Resident => STATIC_CALIBRATION_FINGERPRINT_RESIDENT,
            OffloadPolicy::Sequential => STATIC_CALIBRATION_FINGERPRINT_SEQUENTIAL,
        }
        .to_owned();
    }
    format!(
        "{WEIGHTS_FREE_FINGERPRINT_PREFIX}{}-{}-v1",
        tier_label(tier),
        policy_label(policy)
    )
}

/// **The BINDING**: the production identity a load may publish, bound to the artifact on disk.
///
/// `assets` came out of [`production_assets`], which read the transformer's own headers and its
/// `quantize_config.json` and cross-checked the two against each other
/// (`transformer_assets` → `validate_packed_triple`). Three things withhold the identity, and none
/// of them fails the contract read or the load:
///
/// 1. **An unproven tier.** A dense transformer whose marker file is unreadable or self-inconsistent
///    still prices exactly (the loader never reads that file), so the contract and its asset facts
///    stay publishable — but the artifact no longer describes itself, so it may not be named.
///    This is the `.ok()?`-shaped fail-closed the merged precedent uses.
/// 2. **Request/artifact disagreement.** `LoadSpec::quantize` is a **no-op** for this loader: Wan
///    tiers ship pre-quantized and are packed-detected from disk, never requantized at load
///    (`lib.rs`, sc-10025). So a spec that asks for q8 over a q4 snapshot still LOADS, and refusing
///    the whole contract there would drop admission entirely for a load that runs. What is wrong is
///    only the *claim*: the caller believes it opened a cell no anchor measured under that belief.
///    The identity is therefore withheld while the artifact-derived facts are still published —
///    the same posture as `mlx-gen-sd3`'s `artifact_tier != spec.quantize` return.
/// 3. **A tier this family ships no anchor for** (`Nvfp4`), which the table itself refuses.
fn production_calibration_identity(
    spec: &LoadSpec,
    assets: &NumericAssets,
) -> Option<MemoryCalibrationIdentity> {
    if !assets.tier_proven || spec.quantize != assets.tier.quant {
        return None;
    }
    production_calibration_fingerprint(assets.tier.quant, spec.offload_policy)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

const WAN_TI2V_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const WAN_TI2V_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
];
const WAN_TI2V_SURFACE_SELECTORS: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q8,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
];
const WAN_TI2V_WEIGHTS_FREE_PINS: &[(&str, &str)] = &[
    ("bf16:resident", STATIC_CALIBRATION_FINGERPRINT_RESIDENT),
    ("bf16:sequential", STATIC_CALIBRATION_FINGERPRINT_SEQUENTIAL),
];

/// Declarative [`RouteMemoryContractSpec`] for Candle `wan2_2_ti2v_5b` (`SW-7013`).
pub(crate) fn ti2v_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Custom(WAN_TI2V_SURFACE_SELECTORS),
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: WAN_TI2V_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::EagerOnly,
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: WAN_TI2V_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "sc-19223-wan2-2-ti2v-5b-candle-registry-{tier}-{policy}-v1",
                route_label: "",
                pins: WAN_TI2V_WEIGHTS_FREE_PINS,
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: false,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let dit = TransformerConfig::ti2v_5b();
    let vae = crate::config::VaeConfig::ti2v_5b();
    let tiling = crate::Ti2vProviderVae::VAE_TILING;
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_heads),
        // `head_dim` is declared by the preset itself (`dim == num_heads * head_dim` = 3072), so it
        // is read rather than re-derived from the product.
        head_dim: af::declared(dit.head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        // `patch` is `(p_t, p_h, p_w) = (1, 2, 2)`; the spatial entry is the axis this fact names.
        patch_size: af::declared(dit.patch.1),
        // The z48 VAE's own `z_dim` is the encoder's declaration of what it produces; the DiT's
        // `in_channels` is the consumer's view of the same 48 channels.
        latent_channels: af::declared(vae.z_dim),
        vae_spatial_scale: u32::try_from(tiling.spatial_scale)
            .ok()
            .filter(|scale| *scale != 0),
        vae_temporal_scale: u32::try_from(tiling.temporal_scale)
            .ok()
            .filter(|scale| *scale != 0),
        // The 5B DiT runs bf16 unconditionally (`lib.rs: DIT_DTYPE`), so this is the activation
        // width actually materialized rather than a memory-model literal.
        activation_dtype_width: af::dtype_width(crate::DIT_DTYPE),
    }
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

fn production_contract_and_tier(
    spec: &LoadSpec,
    dit_source: &crate::DitSource,
) -> gen_core::Result<(MemoryProviderContract, MemoryNumericTier)> {
    let assets = production_assets(spec, dit_source)?;
    let calibration = production_calibration_identity(spec, &assets);
    let contract = crate::route_ti2v().derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        RouteMemoryRuntimeFacts {
            asset_facts: assets.facts,
            calibration_override: Some(calibration),
            ..Default::default()
        },
    )?;
    Ok((contract, assets.tier))
}

pub(crate) fn ti2v_runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let assets = production_assets(spec, &crate::DitSource::from_environment())?;
    let calibration = production_calibration_identity(spec, &assets);
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: assets.facts,
        calibration_override: Some(calibration),
        ..Default::default()
    })
}

pub fn memory_strategy_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    production_contract_and_tier(spec, &crate::DitSource::from_environment())
        .map(|(contract, _)| contract)
}

#[cfg(any(feature = "cuda", test))]
pub(crate) fn contract_for_loaded(
    spec: &LoadSpec,
    dit_source: &crate::DitSource,
) -> gen_core::Result<Option<(MemoryProviderContract, MemoryNumericTier)>> {
    // Unsupported or unprovable surfaces remain usable through the historical generator path but
    // intentionally expose no admission contract. This is the provider-side fail-open boundary.
    Ok(production_contract_and_tier(spec, dit_source).ok())
}

#[cfg(test)]
pub(crate) fn weights_free_memory_strategy_contract(
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    crate::route_ti2v().weights_free_memory_contract(spec)
}

/// Whether `contract` came from the weights-free registry surface.
///
/// Detected on the isolated namespace rather than on an enumerated pair of strings (sc-22736): the
/// weights-free table is now per-tier, and an enumeration would silently stop recognising the packed
/// cells the moment they were added — sending a fixture contract down `resolved_numeric_tier`, which
/// has no artifact to read.
fn fixture_contract(contract: &MemoryProviderContract) -> bool {
    contract.calibration.as_ref().is_some_and(|identity| {
        identity
            .fingerprint
            .starts_with(WEIGHTS_FREE_FINGERPRINT_PREFIX)
    })
}

fn resolved_numeric_tier(spec: &LoadSpec) -> gen_core::Result<MemoryNumericTier> {
    production_assets(spec, &crate::DitSource::from_environment()).map(|assets| assets.tier)
}

fn registered_tier(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    if fixture_contract(contract) {
        if spec.quantize == Some(Quant::Nvfp4) {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: NVFP4 is not a Wan affine-packed tier"
            )));
        }
        return Ok(MemoryNumericTier {
            precision: Precision::Bf16,
            quant: spec.quantize,
            component_precision_floors: &[],
        });
    }
    resolved_numeric_tier(spec)
}

fn validate_decode(edge: Option<u32>, overlap: Option<u32>) -> gen_core::Result<()> {
    candle_gen::request_scope::validate_r2_decode_domain(
        MODEL_ID,
        &gen_core::WAN_VAE22_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        edge,
        overlap,
    )
}

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    if context.mode.as_key() != "text_to_video"
        || context.geometry.reference_count != 0
        || context.has_reference
        || context.use_pid
        || context.has_phases
        || context.overlay.is_some()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory route is plain, single-phase text_to_video without references, PiD, or overlays"
        )));
    }
    let geometry = context.geometry;
    let area = u64::from(geometry.width) * u64::from(geometry.height);
    if geometry.batch != 1
        || !(MIN_SIZE..=1280).contains(&geometry.width)
        || !(MIN_SIZE..=1280).contains(&geometry.height)
        || !geometry.width.is_multiple_of(SIZE_MULTIPLE)
        || !geometry.height.is_multiple_of(SIZE_MULTIPLE)
        || area > MAX_AREA_5B as u64
        || geometry.frames == 0
        || geometry.frames as usize > MAX_WAN_FRAMES
        || !((geometry.frames - 1).is_multiple_of(4))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: unsupported calibrated geometry {}x{}x{} frames={}",
            geometry.width, geometry.height, geometry.batch, geometry.frames
        )));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        validate_decode(
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

pub(crate) fn safety_check(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, loaded_tier)
}

pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&REGISTERED_MEMORY_PROFILE, spec, contract, context)
}

/// The registry's profile: [`MEMORY_PROFILE`] with the weights-free tier [`registered_tier`]
/// reads off the contract (the registry fixture vs a real snapshot).
const REGISTERED_MEMORY_PROFILE: gen_core::ProviderMemoryProfile =
    gen_core::ProviderMemoryProfile {
        tier: gen_core::MemoryProfileTier::Resolved(registered_tier),
        ..MEMORY_PROFILE
    };

pub(crate) fn registered_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized()
        || !matches!(
            contract
                .capability(strategy)
                .map(|capability| &capability.support),
            Some(MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        registered_tier(spec, contract)?,
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("text_to_video".to_owned()),
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    context.geometry.width = 832;
    context.geometry.height = 480;
    context.geometry.frames = DEFAULT_FRAMES;
    let mut fixture = MemoryBehaviorFixture::new(context);
    fixture.request.prompt = "weights-free Wan memory behavior".to_owned();
    Ok(vec![fixture])
}

fn validate_t2v_request(request: &GenerationRequest) -> gen_core::Result<()> {
    if !request.conditioning.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory route requires empty T2V conditioning"
        )));
    }
    if request.enhance_prompt
        || request
            .extensions
            .ltx
            .as_ref()
            .is_some_and(|ltx| ltx.use_uncensored_enhancer)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory route does not include prompt enhancement"
        )));
    }
    if request.video_mode.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory route does not include video_mode variants"
        )));
    }
    if request.features.phases.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory route does not include multi-phase generation"
        )));
    }
    let fps = request.fps.unwrap_or(DEFAULT_FPS);
    if fps != DEFAULT_FPS {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated memory route requires exactly {DEFAULT_FPS} fps, got {fps}"
        )));
    }
    Ok(())
}

fn begin_with_device(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, loaded_tier)?;
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        MODEL_ID,
        device.clone(),
        context.geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        TransformerConfig::ti2v_5b().num_layers,
        |_use_pid, edge, overlap| validate_decode(Some(edge), Some(overlap)),
    )?;
    config.default_frames = DEFAULT_FRAMES;
    config.set_request_validator(validate_t2v_request);
    Ok(Some(Box::new(
        candle_gen::request_scope::CandleRequestScopeCore::with_outcome_cleanup(
            config,
            move |_| {
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
                )
                .map_err(gen_core::Error::from)
            },
        ),
    )))
}

fn prepare_with_device(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, loaded_tier)?;
    let lifetimes = gen_core::ComponentLifetimes::from_residency_surface(
        &crate::route_ti2v().structure.residency,
    );
    let sync_device = device.clone();
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        MODEL_ID, device, contract, context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_default_frames(DEFAULT_FRAMES)
    .with_transformer_blocks(TransformerConfig::ti2v_5b().num_layers)?
    .with_request_validator(validate_t2v_request);
    Ok(Some(plan.into_handle_with_action(move |_| {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
        )
        .map_err(gen_core::Error::from)
    })))
}

pub(crate) fn begin_request(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    begin_with_device(contract, loaded_tier, device, context)
}

pub(crate) fn prepare_execution(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_with_device(contract, loaded_tier, device, context)
}

pub(crate) fn registered_begin_request(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    gen_core::standard_begin_request(
        &REGISTERED_MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        registered_scope,
    )
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &REGISTERED_MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        registered_execution,
    )
}

fn registered_scope(
    _provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    begin_with_device(contract, loaded_tier, Device::Cpu, context)
}

fn registered_execution(
    _provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_with_device(contract, loaded_tier, Device::Cpu, context)
}

/// Validate and extract the selected rung-2 maximum tile edge from the actual request carrier.
/// Automatic legacy budgeted decode returns `None`; a selected rung returns `Some(cap)` and is
/// intersected with the live free-VRAM planner by [`crate::vae::WanVae`].
pub(crate) fn selected_decode_cap(request: &GenerationRequest) -> CandleResult<Option<u32>> {
    let Some(memory) = request.memory else {
        return Ok(None);
    };
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(CandleError::Msg(format!(
                "{MODEL_ID}: decode parameters were supplied without selecting bounded decode"
            )));
        }
        return Ok(None);
    }
    validate_decode(memory.decode_tile_edge, memory.decode_overlap)
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    Ok(memory.decode_tile_edge)
}

pub(crate) const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: memory_strategy_contract,
    safety_check: registered_safety_check,
};

pub(crate) const MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        begin_request: registered_begin_request,
    };

pub(crate) const fn memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: registered_prepare_execution,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use candle_gen::candle_core::{
        safetensors as candle_safetensors, DType as CandleDType, Tensor,
    };
    use candle_gen::gen_core::{
        AdapterKind, AdapterSpec, GenerationMemory, Generator, MemoryBudget, MemoryGeometry,
        MemoryMode, MemoryRunOutcome, MemoryStrategyParameters, PhaseObserver,
    };

    use super::*;

    fn write_component(
        root: &Path,
        name: &str,
        tensors: impl IntoIterator<Item = (&'static str, Tensor)>,
    ) {
        let dir = root.join(name);
        std::fs::create_dir_all(&dir).unwrap();
        write_shard(&dir.join("model.safetensors"), tensors);
    }

    /// SW-7285: a Candle-native GGML transformer (stored `U8 [out, in / 32, block_bytes]` blocks
    /// under the `bits` marker) prices each block at its stored bytes plus the bf16 residual, and
    /// is refused at the other width. Header-only.
    #[test]
    fn stored_ggml_transformer_assets_price_blocks_at_their_stored_bytes() {
        let cpu = candle_gen::candle_core::Device::Cpu;
        let tmp = tempfile::tempdir().unwrap();
        let u8s = |shape: &[usize]| Tensor::zeros(shape, CandleDType::U8, &cpu).unwrap();
        let norm = || Tensor::zeros(64, CandleDType::BF16, &cpu).unwrap();
        for (bits, block, other) in [(4, 20usize, 34usize), (8, 34, 20)] {
            let root = tmp.path().join(format!("q{bits}"));
            write_component(
                &root,
                "transformer",
                [
                    ("blocks.0.attn1.to_q.weight", u8s(&[64, 2, block])),
                    ("blocks.0.norm.weight", norm()),
                ],
            );
            std::fs::write(
                root.join("transformer/quantize_config.json"),
                format!(r#"{{"bits":{bits},"quantization":{{"bits":{bits},"storage":"ggml"}}}}"#),
            )
            .unwrap();
            let assets = transformer_assets(&root).unwrap();
            assert_eq!(assets.bytes, (64 * 2 * block + 64 * 2) as u64);
            assert_eq!(assets.tier.map(|q| q.bits()), Some(bits));
            write_component(
                &root,
                "transformer",
                [("blocks.0.attn1.to_q.weight", u8s(&[64, 2, other]))],
            );
            assert!(
                transformer_assets(&root).is_err(),
                "q{bits} marker, other blocks"
            );
        }
    }

    fn write_shard(path: &Path, tensors: impl IntoIterator<Item = (&'static str, Tensor)>) {
        let tensors = tensors
            .into_iter()
            .map(|(name, tensor)| (name.to_owned(), tensor))
            .collect::<HashMap<_, _>>();
        candle_safetensors::save(&tensors, path).unwrap();
    }

    fn fixture_root(quant: Option<Quant>) -> tempfile::TempDir {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        write_component(
            root,
            "text_encoder",
            [(
                "encoder.weight",
                Tensor::zeros((2, 3), CandleDType::F16, &Device::Cpu).unwrap(),
            )],
        );
        write_component(
            root,
            "vae",
            [(
                "decoder.weight",
                Tensor::zeros((2, 3), CandleDType::BF16, &Device::Cpu).unwrap(),
            )],
        );
        match quant {
            None => write_component(
                root,
                "transformer",
                [(
                    "proj.weight",
                    Tensor::zeros((2, 64), CandleDType::F32, &Device::Cpu).unwrap(),
                )],
            ),
            Some(quant @ (Quant::Q4 | Quant::Q8)) => {
                let code_cols = if quant == Quant::Q4 { 8 } else { 16 };
                write_component(
                    root,
                    "transformer",
                    [
                        (
                            "proj.weight",
                            Tensor::zeros((2, code_cols), CandleDType::U32, &Device::Cpu).unwrap(),
                        ),
                        (
                            "proj.scales",
                            Tensor::zeros((2, 1), CandleDType::F32, &Device::Cpu).unwrap(),
                        ),
                        (
                            "proj.biases",
                            Tensor::zeros((2, 1), CandleDType::F32, &Device::Cpu).unwrap(),
                        ),
                        (
                            "proj.bias",
                            Tensor::zeros(2, CandleDType::F32, &Device::Cpu).unwrap(),
                        ),
                        (
                            "patch_embedding.weight",
                            Tensor::zeros((2, 1, 1, 1, 1), CandleDType::F32, &Device::Cpu).unwrap(),
                        ),
                    ],
                );
                std::fs::write(
                    root.join("transformer/quantize_config.json"),
                    format!(
                        "{{\"bits\":{},\"quantization\":{{\"group_size\":64}}}}",
                        quant.bits()
                    ),
                )
                .unwrap();
            }
            Some(Quant::Nvfp4 | Quant::Fp8Rowwise) => unreachable!(),
        }
        temp
    }

    fn spec(root: &Path, quant: Option<Quant>) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_owned()));
        spec.quantize = quant;
        spec
    }

    fn fixture_context(
        spec: &LoadSpec,
        contract: &MemoryProviderContract,
        strategy: MemoryStrategy,
    ) -> MemoryRunContext {
        registered_valid_fixtures(spec, contract, strategy)
            .unwrap()
            .pop()
            .unwrap()
            .context
    }

    /// AC (epic SC-22657, E2): the TI2V-5B contract publishes the architecture axes of the config
    /// the loader actually instantiates, and the weights-free surface publishes none of them.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let temp = fixture_root(None);
        let spec = spec(temp.path(), None);
        let contract = memory_strategy_contract(&spec).unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // `TransformerConfig::ti2v_5b()`: 24 heads x 128 = dim 3072, 30 layers.
                attention_heads: Some(24),
                head_dim: Some(128),
                transformer_blocks: Some(30),
                // `patch = (1, 2, 2)`; the spatial (index 1) entry.
                patch_size: Some(2),
                // `VaeConfig::ti2v_5b().z_dim` — the z48 Wan 2.2 autoencoder.
                latent_channels: Some(48),
                // `Ti2vProviderVae::VAE_TILING == VaeTiling::WAN22`: x16 spatial, x4 causal temporal.
                vae_spatial_scale: Some(16),
                vae_temporal_scale: Some(4),
                // `lib.rs: DIT_DTYPE = DType::BF16`.
                activation_dtype_width: Some(2),
            }
        );
        assert!(contract.architecture_facts.has_declared_architecture_axis());
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The registry's weights-free surface names a sentinel that is not on disk: nothing about
        // the pipeline that would load has been resolved, so every axis stays absent.
        let weights_free_spec = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        let weights_free = weights_free_memory_strategy_contract(&weights_free_spec).unwrap();
        assert!(weights_free.architecture_facts.is_empty());

        // A14B (`t2v_14b` / `i2v_14b`, z16 VAE at x8 spatial) is a different generator with no
        // memory contract of its own, so this contract must not claim its geometry.
        assert_eq!(contract.provider_id, MODEL_ID);
    }

    #[test]
    fn contract_declares_only_the_three_real_wan_mechanisms() {
        let temp = fixture_root(None);
        let spec = spec(temp.path(), None);
        let contract = memory_strategy_contract(&spec).unwrap();
        gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();
        for implemented in [
            MemoryStrategy::Resident,
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
        ] {
            assert_eq!(
                contract.capability(implemented).unwrap().support,
                MemoryStrategySupport::Implemented
            );
        }
        for missing in [
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            assert_eq!(
                contract.capability(missing).unwrap().support,
                MemoryStrategySupport::Missing
            );
        }
        assert!(contract.formula.uses(MemoryFormulaVariable::FrameCount));
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_tile_edges,
            DECODE_TILE_EDGES
        );

        let tier = resolved_numeric_tier(&spec).unwrap();
        let resident = contract
            .representative_selection(MemoryStrategy::Resident, tier, false)
            .unwrap();
        let staged = contract
            .representative_selection(MemoryStrategy::StagedResidency, tier, false)
            .unwrap();
        let bounded = contract
            .representative_selection(MemoryStrategy::BoundedDecode, tier, false)
            .unwrap();
        assert_eq!(contract.generation_memory(&resident), None);
        assert_eq!(
            contract.generation_memory(&staged),
            Some(GenerationMemory {
                stage_residency: true,
                ..Default::default()
            })
        );
        let bounded = contract.generation_memory(&bounded).unwrap();
        assert!(!bounded.stage_residency);
        assert!(bounded.tile_vae_decode);
        assert_eq!(bounded.decode_tile_edge, Some(DECODE_TILE_EDGES[0]));
        assert_eq!(bounded.decode_overlap, Some(DECODE_OVERLAP));
    }

    #[test]
    fn dense_q4_and_q8_asset_facts_match_the_real_loaded_representations() {
        for (quant, transformer_bytes, base_bytes) in [
            (None, 256, 292),
            (Some(Quant::Q4), 88, 124),
            (Some(Quant::Q8), 144, 180),
        ] {
            let temp = fixture_root(quant);
            let spec = spec(temp.path(), quant);
            let (contract, tier) =
                production_contract_and_tier(&spec, &crate::DitSource::Snapshot).unwrap();
            assert_eq!(tier.precision, Precision::Bf16);
            assert_eq!(tier.quant, quant);
            assert_eq!(contract.asset_facts.conditioning_bytes, 12);
            assert_eq!(contract.asset_facts.transformer_bytes, transformer_bytes);
            assert_eq!(contract.asset_facts.decoder_bytes, 24);
            assert_eq!(contract.asset_facts.base_bytes, base_bytes);
            assert_eq!(contract.asset_facts.overlay_bytes, 0);
        }
    }

    #[test]
    fn asset_facts_use_the_loaders_direct_sorted_last_shard_wins_set() {
        let temp = fixture_root(None);
        let spec = spec(temp.path(), None);
        let baseline = memory_strategy_contract(&spec)
            .unwrap()
            .asset_facts
            .conditioning_bytes;

        let nested = temp.path().join("text_encoder/stale");
        std::fs::create_dir_all(&nested).unwrap();
        write_shard(
            &nested.join("zz.safetensors"),
            [(
                "encoder.weight",
                Tensor::zeros((20, 30), CandleDType::F32, &Device::Cpu).unwrap(),
            )],
        );
        assert_eq!(
            memory_strategy_contract(&spec)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            baseline,
            "nested stale shards are not in component_vb's load set"
        );

        write_shard(
            &temp.path().join("text_encoder/zz-last.safetensors"),
            [(
                "encoder.weight",
                Tensor::zeros((4, 5), CandleDType::F32, &Device::Cpu).unwrap(),
            )],
        );
        assert_eq!(
            memory_strategy_contract(&spec)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            40,
            "the lexically last direct shard must win duplicate keys like Candle mmap"
        );

        std::fs::create_dir(temp.path().join("text_encoder/bad.safetensors")).unwrap();
        assert!(memory_strategy_contract(&spec).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn asset_facts_follow_direct_file_symlinks_and_reject_directory_symlinks() {
        use std::os::unix::fs::symlink;

        let temp = fixture_root(None);
        let outside = temp.path().join("outside.safetensors");
        write_shard(
            &outside,
            [(
                "encoder.weight",
                Tensor::zeros((3, 7), CandleDType::F32, &Device::Cpu).unwrap(),
            )],
        );
        symlink(
            &outside,
            temp.path().join("text_encoder/zz-linked.safetensors"),
        )
        .unwrap();
        let spec = spec(temp.path(), None);
        assert_eq!(
            memory_strategy_contract(&spec)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            42
        );

        let directory = temp.path().join("outside-dir");
        std::fs::create_dir(&directory).unwrap();
        symlink(
            &directory,
            temp.path().join("text_encoder/zzz-dir.safetensors"),
        )
        .unwrap();
        assert!(memory_strategy_contract(&spec).is_err());
    }

    #[test]
    fn ordinary_non_float_leaves_never_publish_a_cast_underpriced_contract() {
        for component in ["text_encoder", "vae"] {
            let temp = fixture_root(None);
            write_component(
                temp.path(),
                component,
                [(
                    "ordinary.weight",
                    Tensor::zeros((2, 3), CandleDType::U8, &Device::Cpu).unwrap(),
                )],
            );
            assert!(memory_strategy_contract(&spec(temp.path(), None)).is_err());
        }

        let dense = fixture_root(None);
        write_component(
            dense.path(),
            "transformer",
            [(
                "proj.weight",
                Tensor::zeros((2, 64), CandleDType::U8, &Device::Cpu).unwrap(),
            )],
        );
        assert!(memory_strategy_contract(&spec(dense.path(), None)).is_err());

        let packed = fixture_root(Some(Quant::Q4));
        let mut tensors = HashMap::new();
        tensors.insert(
            "proj.weight".to_owned(),
            Tensor::zeros((2, 8), CandleDType::U32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "proj.scales".to_owned(),
            Tensor::zeros((2, 1), CandleDType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "proj.biases".to_owned(),
            Tensor::zeros((2, 1), CandleDType::F32, &Device::Cpu).unwrap(),
        );
        tensors.insert(
            "proj.bias".to_owned(),
            Tensor::zeros(2, CandleDType::U8, &Device::Cpu).unwrap(),
        );
        candle_safetensors::save(
            &tensors,
            packed.path().join("transformer/model.safetensors"),
        )
        .unwrap();
        assert!(memory_strategy_contract(&spec(packed.path(), Some(Quant::Q4))).is_err());

        // The official U32 code + floating affine grid remains admitted and is covered by the
        // exact q4/q8 byte goldens above.
        assert!(memory_strategy_contract(&spec(
            fixture_root(Some(Quant::Q4)).path(),
            Some(Quant::Q4)
        ))
        .is_ok());
    }

    #[test]
    fn packed_sidecar_and_header_mutations_remove_admission() {
        let temp = fixture_root(Some(Quant::Q4));
        let mut spec = spec(temp.path(), Some(Quant::Q4));
        assert!(memory_strategy_contract(&spec).is_ok());

        std::fs::write(
            temp.path().join("transformer/quantize_config.json"),
            r#"{"bits":8,"quantization":{"group_size":64}}"#,
        )
        .unwrap();
        assert!(memory_strategy_contract(&spec).is_err());
        assert!(contract_for_loaded(&spec, &crate::DitSource::Snapshot)
            .unwrap()
            .is_none());

        std::fs::write(
            temp.path().join("transformer/quantize_config.json"),
            r#"{"bits":4,"quantization":{"group_size":32}}"#,
        )
        .unwrap();
        assert!(memory_strategy_contract(&spec).is_err());

        // sc-22736: a request tier that disagrees with the artifact no longer removes ADMISSION —
        // `LoadSpec::quantize` is a no-op for this loader (the tier is packed-detected from disk and
        // never requantized at load, `lib.rs`/sc-10025), so the load runs and its artifact-derived
        // facts stay publishable. What is removed is the IDENTITY: see
        // `a_disagreeing_request_tier_withholds_the_identity_but_keeps_the_contract`.
        spec.quantize = Some(Quant::Q8);
        std::fs::write(
            temp.path().join("transformer/quantize_config.json"),
            r#"{"bits":4,"quantization":{"group_size":64}}"#,
        )
        .unwrap();
        let contract = memory_strategy_contract(&spec).unwrap();
        assert!(contract.calibration.is_none());
        let (_, tier) = contract_for_loaded(&spec, &crate::DitSource::Snapshot)
            .unwrap()
            .unwrap();
        assert_eq!(
            tier.quant,
            Some(Quant::Q4),
            "the tier on disk, not the knob"
        );
    }

    /// The shipped tiers of the Candle TI2V-5B route, in the order the SceneWorks catalog ships
    /// them: dense `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, then the packed
    /// `SceneWorks/wan2.2-ti2v-5b-candle` q4 and q8.
    const SHIPPED_TIERS: [Option<Quant>; 3] = [None, Some(Quant::Q4), Some(Quant::Q8)];
    const POLICIES: [OffloadPolicy; 2] = [OffloadPolicy::Resident, OffloadPolicy::Sequential];
    const LOAD_SHAPES: [LoadShape; 2] = [
        LoadShape::EagerMaterialization,
        LoadShape::DeferredMaterialization,
    ];

    fn cell_spec(
        root: &Path,
        quant: Option<Quant>,
        policy: OffloadPolicy,
        shape: LoadShape,
    ) -> LoadSpec {
        let mut load = spec(root, quant);
        load.offload_policy = policy;
        load.load_shape = shape;
        load
    }

    /// sc-22736 (epic sc-22723, E1 measurable): every (tier x offload policy x load shape) cell this
    /// route can reach publishes its OWN production identity, and the weights-free surface publishes
    /// a per-cell string from a namespace production can never enter.
    ///
    /// Before this, `calibration_fingerprint` matched on `(fixture, offload_policy)` only, so all
    /// three shipped tiers collapsed onto two strings: a q4 anchor priced the bf16 cell and vice
    /// versa. The set is gathered into a `BTreeSet` and sized against a DERIVED count so adding a
    /// tier to `SHIPPED_TIERS` cannot be satisfied by a table that replays an existing string.
    ///
    /// *Mutations this kills:* dropping the tier from the table key (the three tiers would collide
    /// on one string per policy); dropping the policy from the key; replaying a packed tier's string
    /// on the dense cell; letting the weights-free table hand out a production string (the disjoint
    /// and prefix assertions); letting the weights-free table collapse its packed cells onto the
    /// retained `-registry-` pair; and publishing a deferred cell this provider has no block loader
    /// for.
    #[test]
    fn every_reachable_cell_publishes_its_own_identity() {
        let mut production = BTreeSet::new();
        let mut weights_free = BTreeSet::new();
        let mut admitted = 0_usize;
        for quant in SHIPPED_TIERS {
            let temp = fixture_root(quant);
            for policy in POLICIES {
                for load_shape in LOAD_SHAPES {
                    let load = cell_spec(temp.path(), quant, policy, load_shape);
                    if load_shape == LoadShape::DeferredMaterialization {
                        // No deferred block loader: the contract read itself is refused, so the cell
                        // does not exist to be named.
                        assert!(
                            production_contract_and_tier(&load, &crate::DitSource::Snapshot)
                                .is_err()
                        );
                        assert!(weights_free_memory_strategy_contract(&load).is_err());
                        continue;
                    }

                    let (contract, tier) =
                        production_contract_and_tier(&load, &crate::DitSource::Snapshot).unwrap();
                    assert_eq!(tier.quant, quant);
                    let identity = contract
                        .calibration
                        .as_ref()
                        .unwrap_or_else(|| panic!("{quant:?} {policy:?} publishes an identity"));
                    assert_eq!(
                        identity.fingerprint,
                        production_calibration_fingerprint(quant, policy).unwrap(),
                        "the contract publishes the table's own cell"
                    );
                    assert_eq!(identity.load_shape, load_shape);
                    assert!(!identity
                        .fingerprint
                        .starts_with(WEIGHTS_FREE_FINGERPRINT_PREFIX));
                    assert!(
                        production.insert(identity.fingerprint.clone()),
                        "{quant:?} {policy:?} replays another cell's identity: {}",
                        identity.fingerprint
                    );
                    assert!(contract.conformance_errors().is_empty());

                    let free = weights_free_memory_strategy_contract(&load).unwrap();
                    let free_identity = free.calibration.as_ref().unwrap();
                    assert!(free_identity
                        .fingerprint
                        .starts_with(WEIGHTS_FREE_FINGERPRINT_PREFIX));
                    assert!(fixture_contract(&free));
                    assert!(!fixture_contract(&contract));
                    assert_ne!(free_identity.fingerprint, identity.fingerprint);
                    assert!(
                        weights_free.insert(free_identity.fingerprint.clone()),
                        "{quant:?} {policy:?} replays another weights-free cell"
                    );
                    admitted += 1;
                }
            }
        }
        let expected = SHIPPED_TIERS.len() * POLICIES.len();
        assert_eq!(admitted, expected);
        assert_eq!(production.len(), expected, "{production:?}");
        assert_eq!(weights_free.len(), expected, "{weights_free:?}");
        assert!(
            production.is_disjoint(&weights_free),
            "a registry-conformance surface must never publish a production string"
        );
    }

    /// sc-22736: the two `pub`, published SC-19223 strings still name exactly the `bf16` cells they
    /// always named, and the two `-registry-` strings still name the weights-free `bf16` cells.
    ///
    /// Asserted VERBATIM, not against the table, so a table edit that silently re-spells a published
    /// identity is caught rather than confirmed. SceneWorks holds no measured record keyed on either
    /// production string today, but they are public API and have named the dense cell since
    /// SC-19223.
    ///
    /// *Mutations this kills:* re-spelling either retained string; folding them into a packed cell
    /// instead of the dense one; moving `CALIBRATED_TIER` off `None`; short-circuiting the retained
    /// pair ahead of the artifact proof (the disagreeing-tier arm at the end).
    #[test]
    fn the_retained_sc_19223_strings_name_exactly_the_bf16_cells() {
        assert_eq!(CALIBRATED_TIER, None);
        assert_eq!(
            production_calibration_fingerprint(None, OffloadPolicy::Resident).unwrap(),
            "sc-19223-wan2-2-ti2v-5b-candle-resident-load-v1"
        );
        assert_eq!(
            production_calibration_fingerprint(None, OffloadPolicy::Sequential).unwrap(),
            "sc-19223-wan2-2-ti2v-5b-candle-sequential-load-v1"
        );
        assert_eq!(
            production_calibration_fingerprint(Some(Quant::Q4), OffloadPolicy::Resident).unwrap(),
            "sc-19223-wan2-2-ti2v-5b-candle-q4-resident-load-v1"
        );
        assert_eq!(
            production_calibration_fingerprint(Some(Quant::Q8), OffloadPolicy::Sequential).unwrap(),
            "sc-19223-wan2-2-ti2v-5b-candle-q8-sequential-load-v1"
        );
        // NVFP4 is not a Wan affine-packed tier, so it names no production cell at all.
        assert!(
            production_calibration_fingerprint(Some(Quant::Nvfp4), OffloadPolicy::Resident)
                .is_none()
        );

        assert_eq!(
            weights_free_calibration_fingerprint(None, OffloadPolicy::Resident),
            "sc-19223-wan2-2-ti2v-5b-candle-registry-resident-v1"
        );
        assert_eq!(
            weights_free_calibration_fingerprint(None, OffloadPolicy::Sequential),
            "sc-19223-wan2-2-ti2v-5b-candle-registry-sequential-v1"
        );
        assert_eq!(
            weights_free_calibration_fingerprint(Some(Quant::Q4), OffloadPolicy::Resident),
            "sc-19223-wan2-2-ti2v-5b-candle-registry-q4-resident-v1"
        );

        // The retained strings are reached only THROUGH the artifact proof: a dense fixture opened
        // with a q4 knob is still a bf16 artifact, and it publishes nothing rather than the retained
        // bf16 string.
        let temp = fixture_root(None);
        let mut load = spec(temp.path(), Some(Quant::Q4));
        load.offload_policy = OffloadPolicy::Resident;
        assert!(memory_strategy_contract(&load)
            .unwrap()
            .calibration
            .is_none());
        load.quantize = None;
        assert_eq!(
            memory_strategy_contract(&load)
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint,
            CALIBRATION_FINGERPRINT_RESIDENT
        );
    }

    /// sc-22736: a request tier that disagrees with the artifact WITHHOLDS the identity; it does not
    /// fail the contract read.
    ///
    /// `LoadSpec::quantize` is a no-op for this loader — Wan tiers ship pre-quantized and are
    /// packed-detected from disk, never requantized at load (`lib.rs`, sc-10025) — so the load runs
    /// and its artifact-derived facts are exactly what goes resident. Erroring would drop admission
    /// entirely for a load that proceeds. Only the CLAIM is wrong, so only the claim is withheld.
    ///
    /// *Mutations this kills:* accepting a disagreeing tier (an identity would appear); publishing
    /// the REQUESTED tier's string instead of withholding; restoring the hard error in
    /// `production_assets` (the contract read would fail and the facts assertions would not run);
    /// and pricing the requested tier rather than the artifact's.
    #[test]
    fn a_disagreeing_request_tier_withholds_the_identity_but_keeps_the_contract() {
        for (on_disk, requested) in [
            (Some(Quant::Q4), Some(Quant::Q8)),
            (Some(Quant::Q8), None),
            (None, Some(Quant::Q4)),
            (Some(Quant::Q4), Some(Quant::Nvfp4)),
        ] {
            let temp = fixture_root(on_disk);
            let agreeing = spec(temp.path(), on_disk);
            let truth = production_contract_and_tier(&agreeing, &crate::DitSource::Snapshot)
                .unwrap()
                .0;
            assert!(truth.calibration.is_some());

            let load = spec(temp.path(), requested);
            let (contract, tier) =
                production_contract_and_tier(&load, &crate::DitSource::Snapshot).unwrap();
            assert!(
                contract.calibration.is_none(),
                "disk {on_disk:?} opened as {requested:?} names no measured cell"
            );
            assert_eq!(
                tier.quant, on_disk,
                "the tier is the artifact's, not the knob"
            );
            assert_eq!(
                contract.asset_facts, truth.asset_facts,
                "the facts are the artifact's either way"
            );
            // Fail-open on the load side is unchanged: the generator still gets a contract.
            assert!(contract_for_loaded(&load, &crate::DitSource::Snapshot)
                .unwrap()
                .is_some());
        }
    }

    /// sc-22736: an unreadable or self-inconsistent `transformer/quantize_config.json` fails CLOSED
    /// to `calibration: None` without failing the load — and, where the marker is not load-bearing
    /// for pricing, without even failing the contract read.
    ///
    /// The Wan loader never opens that file (it packed-detects from the `.scales`/`.biases`
    /// companions), so beside a DENSE transformer the marker is pure self-description: the dense
    /// pricing stays exact, the contract is still published, and only the identity is withheld.
    /// Beside a PACKED transformer the marker is load-bearing — the triples cannot be priced without
    /// it — so the contract read is refused and `contract_for_loaded` turns that into `Ok(None)`,
    /// which is the provider-side fail-open the generator relies on.
    ///
    /// *Mutations this kills:* making an unreadable marker error instead of withhold (the dense arm
    /// would panic on `unwrap`); making it publish an identity anyway (the `is_none` assertion);
    /// letting the unproven-tier arm reach the table at all; letting a garbage marker change the
    /// dense pricing; and making the packed arm fail the LOAD instead of failing open.
    #[test]
    fn an_unprovable_tier_marker_withholds_the_identity_without_failing_the_load() {
        for corrupt in [
            "not json at all",
            "{\"bits\":",
            "{\"bits\":6,\"quantization\":{\"group_size\":64}}",
            "{\"bits\":4,\"quantization\":{\"group_size\":32}}",
        ] {
            let temp = fixture_root(None);
            let load = spec(temp.path(), None);
            let clean = production_contract_and_tier(&load, &crate::DitSource::Snapshot)
                .unwrap()
                .0;
            assert!(clean.calibration.is_some());

            std::fs::write(
                temp.path().join("transformer/quantize_config.json"),
                corrupt,
            )
            .unwrap();
            let (contract, tier) = production_contract_and_tier(&load, &crate::DitSource::Snapshot)
                .unwrap_or_else(|error| panic!("{corrupt:?} must not fail the contract: {error}"));
            assert!(
                contract.calibration.is_none(),
                "{corrupt:?} must publish no identity"
            );
            assert_eq!(tier.quant, None);
            assert_eq!(contract.asset_facts, clean.asset_facts);
            assert!(contract_for_loaded(&load, &crate::DitSource::Snapshot)
                .unwrap()
                .is_some());

            // Beside a packed transformer the same marker IS the pricing input, so the contract read
            // is refused and the provider fails open instead.
            let packed = fixture_root(Some(Quant::Q4));
            let packed_load = spec(packed.path(), Some(Quant::Q4));
            std::fs::write(
                packed.path().join("transformer/quantize_config.json"),
                corrupt,
            )
            .unwrap();
            assert!(
                production_contract_and_tier(&packed_load, &crate::DitSource::Snapshot).is_err(),
                "{corrupt:?} cannot price a packed transformer"
            );
            assert!(
                contract_for_loaded(&packed_load, &crate::DitSource::Snapshot)
                    .unwrap()
                    .is_none()
            );
            assert!(
                crate::build_generator(&packed_load).is_ok(),
                "the LOAD is unaffected"
            );
        }
    }

    #[test]
    fn packed_or_orphan_dense_component_leaves_remove_admission() {
        let dev = Device::Cpu;
        for component in ["text_encoder", "vae"] {
            let temp = fixture_root(None);
            write_component(
                temp.path(),
                component,
                [
                    (
                        "proj.weight",
                        Tensor::zeros((2, 8), CandleDType::U32, &dev).unwrap(),
                    ),
                    (
                        "proj.scales",
                        Tensor::zeros((2, 1), CandleDType::F32, &dev).unwrap(),
                    ),
                    (
                        "proj.biases",
                        Tensor::zeros((2, 1), CandleDType::F32, &dev).unwrap(),
                    ),
                ],
            );
            let spec = spec(temp.path(), None);
            assert!(
                production_contract_and_tier(&spec, &crate::DitSource::Snapshot).is_err(),
                "a valid affine-packed {component} is outside the dense calibration"
            );
            assert!(contract_for_loaded(&spec, &crate::DitSource::Snapshot)
                .unwrap()
                .is_none());
        }

        for (name, tensor) in [
            (
                "orphan.scales",
                Tensor::zeros((2, 1), CandleDType::F32, &dev).unwrap(),
            ),
            (
                "orphan.weight",
                Tensor::zeros((2, 8), CandleDType::U32, &dev).unwrap(),
            ),
        ] {
            let temp = fixture_root(None);
            write_component(temp.path(), "text_encoder", [(name, tensor)]);
            let spec = spec(temp.path(), None);
            assert!(
                production_contract_and_tier(&spec, &crate::DitSource::Snapshot).is_err(),
                "malformed packed leaf {name} must fail open before publication"
            );
        }
    }

    #[test]
    fn native_gguf_source_never_receives_the_snapshot_contract() {
        let temp = fixture_root(None);
        let spec = spec(temp.path(), None);
        let source = crate::DitSource::NativeGguf("/weights/wan-q4-k-m.gguf".into());

        assert!(production_contract_and_tier(&spec, &source).is_err());
        assert!(contract_for_loaded(&spec, &source).unwrap().is_none());
        let loaded = crate::build_generator_with_source(&spec, source.clone()).unwrap();
        assert_eq!(loaded.memory_strategy_contract(), None);
        assert_eq!(loaded.dit_source, source);
    }

    /// The registry conformance walk constructs a weights-free contract for **every** selector the
    /// fixture publishes and fails the whole catalog when one errors. That walk only runs in the
    /// CUDA catalog lane, so this asserts the same property here, where it is reachable on CPU: the
    /// published witness set is exactly the set this provider can build, and the deferred half the
    /// shared Candle default would add is genuinely absent rather than silently dropped.
    #[test]
    fn every_published_contract_surface_builds_and_no_deferred_surface_is_published() {
        let surfaces = crate::route_ti2v().memory_contract_surface_specs().unwrap();
        assert_eq!(
            surfaces.len(),
            gen_core::candle_memory_contract_surface_specs().len() / 2,
            "the witness set is the eager half of the shared Candle surface"
        );
        for surface in &surfaces {
            assert_eq!(
                surface.selector.load_shape,
                LoadShape::EagerMaterialization,
                "{} has no deferred block loader",
                surface.selector.id()
            );
            weights_free_memory_strategy_contract(&surface.spec).unwrap_or_else(|error| {
                panic!("surface {} must build: {error}", surface.selector.id())
            });
        }
        assert!(
            gen_core::candle_memory_contract_surface_specs()
                .into_iter()
                .filter(|surface| surface.selector.load_shape == LoadShape::DeferredMaterialization)
                .all(|surface| weights_free_memory_strategy_contract(&surface.spec).is_err()),
            "a deferred surface that now builds must be published, not filtered out"
        );
    }

    #[test]
    fn unsupported_load_surfaces_fail_open_without_narrowing_the_generator() {
        let temp = fixture_root(None);
        let base = spec(temp.path(), None);
        for unsupported in [
            {
                let mut value = base.clone();
                value.load_shape = LoadShape::DeferredMaterialization;
                value
            },
            {
                let mut value = base.clone();
                value.precision = Precision::Fp32;
                value
            },
            {
                let mut value = base.clone();
                value.adapters.push(AdapterSpec::new(
                    "/adapter.safetensors".into(),
                    1.0,
                    AdapterKind::Lora,
                ));
                value
            },
        ] {
            assert!(memory_strategy_contract(&unsupported).is_err());
            assert!(
                contract_for_loaded(&unsupported, &crate::DitSource::Snapshot)
                    .unwrap()
                    .is_none()
            );
            let generator = crate::build_generator(&unsupported).unwrap();
            assert_eq!(generator.memory_strategy_contract(), None);
        }
    }

    #[test]
    fn loaded_policy_is_preserved_and_request_staging_only_moves_toward_sequential() {
        let temp = fixture_root(None);
        let mut resident_spec = spec(temp.path(), None);
        let resident = crate::build_generator(&resident_spec).unwrap();
        assert_eq!(
            resident.request_offload(&GenerationRequest::default()),
            OffloadPolicy::Resident
        );
        let staged_request = GenerationRequest {
            memory: Some(GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(
            resident.request_offload(&staged_request),
            OffloadPolicy::Sequential
        );

        resident_spec.offload_policy = OffloadPolicy::Sequential;
        let sequential = crate::build_generator(&resident_spec).unwrap();
        assert_eq!(
            sequential.request_offload(&GenerationRequest::default()),
            OffloadPolicy::Sequential
        );
        assert_eq!(
            sequential.request_offload(&GenerationRequest {
                memory: Some(GenerationMemory::default()),
                ..Default::default()
            }),
            OffloadPolicy::Sequential
        );
        assert_ne!(
            resident
                .memory_strategy_contract()
                .unwrap()
                .calibration
                .as_ref()
                .unwrap()
                .fingerprint,
            sequential
                .memory_strategy_contract()
                .unwrap()
                .calibration
                .as_ref()
                .unwrap()
                .fingerprint
        );
    }

    #[test]
    fn registry_and_loaded_generator_return_the_same_load_exact_contract() {
        let temp = fixture_root(Some(Quant::Q8));
        let spec = spec(temp.path(), Some(Quant::Q8));
        let registry = crate::provider_registry().unwrap();
        let registered = registry
            .memory_strategy_contract(MODEL_ID, &spec)
            .unwrap()
            .unwrap();
        let loaded = registry.load(MODEL_ID, &spec).unwrap();
        assert_eq!(loaded.memory_strategy_contract(), Some(&registered));
    }

    #[test]
    fn route_scope_binds_t2v_fps_and_default_frames_before_installing_controls() {
        let spec = LoadSpec::new(WeightsSource::Dir("/weights-free-wan".into()));
        let contract = weights_free_memory_strategy_contract(&spec).unwrap();
        let context = fixture_context(&spec, &contract, MemoryStrategy::BoundedDecode);

        for mutation in ["conditioning", "fps", "frames", "video_mode", "phases"] {
            let mut scope = registered_begin_request(&spec, &contract, &context)
                .unwrap()
                .unwrap();
            let mut request = MemoryBehaviorFixture::new(context.clone()).request;
            match mutation {
                "conditioning" => request
                    .conditioning
                    .push(gen_core::Conditioning::Reference {
                        image: gen_core::Image {
                            width: 1,
                            height: 1,
                            pixels: vec![0, 0, 0],
                        },
                        strength: None,
                    }),
                "fps" => request.fps = Some(DEFAULT_FPS + 1),
                "frames" => request.frames = Some(DEFAULT_FRAMES - 4),
                "video_mode" => request.video_mode = Some("variant".into()),
                "phases" => request.features.phases = Some(Vec::new()),
                _ => unreachable!(),
            }
            assert!(scope.configure_request(&mut request).is_err(), "{mutation}");
            assert_eq!(
                request.memory, None,
                "{mutation} mutated controls before reject"
            );
            scope
                .finish(MemoryRunOutcome::Error {
                    message: format!("rejected {mutation}"),
                })
                .unwrap();
        }

        let mut scope = registered_begin_request(&spec, &contract, &context)
            .unwrap()
            .unwrap();
        let mut request = MemoryBehaviorFixture::new(context.clone()).request;
        // `frames` is carried across from the fixture geometry by `MemoryBehaviorFixture::new`
        // (sc-19591), so the scope receives the calibrated clip length stated rather than left to
        // `CandleRequestScopeCore`'s `default_frames`. `fps` has no geometry axis and still arrives
        // unstated, which `validate_request` resolves to `DEFAULT_FPS`.
        assert_eq!(request.frames, Some(context.geometry.frames));
        assert_eq!(request.frames, Some(DEFAULT_FRAMES));
        assert_eq!(request.fps, None);
        scope.configure_request(&mut request).unwrap();
        assert!(request.memory.unwrap().tile_vae_decode);
        scope
            .configure_decode(DECODE_TILE_EDGES[0], DECODE_OVERLAP, context.geometry)
            .unwrap();
        scope.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(scope.finish(MemoryRunOutcome::Complete).is_err());

        for mutation in ["conditioning", "fps", "frames", "video_mode", "phases"] {
            let mut handle = registered_prepare_execution(&spec, &contract, &context)
                .unwrap()
                .unwrap();
            let mut request = MemoryBehaviorFixture::new(context.clone()).request;
            match mutation {
                "conditioning" => request
                    .conditioning
                    .push(gen_core::Conditioning::Reference {
                        image: gen_core::Image {
                            width: 1,
                            height: 1,
                            pixels: vec![0, 0, 0],
                        },
                        strength: None,
                    }),
                "fps" => request.fps = Some(DEFAULT_FPS + 1),
                "frames" => request.frames = Some(DEFAULT_FRAMES - 4),
                "video_mode" => request.video_mode = Some("variant".into()),
                "phases" => request.features.phases = Some(Vec::new()),
                _ => unreachable!(),
            }
            assert!(handle.apply_to_request(&mut request).is_err(), "{mutation}");
            assert_eq!(
                request.memory, None,
                "{mutation} mutated controls before reject"
            );
            handle
                .finish(MemoryRunOutcome::Error {
                    message: format!("rejected {mutation}"),
                })
                .unwrap();
        }

        let mut handle = registered_prepare_execution(&spec, &contract, &context)
            .unwrap()
            .unwrap();
        let mut request = MemoryBehaviorFixture::new(context.clone()).request;
        handle.apply_to_request(&mut request).unwrap();
        assert!(request.memory.unwrap().tile_vae_decode);
        {
            let mut observer = handle.execution().observer();
            observer
                .on_configure_decode(DECODE_TILE_EDGES[0], DECODE_OVERLAP, context.geometry)
                .unwrap();
        }
        handle.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());
    }

    #[test]
    fn supported_route_rejections_are_fail_closed_before_begin() {
        let spec = LoadSpec::new(WeightsSource::Dir("/weights-free-wan".into()));
        let contract = weights_free_memory_strategy_contract(&spec).unwrap();
        let context = fixture_context(&spec, &contract, MemoryStrategy::StagedResidency);
        assert_eq!(
            registered_safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );

        let mut mutations = Vec::new();
        let mut wrong_mode = context.clone();
        wrong_mode.mode = MemoryMode::TextToImage;
        mutations.push(wrong_mode);
        let mut wrong_geometry = context.clone();
        wrong_geometry.geometry = MemoryGeometry {
            frames: DEFAULT_FRAMES + 1,
            ..wrong_geometry.geometry
        };
        mutations.push(wrong_geometry);
        let mut wrong_tier = context.clone();
        wrong_tier.selection.tier.quant = Some(Quant::Q4);
        mutations.push(wrong_tier);
        let mut stale = context.clone();
        stale.calibration_fingerprint.push_str("-stale");
        mutations.push(stale);
        let mut over_budget = context.clone();
        over_budget.budget = MemoryBudget {
            total_bytes: over_budget.predicted_peak_bytes - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        mutations.push(over_budget);

        for mutation in mutations {
            assert!(matches!(
                registered_safety_check(&spec, &contract, &mutation),
                MemorySafetyDecision::Reject { .. }
            ));
            assert!(registered_begin_request(&spec, &contract, &mutation).is_err());
        }
    }

    #[test]
    fn decode_carrier_rejects_irrelevant_or_mutated_parameters() {
        let request = GenerationRequest {
            memory: Some(GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(256),
                decode_overlap: Some(DECODE_OVERLAP),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert_eq!(selected_decode_cap(&request).unwrap(), Some(256));

        for memory in [
            GenerationMemory {
                decode_tile_edge: Some(256),
                decode_overlap: Some(DECODE_OVERLAP),
                ..Default::default()
            },
            GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(512),
                decode_overlap: Some(DECODE_OVERLAP),
                ..Default::default()
            },
            GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(256),
                decode_overlap: Some(DECODE_OVERLAP + 1),
                ..Default::default()
            },
        ] {
            assert!(selected_decode_cap(&GenerationRequest {
                memory: Some(memory),
                ..Default::default()
            })
            .is_err());
        }
    }

    #[test]
    fn selection_parameter_mutations_are_rejected_by_the_contract() {
        let spec = LoadSpec::new(WeightsSource::Dir("/weights-free-wan".into()));
        let contract = weights_free_memory_strategy_contract(&spec).unwrap();
        let mut context = fixture_context(&spec, &contract, MemoryStrategy::BoundedDecode);
        context.selection.parameters = MemoryStrategyParameters {
            decode_tile_edge: Some(512),
            decode_overlap: Some(DECODE_OVERLAP),
            ..Default::default()
        };
        assert!(matches!(
            registered_safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// sc-27307: every production calibration fingerprint, byte for byte, pinned before the table
    /// conversion and after it.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        use OffloadPolicy::{Resident, Sequential};
        for (tier, policy, expected) in [
            (
                None,
                Resident,
                Some("sc-19223-wan2-2-ti2v-5b-candle-resident-load-v1"),
            ),
            (
                None,
                Sequential,
                Some("sc-19223-wan2-2-ti2v-5b-candle-sequential-load-v1"),
            ),
            (
                Some(Quant::Q4),
                Resident,
                Some("sc-19223-wan2-2-ti2v-5b-candle-q4-resident-load-v1"),
            ),
            (
                Some(Quant::Q4),
                Sequential,
                Some("sc-19223-wan2-2-ti2v-5b-candle-q4-sequential-load-v1"),
            ),
            (
                Some(Quant::Q8),
                Resident,
                Some("sc-19223-wan2-2-ti2v-5b-candle-q8-resident-load-v1"),
            ),
            (
                Some(Quant::Q8),
                Sequential,
                Some("sc-19223-wan2-2-ti2v-5b-candle-q8-sequential-load-v1"),
            ),
            (
                Some(Quant::Fp8Rowwise),
                Resident,
                Some("sc-19223-wan2-2-ti2v-5b-candle-fp8r-resident-load-v1"),
            ),
            (
                Some(Quant::Fp8Rowwise),
                Sequential,
                Some("sc-19223-wan2-2-ti2v-5b-candle-fp8r-sequential-load-v1"),
            ),
            (Some(Quant::Nvfp4), Resident, None),
            (Some(Quant::Nvfp4), Sequential, None),
        ] {
            assert_eq!(
                production_calibration_fingerprint(tier, policy).as_deref(),
                expected,
                "{tier:?} {policy:?}"
            );
        }
    }
}
