//! Request-scoped Candle/CUDA memory ladder for SenseNova-U1.
//!
//! SenseNova is one fused dual-path Qwen3 checkpoint.  The understanding and generation paths are
//! interleaved in every decoder layer and the FM head emits RGB patches directly, so component
//! staging and bounded decode are structural N/A.  The two executable levers are bounded attention
//! on every public mode and generation-path-only block residency on re-openable deferred snapshots.

use std::path::{Path, PathBuf};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::snapshot_source::{
    path_components, SceneWorksSnapshot, CANDLE_TWIN_TIERS,
};
#[cfg(test)]
use candle_gen::gen_core::MemoryStrategySupport;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts, MemoryBehaviorFixture,
    MemoryBehaviorRoute, MemoryCalibrationIdentity, MemoryFormulaVariable, MemoryMode,
    MemoryNumericTier, MemoryPhase, MemoryProviderContract, MemoryRequestScope, MemoryRunContext,
    MemoryRunHandle, MemorySafetyDecision, MemoryStrategy, Precision, Quant, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};

pub const ATTENTION_CHUNK_SIZE: u32 = 16_777_216;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
const QUALITY_ROUTES: &[&str] = &[
    "sensenova_u1_8b",
    "sensenova_u1_8b_infographic_v2",
    "sensenova_u1_8b_infographic_v3",
];
const FAST_ROUTES: &[&str] = &[
    "sensenova_u1_8b_fast",
    "sensenova_u1_8b_infographic_v2_fast",
    "sensenova_u1_8b_infographic_v3_fast",
];
/// The SceneWorks descriptor's advertised image-count surface. SenseNova renders each requested
/// image independently, but admission still prices the caller's complete request geometry.
const ADVERTISED_GENERATION_COUNTS: &[u32] = &[1, 2, 4];

/// The published Candle-native GGML twins of the SenseNova MLX tiers (SW-7285), keyed by public
/// route, which SceneWorks resolves on Windows/Linux instead of the MLX tree. Empty until they are
/// published: each is one exact `(route, SceneWorksSnapshot::new("sensenova-…-candle", "<rev>"))`
/// row. A twin binds only by its exact repository + revision layout at q4/q8.
const CANDLE_TWINS: &[(&str, SceneWorksSnapshot)] = &[
    (
        "sensenova_u1_8b",
        SceneWorksSnapshot::new(
            "sensenova-u1-8b-candle",
            "7ecedfae635cf04c2a22a3afcd73f25d3054f52b",
        ),
    ),
    (
        "sensenova_u1_8b_fast",
        SceneWorksSnapshot::new(
            "sensenova-u1-8b-fast-candle",
            "e0f59c035b7986ff2e940419d022b7223f49f6f6",
        ),
    ),
    (
        "sensenova_u1_8b_infographic_v2",
        SceneWorksSnapshot::new(
            "sensenova-u1-8b-infographic-v2-candle",
            "738070842bad2d9cc7ee5a01d64bdb74902a7801",
        ),
    ),
    (
        "sensenova_u1_8b_infographic_v2_fast",
        SceneWorksSnapshot::new(
            "sensenova-u1-8b-infographic-v2-fast-candle",
            "94ddf3faccc4e64a614405876c036a16081592eb",
        ),
    ),
    (
        "sensenova_u1_8b_infographic_v3",
        SceneWorksSnapshot::new(
            "sensenova-u1-8b-infographic-v3-candle",
            "dfac137ebc8fa6faba13e420812dcdac04492fe8",
        ),
    ),
    (
        "sensenova_u1_8b_infographic_v3_fast",
        SceneWorksSnapshot::new(
            "sensenova-u1-8b-infographic-v3-fast-candle",
            "bd99b2ee7dc1ddf5cf5e8599a72648d4ecdc2209",
        ),
    ),
];

fn candle_twin(route: &str) -> Option<SceneWorksSnapshot> {
    CANDLE_TWINS
        .iter()
        .find(|(candidate, _)| *candidate == route)
        .map(|(_, twin)| *twin)
}

/// True when `root` is exactly the published Candle twin of `route` at a q4/q8 tier.
fn bound_to_candle_twin(route: &str, root: &Path) -> bool {
    let Some(twin) = candle_twin(route) else {
        return false;
    };
    let components = path_components(root);
    let tier = components.last().map(String::as_str).unwrap_or_default();
    CANDLE_TWIN_TIERS.contains(&tier) && twin.suffix_len(&components, &[tier]).is_some()
}

fn expected_repository(route: &str) -> Option<String> {
    QUALITY_ROUTES
        .iter()
        .chain(FAST_ROUTES)
        .find(|candidate| **candidate == route)
        .map(|route| format!("{}-mlx", route.replace('_', "-")))
}

/// Bind the caller's public route to the repository-bearing resolved path. The retained shard pins
/// then make that exact path immutable for the request lifetime. This deliberately accepts the
/// three repository spellings used by HF snapshots, the app-owned cache, and local tier mirrors.
pub(crate) fn validate_resolved_artifact_binding(spec: &LoadSpec) -> gen_core::Result<()> {
    let (Some(route), WeightsSource::Dir(root)) = (spec.resolved_route.as_deref(), &spec.weights)
    else {
        return Ok(());
    };
    let expected = expected_repository(route).ok_or_else(|| {
        gen_core::Error::Unsupported(format!("unknown SenseNova resolved route {route}"))
    })?;
    let expected_hf = format!("models--SceneWorks--{expected}");
    let expected_app = format!("SceneWorks__{expected}");
    let bound = root.components().any(|component| {
        let component = component.as_os_str().to_string_lossy();
        component == expected || component == expected_hf || component == expected_app
    });
    if !bound && !bound_to_candle_twin(route, root) {
        return Err(gen_core::Error::Unsupported(format!(
            "sensenova: resolved route {route} requires repository identity SceneWorks/{expected}, but weights path {} carries no matching repository component",
            root.display()
        )));
    }
    Ok(())
}

/// Exact immutable identities for the checkpoint shards a deferred generation window re-opens.
///
/// `PinnedWeightsFile` is cross-platform and checks the lexical parent chain, snapshot entry,
/// resolved target, and target metadata.  The sorted inventory additionally rejects a shard being
/// added, removed, or renamed after load.
#[derive(Clone, Debug)]
pub(crate) struct CheckpointInventory {
    root: PathBuf,
    files: Vec<(PathBuf, gen_core::PinnedWeightsFile)>,
    config: gen_core::PinnedWeightsFile,
}

impl CheckpointInventory {
    pub(crate) fn capture(root: &Path) -> gen_core::Result<Self> {
        let files = crate::backbone_files(root).map_err(gen_core::Error::backend)?;
        let files = files
            .into_iter()
            .map(|path| {
                let pin = gen_core::PinnedWeightsFile::pin(&path)?;
                Ok((path, pin))
            })
            .collect::<gen_core::Result<Vec<_>>>()?;
        let config_path = root.join("config.json");
        let config = gen_core::PinnedWeightsFile::pin(&config_path).map_err(|error| {
            gen_core::Error::Unsupported(format!(
                "sensenova: cannot pin required tier/config identity {}: {error}",
                config_path.display()
            ))
        })?;
        let inventory = Self {
            root: root.to_path_buf(),
            files,
            config,
        };
        inventory.ensure_unchanged()?;
        Ok(inventory)
    }

    pub(crate) fn ensure_unchanged(&self) -> gen_core::Result<()> {
        let current = crate::backbone_files(&self.root).map_err(gen_core::Error::backend)?;
        let expected = self
            .files
            .iter()
            .map(|(path, _)| path.clone())
            .collect::<Vec<_>>();
        if current != expected {
            return Err(gen_core::Error::Unsupported(format!(
                "sensenova: checkpoint shard inventory changed after load (expected {}, found {})",
                expected.len(),
                current.len()
            )));
        }
        for (_, pin) in &self.files {
            pin.ensure_unchanged()?;
        }
        self.config.ensure_unchanged()?;
        Ok(())
    }

    /// Load-exact per-component bytes, split by the tensor keys the loader actually routes.
    ///
    /// SenseNova is one fused Mixture-of-Transformers checkpoint, but it is NOT one component:
    /// every block carries an *understanding* path (`self_attn.{q,k,v,o}_proj`, `mlp`, plain norms)
    /// and a *generation* path (the `_mot_gen` twins), and `Qwen3Backbone::from_weights_with_deferred_gen`
    /// keeps only the former resident between windows. Publishing `conditioning = transformer =
    /// whole checkpoint` (the previous shape) double-counted every byte and let no consumer tell the
    /// two paths apart, so a windowed rung was priced as if the full checkpoint stayed resident.
    ///
    /// * `conditioning_bytes` — the understanding path: non-`_mot_gen` block tensors, the shared
    ///   `embed_tokens` / `lm_head` / final `norm`, and the `vision_model` encoder. This is exactly the
    ///   set a deferred-generation load keeps resident.
    /// * `transformer_bytes` — the generation path: every `_mot_gen` tensor plus `fm_modules.*`
    ///   (timestep / noise-scale embedders and the flow-matching head).
    /// * `decoder_bytes` — zero, and honestly so: the FM head emits RGB patches, there is no VAE and
    ///   the contract declares no decode phase.
    ///
    /// Prices each tensor at the width the loader MATERIALIZES it at, not at its stored width, and
    /// an unrecognised key fails closed rather than being silently folded into either path. See
    /// [`materialized_element_width`] — summing `data_bytes` under-priced every f32-widened leaf by
    /// exactly half, and an under-price is the defect class this contract exists to exclude.
    pub(crate) fn asset_facts(&self) -> gen_core::Result<MemoryAssetFacts> {
        // The width `backbone_vb` mmaps the bulk store at. `snapshot_store_dtype` is that function's
        // own probe; its `None` (no probe tensor) maps to the same f32 `checkpoint_dtype` fallback
        // the load path takes, so the pricing follows the load rather than guessing narrow.
        let store_width = crate::snapshot_store_dtype(&self.root)
            .and_then(candle_gen::architecture_facts::dtype_width)
            .map_or(4_u64, u64::from);
        let mut conditioning_bytes = 0_u64;
        let mut transformer_bytes = 0_u64;
        let files: Vec<_> = self.files.iter().map(|(file, _)| file.clone()).collect();
        let mut headers = Vec::new();
        for file in &files {
            headers.extend(gen_core::weightsmeta::safetensors_path_tensor_headers(
                file,
            )?);
        }
        let encoded = gen_core::checkpoint_codec::projected_checkpoint_bytes(
            &files,
            &headers,
            |h| materialized_element_width(&h.name, store_width),
            &candle_gen::logical_weights::CandleCodecResidency::default_device_for_admission(),
            candle_gen::logical_weights::standard_linear_weight,
        )?;
        for header in headers {
            let bucket = match asset_component(&header.name) {
                Some(AssetComponent::Understanding) => &mut conditioning_bytes,
                Some(AssetComponent::Generation) => &mut transformer_bytes,
                None => {
                    return Err(gen_core::Error::Unsupported(format!(
                        "sensenova: cannot attribute tensor {} in {} to the understanding or \
                             generation path",
                        header.name,
                        self.root.display()
                    )));
                }
            };
            // Integer payloads (the packed `U32` codes) are read at their native dtype and so
            // occupy exactly their stored bytes; every float leaf is priced by key class.
            let bytes = if let Some(&bytes) = encoded.get(&header.name) {
                bytes
            } else if header.is_float() {
                header.materialized_bytes(materialized_element_width(&header.name, store_width))?
            } else {
                header.data_bytes
            };
            *bucket = bucket.checked_add(bytes).ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "sensenova: component byte total overflows u64".to_owned(),
                )
            })?;
        }
        let base_bytes = conditioning_bytes
            .checked_add(transformer_bytes)
            .ok_or_else(|| {
                gen_core::Error::Unsupported(
                    "sensenova: base model byte total overflows u64".to_owned(),
                )
            })?;
        Ok(MemoryAssetFacts {
            base_bytes,
            conditioning_bytes,
            transformer_bytes,
            decoder_bytes: 0,
            overlay_bytes: 0,
        })
    }

    pub(crate) fn validate_numeric_tier(&self, spec: &LoadSpec) -> gen_core::Result<()> {
        let (actual, stored_blocks) = detect_checkpoint_quantization(&self.files)?;
        let declared = spec.quantize.map(|quant| quant.bits() as u8);
        if declared != actual {
            return Err(gen_core::Error::Unsupported(format!(
                "sensenova: declared numeric tier {:?} does not match checkpoint tensor packing {:?}",
                declared, actual
            )));
        }

        // Converter metadata is secondary provenance only. If present, it must agree with the
        // tensor keys/shapes that `quant::detect_linear` actually consumes; it can never authorize a
        // packed tier by itself.
        let path = self.root.join("config.json");
        let body = std::fs::read_to_string(&path).map_err(|error| {
            gen_core::Error::Unsupported(format!(
                "sensenova: cannot read pinned tier provenance {}: {error}",
                path.display()
            ))
        })?;
        let config: serde_json::Value = serde_json::from_str(&body).map_err(|error| {
            gen_core::Error::Unsupported(format!(
                "sensenova: malformed tier provenance {}: {error}",
                path.display()
            ))
        })?;
        if let Some(quantization) = config
            .get("quantization")
            .and_then(|value| value.as_object())
        {
            let recorded = (
                quantization.get("bits").and_then(|value| value.as_u64()),
                quantization
                    .get("group_size")
                    .and_then(|value| value.as_u64()),
            );
            // A Candle-native GGML tier (SW-7285) records `{bits, storage: "ggml"}` and no group:
            // its stored blocks carry their own block geometry.
            let ggml = quantization.get("storage").and_then(|value| value.as_str())
                == Some(candle_gen::quant::stored_ggml::GGML_STORAGE);
            let expected_group = if ggml { None } else { Some(64) };
            if recorded != (actual.map(u64::from), expected_group) || ggml != stored_blocks {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: config quantization provenance {recorded:?} crosses checkpoint tensor packing {:?}/group64",
                    actual
                )));
            }
        }
        self.ensure_unchanged()
    }
}

/// Which resident set a checkpoint tensor belongs to; see [`CheckpointInventory::asset_facts`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AssetComponent {
    /// Understanding path, shared embeddings/head/norm, vision encoder.
    Understanding,
    /// Generation path (`_mot_gen`) and the flow-matching modules.
    Generation,
}

/// Attribute one tensor key. `None` for a key outside the checkpoint layout the loader knows
/// (`language_model.*`, `vision_model.*`, `fm_modules.*`), so a new top-level family cannot be
/// priced by accident.
fn asset_component(name: &str) -> Option<AssetComponent> {
    if name.starts_with("fm_modules.") {
        return Some(AssetComponent::Generation);
    }
    if name.starts_with("vision_model.") {
        return Some(AssetComponent::Understanding);
    }
    let rest = name.strip_prefix("language_model.")?;
    // `_mot_gen` marks every generation-path tensor, whether it is a projection
    // (`q_proj_mot_gen`), an MLP (`mlp_mot_gen.up_proj`), a norm (`input_layernorm_mot_gen`,
    // `q_norm_hw_mot_gen`) or the final `model.norm_mot_gen`.
    if rest.contains("_mot_gen") {
        Some(AssetComponent::Generation)
    } else {
        Some(AssetComponent::Understanding)
    }
}

/// Bytes per logical element the loader materializes the float tensor `name` at.
///
/// The checkpoint's stored width is NOT what most of these leaves occupy: `quant::store_dtype_for`
/// governs only the bulk store, and three key classes are read at `DType::F32` on top of it, so a
/// `data_bytes` sum under-prices each of them by exactly half on a bf16 tier (and under-prices the
/// whole checkpoint on any non-bf16 tier, whose store maps to f32). Mirrors the key-class split
/// `gen_core`'s `mlx_text_encoder_bytes` already uses for the Wan UMT5 encoder.
///
/// The f32 classes, each read through `quant::get_f32` / an explicit `DType::F32` request:
///
/// * a packed projection's affine planes — `quant::detect_linear` requests `{base}.scales` and
///   `{base}.biases` at `DType::F32` although every tier stores them BF16 (which
///   [`detect_checkpoint_quantization`] asserts). On q4 these planes are ~11% of the packed
///   projections' materialized bytes, so halving them is a real under-price;
/// * `fm_modules.*` — the FM head, the timestep/noise-scale embedders and the generation-path
///   vision embedder all load through `fm::load_linear_biased` / `NeoVisionEmbedder::from_weights`,
///   both of which call `quant::get_f32`; likewise the understanding-path `vision_model.*` tower;
/// * every norm vector — `q_norm`, `k_norm`, `q_norm_hw`, `k_norm_hw`, `input_layernorm`,
///   `post_attention_layernorm` and the two final `model.norm{,_mot_gen}` — which `Qwen3Backbone`
///   reads with `get_f32` because `rms_norm` multiplies them against an f32 hidden state.
///
/// Everything else — the bulk `{q,k,v,o}_proj` / `{gate,up,down}_proj` dense weights,
/// `embed_tokens` and `lm_head` — rides the store width (`vb.get_unchecked`).
///
/// A projection's own `.bias` (distinct from the affine `.biases`) would load at f32 under the
/// packed arm, but every call site passes `bias: false` (`qwen3.rs` `load_linear_no_bias`), so such
/// a tensor is not loaded at all; charging it the store width over-declares rather than under.
fn materialized_element_width(name: &str, store_width: u64) -> u64 {
    if name.ends_with(".scales") || name.ends_with(".biases") {
        return 4;
    }
    if name.starts_with("fm_modules.") || name.starts_with("vision_model.") {
        return 4;
    }
    let Some(rest) = name.strip_prefix("language_model.") else {
        return store_width;
    };
    // The module segment, i.e. the one before the `.weight` / `.bias` leaf.
    let Some(module) = rest.rsplit('.').nth(1) else {
        return store_width;
    };
    let module = module.strip_suffix("_mot_gen").unwrap_or(module);
    if matches!(
        module,
        "norm"
            | "q_norm"
            | "k_norm"
            | "q_norm_hw"
            | "k_norm_hw"
            | "input_layernorm"
            | "post_attention_layernorm"
    ) {
        4
    } else {
        store_width
    }
}

fn is_backbone_linear(base: &str) -> bool {
    let Some(rest) = base.strip_prefix("language_model.model.layers.") else {
        return false;
    };
    let Some((_layer, tail)) = rest.split_once('.') else {
        return false;
    };
    if let Some(projection) = tail.strip_prefix("self_attn.") {
        let projection = projection.strip_suffix("_mot_gen").unwrap_or(projection);
        return matches!(projection, "q_proj" | "k_proj" | "v_proj" | "o_proj");
    }
    ["mlp.", "mlp_mot_gen."].iter().any(|prefix| {
        tail.strip_prefix(prefix)
            .is_some_and(|projection| matches!(projection, "gate_proj" | "up_proj" | "down_proj"))
    })
}

/// The stored-GGML width declaration (`quantization.bits` plus any `overrides`, SW-7285) the
/// checkpoint directory's `config.json` makes, when it declares one.
fn checkpoint_stored_widths(
    files: &[(PathBuf, gen_core::PinnedWeightsFile)],
) -> gen_core::Result<Option<candle_gen::quant::stored_ggml::StoredGgmlWidths>> {
    let Some(dir) = files.first().and_then(|(path, _)| path.parent()) else {
        return Ok(None);
    };
    candle_gen::quant::stored_ggml::StoredGgmlWidths::from_component_dir(dir)
        .map_err(|error| gen_core::Error::Unsupported(format!("sensenova: {error}")))
}

/// Header-only mirror of `quant::detect_linear`: no tensor data is materialized. Returns the
/// packed bit width (`None` for dense) and whether the packed projections are Candle-native stored
/// GGML blocks (SW-7285) rather than affine triples.
fn detect_checkpoint_quantization(
    files: &[(PathBuf, gen_core::PinnedWeightsFile)],
) -> gen_core::Result<(Option<u8>, bool)> {
    // Capped header reads (no mmap); the retained pins reject mutation. Shards are concatenated in
    // order, exactly as the previous multi-file mapping enumerated them.
    let mut views = Vec::new();
    for (path, _) in files {
        views.extend(gen_core::safetensors_path_tensor_headers(path)?);
    }
    let names = views
        .iter()
        .map(|view| view.name.as_str())
        .collect::<std::collections::BTreeSet<_>>();
    // A stored-GGML checkpoint whose `config.json` declares its widths (SW-7285) is judged by that
    // declaration — the shared rule: `bits` plus any `overrides` — and every stored projection
    // counts as the declared tier; without one every stored block must agree, as before.
    let declared = checkpoint_stored_widths(files)?;
    if let Some(widths) = &declared {
        widths.admit_headers(&views).map_err(|error| {
            gen_core::Error::Unsupported(format!("sensenova: checkpoint: {error}"))
        })?;
    }
    let mut detected = None;
    let mut projections = 0_usize;
    let mut stored_form = false;
    for weight in &views {
        let name = &weight.name;
        let Some(base) = name.strip_suffix(".weight") else {
            continue;
        };
        if !is_backbone_linear(base) {
            continue;
        }
        projections += 1;
        let scales_name = format!("{base}.scales");
        let biases_name = format!("{base}.biases");
        let packed = names.contains(scales_name.as_str());
        let stored = weight.shape.len() == 3 && weight.is_stored_ggml_block();
        if projections > 1 && stored != stored_form {
            return Err(gen_core::Error::Unsupported(
                "sensenova: checkpoint mixes stored GGML blocks with other projection storage"
                    .into(),
            ));
        }
        stored_form = stored;
        let tier = if stored {
            // A Candle-native GGML tier (SW-7285): the declared tier (each block admitted above),
            // else the stored block type; a projection is stored one way, never as blocks AND an
            // affine triple.
            if packed || names.contains(biases_name.as_str()) {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: projection {base} is stored as GGML blocks and also carries \
                     affine sidecars — never both"
                )));
            }
            let bits = declared
                .as_ref()
                .map(|widths| widths.bits())
                .or_else(|| weight.stored_ggml_block_bits())
                .and_then(|bits| u8::try_from(bits).ok())
                .expect("a stored GGML block header has a bit width");
            Some(bits)
        } else if packed {
            if !names.contains(biases_name.as_str()) {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} has scales but no affine biases"
                )));
            }
            let scales = views
                .iter()
                .find(|candidate| candidate.name == scales_name)
                .expect("name set came from views");
            let biases = views
                .iter()
                .find(|candidate| candidate.name == biases_name)
                .expect("bias name was checked above");
            if weight.dtype != gen_core::weightsmeta::Dtype::U32
                || scales.dtype != gen_core::weightsmeta::Dtype::BF16
                || biases.dtype != gen_core::weightsmeta::Dtype::BF16
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} must use U32 codes with BF16 scales/biases, got {:?}/{:?}/{:?}",
                    weight.dtype,
                    scales.dtype,
                    biases.dtype
                )));
            }
            let [out_features, lanes] = weight.shape.as_slice() else {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base}.weight is not rank two"
                )));
            };
            let [scale_rows, groups] = scales.shape.as_slice() else {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base}.scales is not rank two"
                )));
            };
            if out_features != scale_rows || *groups == 0 {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} carries incompatible weight/scales shapes"
                )));
            }
            if biases.shape != scales.shape {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} carries incompatible scales/biases shapes"
                )));
            }
            let input_features = groups.saturating_mul(crate::quant::PACKED_GROUP_SIZE);
            let numerator = lanes.saturating_mul(32);
            if input_features == 0 || !numerator.is_multiple_of(input_features) {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} cannot resolve an exact bit width"
                )));
            }
            let bits = u8::try_from(numerator / input_features).map_err(|_| {
                gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} bit width overflows"
                ))
            })?;
            if !matches!(bits, 4 | 8) {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: packed projection {base} resolves unsupported {bits}-bit codes"
                )));
            }
            Some(bits)
        } else {
            if names.contains(biases_name.as_str()) {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: dense projection {base} has affine biases without scales"
                )));
            }
            if weight.dtype != gen_core::weightsmeta::Dtype::BF16 {
                return Err(gen_core::Error::Unsupported(format!(
                    "sensenova: dense bf16 projection {base}.weight must use BF16, got {:?}",
                    weight.dtype
                )));
            }
            None
        };
        if projections > 1 && detected != tier {
            return Err(gen_core::Error::Unsupported(
                "sensenova: checkpoint mixes dense/q4/q8 decoder projections".into(),
            ));
        }
        detected = tier;
    }
    if projections == 0 {
        return Err(gen_core::Error::Unsupported(
            "sensenova: checkpoint contains no recognizable decoder projection weights".into(),
        ));
    }
    Ok((detected, stored_form))
}

pub(crate) fn validate_load_spec(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<()> {
    if !matches!(provider_id, crate::MODEL_ID | crate::MODEL_ID_FAST) {
        return Err(gen_core::Error::Unsupported(format!(
            "unknown SenseNova provider {provider_id}"
        )));
    }
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: SenseNova requires a snapshot directory"
        )));
    }
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: only the dense-default bf16 source is supported"
        )));
    }
    if !matches!(spec.quantize, None | Some(Quant::Q4 | Quant::Q8)) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: only bf16, q4, and q8 turnkey tiers are supported"
        )));
    }
    if !spec.adapters.is_empty()
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: control, adapter, PiD, identity, and external text-encoder composition is unsupported"
        )));
    }
    let known: &[&str] = if provider_id == crate::MODEL_ID_FAST {
        &["distill_lora"]
    } else {
        &[]
    };
    gen_core::reject_unknown_components(spec, known, provider_id)?;
    if let Some(route) = spec.resolved_route.as_deref() {
        let allowed = if provider_id == crate::MODEL_ID {
            QUALITY_ROUTES
        } else {
            FAST_ROUTES
        };
        if !allowed.contains(&route) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: resolved route {route:?} is not one of the provider's exact public checkpoint identities"
            )));
        }
    }
    Ok(())
}

pub(crate) fn streamable_spec(provider_id: &str, spec: &LoadSpec) -> bool {
    if validate_load_spec(provider_id, spec).is_err()
        || spec.load_shape != LoadShape::DeferredMaterialization
    {
        return false;
    }
    let WeightsSource::Dir(root) = &spec.weights else {
        return false;
    };
    provider_id == crate::MODEL_ID
        || (provider_id == crate::MODEL_ID_FAST
            && root.join(crate::DISTILL_MERGED_MARKER).is_file())
}

/// Is this `_fast` spec the PRE-MERGED turnkey shape a campaign anchor actually measures?
///
/// `validate_load_spec` deliberately admits a `distill_lora` component on `MODEL_ID_FAST`, and
/// `lib.rs`'s loader merges a LoRA into the dense base at load whenever the turnkey's
/// [`crate::DISTILL_MERGED_MARKER`] is absent. That is a *different resident shape* from the
/// pre-merged turnkey: the merge holds the dense base and the LoRA tensors live at once, so its
/// peak is not the peak the packaged anchor prices. Publishing
/// `sensenova-u1-fast-<tier>-candle-request-memory-ladder-v1` for it would file one load's
/// measurement under another load's identity, which is exactly the collision epic 22723 exists to
/// remove. The MLX sibling already refuses it (`mlx-gen-sensenova`'s
/// `production_calibration_identity`); this is the Candle half of the same rule.
///
/// The quality id has no distill path at all, so it is unconditionally the measured shape.
fn fast_spec_is_the_premerged_turnkey(provider_id: &str, spec: &LoadSpec) -> bool {
    if provider_id != crate::MODEL_ID_FAST {
        return true;
    }
    let WeightsSource::Dir(root) = &spec.weights else {
        return false;
    };
    // A caller-supplied `distill_lora` component means a merge at load even when the marker IS
    // present, so both conditions gate — not just the marker.
    spec.components.is_empty() && root.join(crate::DISTILL_MERGED_MARKER).is_file()
}

/// Bind the declared numeric tier to the turnkey's converter-written provenance before any model
/// tensor reaches CUDA. Candle does not quantize at load time: q4/q8 must already be packed, while a
/// bf16 declaration must not point at a packed directory.
pub(crate) fn validate_artifact_tier(spec: &LoadSpec) -> gen_core::Result<()> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Ok(());
    };
    CheckpointInventory::capture(root)?.validate_numeric_tier(spec)
}

const SENSENOVA_STAGED_REASON: &str =
    "SenseNova is one fused dual-path transformer with no separable conditioning component";
const SENSENOVA_DECODE_REASON: &str =
    "SenseNova has no VAE decode phase; its FM head emits RGB patches";
const SENSENOVA_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const SENSENOVA_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const SENSENOVA_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const SENSENOVA_FORMULA_PHASES: &[MemoryPhase] = &[MemoryPhase::Conditioning, MemoryPhase::Denoise];
const SENSENOVA_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];
const SENSENOVA_ROUTE_ALIASES: &[(&str, &str)] = &[
    ("sensenova_u1_8b", "quality"),
    ("sensenova_u1_8b_fast", "fast"),
    ("sensenova_u1_8b_infographic_v2", "infographic2"),
    ("sensenova_u1_8b_infographic_v2_fast", "infographic2-fast"),
    ("sensenova_u1_8b_infographic_v3", "infographic3"),
    ("sensenova_u1_8b_infographic_v3_fast", "infographic3-fast"),
];

pub(crate) fn memory_contract_spec(provider_id: &str) -> RouteMemoryContractSpec {
    let is_fast = provider_id == crate::MODEL_ID_FAST;
    let route_label = if is_fast { "fast" } else { "quality" };
    let block_stack = if is_fast {
        RouteBlockStackMemorySpec::StreamableWhenMarkerFile {
            marker: crate::DISTILL_MERGED_MARKER,
            window_sizes: SENSENOVA_WINDOW_SIZES,
            components: SENSENOVA_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
            dense_only: false,
        }
    } else {
        RouteBlockStackMemorySpec::Streamable {
            window_sizes: SENSENOVA_WINDOW_SIZES,
            components: SENSENOVA_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
            withheld_reason: None,
            dense_only: false,
        }
    };
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::StructurallyNotApplicable(
            SENSENOVA_STAGED_REASON,
        ),
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Never,
        codec: RouteCodecMemorySpec::StructurallyNotApplicable(SENSENOVA_DECODE_REASON),
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: SENSENOVA_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack,
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: SENSENOVA_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: Some(SENSENOVA_FORMULA_PHASES),
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "sensenova-u1-{route}-{tier}-candle-weights-free-conformance-v1",
                route_label,
                pins: &[],
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: SENSENOVA_ROUTE_ALIASES,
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
            allow_named_components: is_fast,
        },
        pinned_load_shape: None,
        lifecycle_phases_override: Some(&[]),
    }
}

fn route_for_provider(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        id if id == crate::MODEL_ID => Ok(crate::route_for(crate::MODEL_ID)),
        id if id == crate::MODEL_ID_FAST => Ok(crate::route_for(crate::MODEL_ID_FAST)),
        _ => Err(gen_core::Error::Unsupported(format!(
            "unknown SenseNova provider {provider_id}"
        ))),
    }
}

pub(crate) fn validate_route_load(provider_id: &str, spec: &LoadSpec) -> gen_core::Result<()> {
    validate_load_spec(provider_id, spec)?;
    validate_resolved_artifact_binding(spec)
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let inventory = match &spec.weights {
        WeightsSource::Dir(root) if root.is_dir() => Some(CheckpointInventory::capture(root)?),
        _ => None,
    };
    let (asset_facts, calibration) = match &inventory {
        Some(inventory) => {
            inventory.validate_numeric_tier(spec)?;
            (
                inventory.asset_facts()?,
                production_calibration_fingerprint(provider_id, spec)
                    .filter(|_| fast_spec_is_the_premerged_turnkey(provider_id, spec))
                    .map(|fingerprint| {
                        MemoryCalibrationIdentity::new(fingerprint, spec.load_shape)
                    }),
            )
        }
        None => (MemoryAssetFacts::default(), None),
    };
    Ok(RouteMemoryRuntimeFacts {
        asset_facts,
        calibration_override: Some(calibration),
        ..Default::default()
    })
}

/// The single production contract for a loaded spec, on every load shape and from every entry
/// point (the registered generator, `load_understanding_with_spec`, and the registry
/// `MemoryRegistration`). Component bytes always come from the on-disk inventory when the root
/// exists, so an eager load can never advertise zero bytes for weights a deferred load prices at
/// full size. Unlike the registry-only fixture seam it never grants a synthetic calibration
/// identity: it publishes the artifact-bound [`production_calibration_fingerprint`], which lives in
/// a namespace [`weights_free_contract`] can never reach. Load shape is expressed *inside* the
/// contract, not by swapping contracts:
/// `build_contract` declares `BoundedTransformerResidency` `Missing` on a non-streamable spec.
pub(crate) fn provider_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    route_for_provider(provider_id)?.memory_contract_for_route(spec)
}

#[cfg(test)]
pub(crate) fn weights_free_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    validate_load_spec(provider_id, spec)?;
    route_for_provider(provider_id)?.weights_free_memory_contract(spec)
}

/// The route slug the calibration identity strings carry, for each of the **six** public catalog
/// routes the two SenseNova providers serve (sc-22734, epic sc-22723 E1/E4). Identical to the MLX
/// sibling's `route_label`, so the two lanes name the same cell the same way.
/// Model revisions are part of the route slug, not the fingerprint's single `vN` formula token.
pub fn route_label(route: &str) -> Option<&'static str> {
    match route {
        "sensenova_u1_8b" => Some("quality"),
        "sensenova_u1_8b_fast" => Some("fast"),
        "sensenova_u1_8b_infographic_v2" => Some("infographic2"),
        "sensenova_u1_8b_infographic_v2_fast" => Some("infographic2-fast"),
        "sensenova_u1_8b_infographic_v3" => Some("infographic3"),
        "sensenova_u1_8b_infographic_v3_fast" => Some("infographic3-fast"),
        _ => None,
    }
}

/// The catalog route a spec loads: its explicit `resolved_route` when the worker set one, else the
/// provider's own base route id (which is itself one of the six).
fn spec_route<'a>(provider_id: &'a str, spec: &'a LoadSpec) -> &'a str {
    spec.resolved_route.as_deref().unwrap_or(provider_id)
}

/// Tier label of a SenseNova load: `bf16` for the dense turnkey, `q4`/`q8` for the two packed ones
/// (`validate_load_spec` refuses anything else). `None` for a tier this family does not ship.
pub fn calibration_tier_label(quant: Option<Quant>) -> Option<&'static str> {
    Quant::affine_tier_label(quant)
}

/// Production calibration identity table of the Candle SenseNova cells, keyed on **(route, tier)** —
/// sc-22734, epic sc-22723 E1/E4. Six public catalog routes x three shipped tiers = 18 cells.
///
/// Before sc-22734 `provider_contract` published `None` for every one of them, so no Candle
/// SenseNova load could be anchored at all, and the single weights-free `CALIBRATION_FINGERPRINT`
/// was shared by both providers — quality and fast collided on one string.
///
/// **`offload_policy` is deliberately NOT in the key**, unlike the SANA table (sc-22731). SenseNova's
/// rung 4 keys off `LoadSpec::load_shape` and not `offload_policy` — see `streamable_spec` and the
/// MLX sibling's module header (`supports_sequential_offload: false`, F-176) — so a policy axis
/// would split one measurement into two coordinates describing the same load. This follows the
/// FLUX.1 precedent (sc-22726), whose table is likewise policy-free. The materialization axis is not
/// lost: `MemoryCalibrationIdentity::load_shape` carries it alongside the fingerprint.
///
/// This is the TABLE, not the binding. Only `provider_contract` may turn one of these strings into
/// a published identity, and only past `CheckpointInventory::validate_numeric_tier`, which proves
/// `spec.quantize` against the checkpoint's own packed width.
pub fn production_calibration_fingerprint(provider_id: &str, spec: &LoadSpec) -> Option<String> {
    let route = route_label(spec_route(provider_id, spec))?;
    let tier = calibration_tier_label(spec.quantize)?;
    Some(MEMORY_PROFILE.fingerprint?.render(route, tier))
}

/// The Candle SenseNova-U1 memory profile (sc-27307): a bf16 compute tier at the requested
/// quantization, this family's route/batch gate after the shared pipeline admits, the (route, tier)
/// fingerprint spelling, and snapshot-read architecture facts. The behavior fixtures stay
/// provider-owned: their route set depends on the strategy (VQA has no rung-4 route) as well as on
/// the provider id.
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::FixedPrecision(Precision::Bf16),
    rejection: gen_core::MemoryRejectionRendering::ValidationError,
    gates: gen_core::MemoryProfileGates::after(route_gate),
    fingerprint: Some(gen_core::MemoryFingerprintTable {
        template: "sensenova-u1-{route}-{tier}-candle-request-memory-ladder-v1",
        // The route label comes from the spec's resolved catalog route ([`route_label`]), not
        // from the provider id, so the table is rendered by label.
        routes: &[],
        pins: &[],
    }),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    validate_route(&contract.provider_id, context)
}

fn bf16_tier(quant: Option<Quant>) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant,
        component_precision_floors: &[],
    }
}

/// The weights-free registry-conformance identity: the same (route, tier) coordinate in a namespace
/// that can never collide with [`production_calibration_fingerprint`], so a fixture contract can
/// never be filed as evidence of a real load — and, unlike the single shared string it replaces, it
/// tells the eighteen registry surfaces apart.
pub fn weights_free_calibration_fingerprint(provider_id: &str, spec: &LoadSpec) -> Option<String> {
    let route = route_label(spec_route(provider_id, spec))?;
    let tier = calibration_tier_label(spec.quantize)?;
    Some(format!(
        "sensenova-u1-{route}-{tier}-candle-weights-free-conformance-v1"
    ))
}

/// Snapshot-read architecture axes for SenseNova-U1 (epic SC-22657, E2).
///
/// SenseNova is one of the few Candle providers whose loader genuinely parses JSON: the backbone is
/// built from [`crate::config::NeoChatConfig::from_dir`], which reads `<root>/config.json`. These
/// axes therefore read the *same* file and the *same* keys — `llm_config.num_attention_heads`,
/// `llm_config.head_dim`, `llm_config.num_hidden_layers`, and the top-level `patch_size` — so a
/// snapshot whose config disagrees with the published 8B-MoT values publishes what it actually
/// says rather than what the reference checkpoint declares.
///
/// `head_dim` mirrors [`crate::config::NeoLlmConfig::head_dim`] exactly: the explicit key wins, and
/// a config omitting it falls back to `hidden_size / num_attention_heads`.
///
/// Three axes are structurally absent and are declared absent, never zero (E2):
///
/// * `latent_channels` — SenseNova-U1 has no latent space at all; its flow-matching head emits RGB
///   patches directly, so there are no latent channels to count.
/// * `vae_spatial_scale` / `vae_temporal_scale` — the model ships no VAE (the same reason this
///   contract declares `BoundedDecode` `StructurallyNotApplicable`), so neither scale exists.
///
/// `activation_dtype_width` is the one axis not read from a config, because the loader does not read
/// it from one either: the store width is *probed from the checkpoint*. [`crate::snapshot_store_dtype`]
/// is `backbone_vb`'s own pair of calls — the resolved tier's dense weight files through the
/// always-dense RMSNorm probe, mapped by `quant::store_dtype_for` (bf16 stays bf16, anything else
/// loads f32) — so the width published here is the width the load will use, on a packed q4/q8 tier
/// as much as on `bf16/`. It stays `None` only when the snapshot ships no probe tensor: the load
/// path falls back to f32 there so that it can still load, but a contract that inherited that
/// fallback would be publishing a width it never observed.
///
/// A weights-free contract — the registry's sentinel surface path, or a single-file import —
/// publishes `MemoryArchitectureFacts::default()`: no config has been resolved to read.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    root: &Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    // The exact file `NeoChatConfig::from_dir` parses.
    let config = af::component_config(root, "");
    let llm = config.as_ref().and_then(|config| config.get("llm_config"));
    let attention_heads = af::axis_of(llm, &["num_attention_heads"]);
    gen_core::MemoryArchitectureFacts {
        attention_heads,
        // `NeoLlmConfig::head_dim()`: the explicit key, else `hidden_size / num_attention_heads`.
        head_dim: af::axis_of(llm, &["head_dim"])
            .or_else(|| af::head_dim(af::axis_of(llm, &["hidden_size"]), attention_heads)),
        transformer_blocks: af::axis_of(llm, &["num_hidden_layers"]),
        patch_size: af::axis_of(config.as_ref(), &["patch_size"]),
        // No latent space: the flow-matching head emits RGB patches directly.
        latent_channels: None,
        // SenseNova ships no VAE at all, so neither decode scale exists.
        vae_spatial_scale: None,
        vae_temporal_scale: None,
        // The store dtype `backbone_vb` will load at, probed from this snapshot's own dense
        // tensors; `None` only when there is no probe tensor to read.
        activation_dtype_width: crate::snapshot_store_dtype(root).and_then(af::dtype_width),
    }
}

/// **Understanding scope (`vqa` / `interleave`) is single-provider by construction.**
/// `crate::MODEL_ID_FAST` is the 8-step distilled *generation* variant: it has no understanding
/// loader at all — `SenseNovaUnderstanding` is only reachable through
/// `crate::load_understanding_with_spec`, which validates against `crate::MODEL_ID`, and
/// `run_vqa`/`run_interleave` exist only on that type. So the fast id is registered as a t2i/i2i
/// surface only, and the understanding surface deliberately reuses `MODEL_ID`'s registration id
/// and contract (same checkpoint, same spec, same inventory) rather than claiming a phantom
/// provider id that no generator backs.
///
/// The refusal below is nonetheless *reachable*: the fast id owns a registered
/// `MemoryRegistration`/`MemoryBehaviorRegistration`, so a caller can present a `vqa`/`interleave`
/// context to `registered_safety_check`/`registered_begin_request` for `MODEL_ID_FAST`. It must
/// fail closed there, and `registered_valid_fixture` correspondingly emits no understanding
/// fixtures for that id. Both halves are pinned by
/// `understanding_routes_are_admitted_only_on_the_quality_provider`.
fn validate_route(provider_id: &str, context: &MemoryRunContext) -> gen_core::Result<()> {
    if context.use_pid || context.overlay.is_some() || context.has_phases {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: SenseNova memory routes require plain, single-phase, non-PiD requests"
        )));
    }
    let interleave = matches!(&context.mode, MemoryMode::Other(mode) if mode == "interleave");
    let valid_batch = if interleave {
        (1..=10).contains(&context.geometry.batch)
    } else {
        ADVERTISED_GENERATION_COUNTS.contains(&context.geometry.batch)
    };
    if context.geometry.width == 0
        || context.geometry.height == 0
        || !valid_batch
        || context.geometry.frames != 1
        || context.has_reference != (context.geometry.reference_count > 0)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: invalid SenseNova memory geometry {}x{} batch={} frames={} references={} has_reference={}",
            context.geometry.width,
            context.geometry.height,
            context.geometry.batch,
            context.geometry.frames,
            context.geometry.reference_count,
            context.has_reference
        )));
    }
    let refs = context.geometry.reference_count;
    let route_ok = match &context.mode {
        MemoryMode::TextToImage => refs == 0,
        MemoryMode::ImageToImage | MemoryMode::Edit => (1..=5).contains(&refs),
        MemoryMode::Other(mode) if mode == "character_image" || mode == "edit_image" => {
            (1..=5).contains(&refs)
        }
        MemoryMode::Other(mode) if mode == "vqa" => {
            provider_id == crate::MODEL_ID
                && refs == 1
                && context.selection.strategy != MemoryStrategy::BoundedTransformerResidency
        }
        MemoryMode::Other(mode) if mode == "interleave" => {
            provider_id == crate::MODEL_ID && refs <= 10
        }
        _ => false,
    };
    if !route_ok {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: memory mode {:?} with {refs} references is not an executable SenseNova route",
            context.mode
        )));
    }
    Ok(())
}

pub(crate) fn validate_context(
    _provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    quant: Option<Quant>,
) -> gen_core::Result<()> {
    gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, bf16_tier(quant))
}

/// The decision form of [`validate_context`]: the refusal is that error's rendering, so the
/// registry and a request scope refuse with the same text.
pub(crate) fn safety_check(
    _provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    quant: Option<Quant>,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, bf16_tier(quant))
}

pub(crate) fn prepare_execution(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    transformer_blocks: usize,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    candle_gen::request_scope::prepare_candle_execution(
        MemorySafetyDecision::Accept,
        provider_id,
        device,
        contract,
        context,
        move |mut plan| {
            plan.execution.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
            plan.with_transformer_blocks(transformer_blocks)
        },
    )
}

pub(crate) fn request_scope(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    transformer_blocks: usize,
) -> gen_core::Result<candle_gen::request_scope::CandleRequestScopeCore> {
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        provider_id,
        device,
        context.geometry,
        contract.generation_memory(&context.selection),
        false,
        transformer_blocks,
        move |_use_pid, _tile_edge, _overlap| {
            Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: bounded decode is structurally not applicable"
            )))
        },
    )?;
    config.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
    config.transformer_window = contract
        .engages(
            context.selection.strategy,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .then_some(context.selection.parameters.transformer_window_size)
        .flatten();
    Ok(candle_gen::request_scope::CandleRequestScopeCore::new(
        config,
    ))
}

pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

pub(crate) fn validate_direct_operation_identity(
    provider_id: &str,
    context: &MemoryRunContext,
    actual_mode: &MemoryMode,
    actual_geometry: gen_core::MemoryGeometry,
) -> gen_core::Result<()> {
    if &context.mode == actual_mode && context.geometry == actual_geometry {
        return Ok(());
    }
    Err(gen_core::Error::Unsupported(format!(
        "{provider_id}: direct operation {}/{} references at {}x{} does not match admitted {}/{} references at {}x{}",
        actual_mode.as_key(),
        actual_geometry.reference_count,
        actual_geometry.width,
        actual_geometry.height,
        context.mode.as_key(),
        context.geometry.reference_count,
        context.geometry.width,
        context.geometry.height
    )))
}

pub(crate) fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_execution_handle,
    )
}

fn registered_execution_handle(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    prepare_execution(provider_id, Device::Cpu, contract, context, 42)
}

pub(crate) fn registered_begin_request(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    gen_core::standard_begin_request(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_scope,
    )
}

fn registered_scope(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    Ok(Some(Box::new(request_scope(
        provider_id,
        Device::Cpu,
        contract,
        context,
        42,
    )?)))
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let routes = if strategy == MemoryStrategy::BoundedTransformerResidency {
        vec![
            (MemoryMode::TextToImage, 0),
            (MemoryMode::Edit, 1),
            (MemoryMode::Other("interleave".into()), 0),
        ]
    } else {
        vec![
            (MemoryMode::TextToImage, 0),
            (MemoryMode::Edit, 1),
            (MemoryMode::Other("vqa".into()), 1),
            (MemoryMode::Other("interleave".into()), 0),
        ]
    };
    routes
        .into_iter()
        .filter(|(mode, _)| {
            contract.provider_id == crate::MODEL_ID
                || !matches!(mode, MemoryMode::Other(mode) if mode == "vqa" || mode == "interleave")
        })
        .map(|(mode, reference_count)| {
            let context = gen_core::standard_memory_behavior_context(
                contract,
                strategy,
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: spec.quantize,
                    component_precision_floors: &[],
                },
                MemoryBehaviorRoute {
                    mode,
                    reference_count,
                    use_pid: false,
                    has_phases: false,
                    overlay: None,
                },
            )?;
            let mut fixture = MemoryBehaviorFixture::new(context);
            fixture.request.prompt = "weights-free SenseNova memory behavior".into();
            Ok(fixture)
        })
        .collect()
}

/// Convert the request's selected generation-memory block into the exact attention score plan.
pub(crate) fn request_attention_budget(request: &GenerationRequest) -> u64 {
    request
        .memory
        .filter(|memory| memory.chunk_attention)
        .and_then(|memory| memory.attention_chunk_size)
        .map(u64::from)
        .unwrap_or(candle_gen::ATTN_SCORES_BUDGET as u64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{DType, Tensor};
    use gen_core::{MemorySelection, MemoryStrategyParameters};
    use std::collections::HashMap;

    fn spec(shape: LoadShape) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("C:\\models\\sensenova\\bf16".into()))
            .with_load_shape(shape)
    }

    fn write_tier_fixture(root: &Path, bits: Option<u8>) {
        let weight_dtype = if bits.is_some() {
            DType::U32
        } else {
            DType::BF16
        };
        write_tier_fixture_with_dtypes(root, bits, weight_dtype, DType::BF16);
    }

    fn write_tier_fixture_with_dtypes(
        root: &Path,
        bits: Option<u8>,
        weight_dtype: DType,
        affine_dtype: DType,
    ) {
        std::fs::create_dir_all(root).unwrap();
        let base = "language_model.model.layers.0.self_attn.k_proj";
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        match bits {
            None => {
                tensors.insert(
                    format!("{base}.weight"),
                    Tensor::zeros((2, 64), weight_dtype, &device).unwrap(),
                );
            }
            Some(bits @ (4 | 8)) => {
                let lanes = 64 * bits as usize / 32;
                tensors.insert(
                    format!("{base}.weight"),
                    Tensor::zeros((2, lanes), weight_dtype, &device).unwrap(),
                );
                tensors.insert(
                    format!("{base}.scales"),
                    Tensor::ones((2, 1), affine_dtype, &device).unwrap(),
                );
                tensors.insert(
                    format!("{base}.biases"),
                    Tensor::zeros((2, 1), affine_dtype, &device).unwrap(),
                );
            }
            Some(bits) => panic!("unsupported fixture bits {bits}"),
        }
        candle_gen::candle_core::safetensors::save(&tensors, root.join("model.safetensors"))
            .unwrap();
        let config = bits.map_or_else(
            || "{}".to_owned(),
            |bits| format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
        );
        std::fs::write(root.join("config.json"), config).unwrap();
    }

    // ------------------------------------------------------------------------------------------
    // sc-22734 (epic sc-22723 E1/E4): every shipped (route, tier) cell publishes its own
    // production calibration identity, bound to the tier `validate_numeric_tier` proved.
    // ------------------------------------------------------------------------------------------

    /// The six public catalog routes, paired with the provider that serves each.
    fn every_route() -> Vec<(&'static str, &'static str)> {
        QUALITY_ROUTES
            .iter()
            .map(|route| (crate::MODEL_ID, *route))
            .chain(
                FAST_ROUTES
                    .iter()
                    .map(|route| (crate::MODEL_ID_FAST, *route)),
            )
            .collect()
    }

    /// The three shipped tiers, as `(fixture bits, LoadSpec::quantize)`.
    const SHIPPED_TIERS: [(Option<u8>, Option<Quant>); 3] = [
        (None, None),
        (Some(4), Some(Quant::Q4)),
        (Some(8), Some(Quant::Q8)),
    ];

    /// A turnkey root under a path component carrying the route's own repository identity, so
    /// [`validate_resolved_artifact_binding`] admits it.
    fn tier_root(tmp: &Path, route: &str, bits: Option<u8>) -> PathBuf {
        let root = tmp
            .join(format!("{route}-{bits:?}"))
            .join(format!("SceneWorks__{}-mlx", route.replace('_', "-")));
        write_tier_fixture(&root, bits);
        if route.ends_with("_fast") {
            std::fs::write(root.join(crate::DISTILL_MERGED_MARKER), b"{}\n").unwrap();
        }
        root
    }

    fn tier_spec(root: &Path, route: &str, quant: Option<Quant>) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
            .with_resolved_route(route)
            .with_load_shape(LoadShape::EagerMaterialization);
        spec.quantize = quant;
        spec
    }

    /// **All eighteen shipped Candle cells publish a distinct production identity through the
    /// production seam, and the set is exactly the eighteen the SceneWorks anchor plan binds**
    /// (sc-22734). Six public catalog routes x three tiers.
    ///
    /// Mutation that fails this: restoring `Ok(build_contract(provider_id, spec, facts, None))` in
    /// `provider_contract` — production publishes no identity at all and no Candle SenseNova load
    /// can be anchored, which is the sc-22734 defect.
    #[test]
    fn every_shipped_candle_cell_publishes_its_own_production_identity() {
        let tmp = tempfile::tempdir().unwrap();
        let mut expected = std::collections::BTreeSet::new();
        let mut published = std::collections::BTreeSet::new();
        for (provider, route) in every_route() {
            let slug = route_label(route).expect("a public route has a slug");
            for (bits, quant) in SHIPPED_TIERS {
                let tier = calibration_tier_label(quant).unwrap();
                expected.insert(format!(
                    "sensenova-u1-{slug}-{tier}-candle-request-memory-ladder-v1"
                ));
                let root = tier_root(tmp.path(), route, bits);
                let spec = tier_spec(&root, route, quant);
                let label = format!("{provider} {route} {tier}");
                let contract = provider_contract(provider, &spec).unwrap();
                assert!(
                    contract.conformance_errors().is_empty(),
                    "{label}: {:?}",
                    contract.conformance_errors()
                );
                let identity = contract
                    .calibration
                    .as_ref()
                    .unwrap_or_else(|| panic!("{label}: no production identity"));
                assert_eq!(identity.load_shape, spec.load_shape, "{label}");
                assert_eq!(
                    Some(identity.fingerprint.clone()),
                    production_calibration_fingerprint(provider, &spec),
                    "{label}"
                );
                assert!(
                    published.insert(identity.fingerprint.clone()),
                    "{label}: two cells share the identity {}",
                    identity.fingerprint
                );
            }
        }
        assert_eq!(published, expected);
        assert_eq!(published.len(), every_route().len() * SHIPPED_TIERS.len());
    }

    /// **No production string is ever a weights-free string**, and the eighteen weights-free
    /// strings are themselves distinct (sc-22734). The single shared `CALIBRATION_FINGERPRINT` this
    /// replaces collided quality with fast on the registry surface.
    ///
    /// Mutation that fails this: publishing `production_calibration_fingerprint` from
    /// [`weights_free_contract`], or restoring one shared constant — a fixture contract becomes
    /// indistinguishable from measured evidence, or the routes collide.
    #[test]
    fn the_weights_free_namespace_is_per_cell_and_never_the_production_one() {
        let tmp = tempfile::tempdir().unwrap();
        let mut production = std::collections::BTreeSet::new();
        let mut weights_free = std::collections::BTreeSet::new();
        let mut expected = std::collections::BTreeSet::new();
        for (provider, route) in every_route() {
            let slug = route_label(route).unwrap();
            for (bits, quant) in SHIPPED_TIERS {
                let tier = calibration_tier_label(quant).unwrap();
                expected.insert(format!(
                    "sensenova-u1-{slug}-{tier}-candle-weights-free-conformance-v1"
                ));
                let root = tier_root(tmp.path(), route, bits);
                let spec = tier_spec(&root, route, quant);
                production.insert(
                    provider_contract(provider, &spec)
                        .unwrap()
                        .calibration
                        .unwrap()
                        .fingerprint,
                );
                assert!(
                    weights_free_contract(provider, &spec)
                        .unwrap()
                        .conformance_errors()
                        .is_empty(),
                    "{provider} {route} {tier}"
                );
                weights_free.insert(
                    weights_free_contract(provider, &spec)
                        .unwrap()
                        .calibration
                        .unwrap()
                        .fingerprint,
                );
            }
        }
        assert_eq!(weights_free, expected);
        assert_eq!(
            weights_free.len(),
            every_route().len() * SHIPPED_TIERS.len()
        );
        assert!(production.is_disjoint(&weights_free));
    }

    /// **The tier in the published string is the tier `validate_numeric_tier` proved.** A q4-packed
    /// root asked for q8 or bf16 is REFUSED outright by the production seam — the tier binding is
    /// an error on this lane, not a silent `None` — so no identity can ever be published over
    /// another tier's weights. A dense root asked for q4 is refused the same way, while the dense
    /// request publishes the bf16 identity.
    ///
    /// Mutation that fails this: publishing the identity on the `None` (no-root) branch of
    /// `provider_contract`, or before `validate_numeric_tier` — an unproven tier reaches the
    /// anchor key.
    #[test]
    fn the_production_identity_never_outruns_the_proven_tier() {
        let tmp = tempfile::tempdir().unwrap();
        for (provider, route) in every_route() {
            let slug = route_label(route).unwrap();
            let q4 = tier_root(tmp.path(), route, Some(4));
            assert_eq!(
                provider_contract(provider, &tier_spec(&q4, route, Some(Quant::Q4)))
                    .unwrap()
                    .calibration
                    .unwrap()
                    .fingerprint,
                format!("sensenova-u1-{slug}-q4-candle-request-memory-ladder-v1"),
                "{route}"
            );
            for mismatch in [Some(Quant::Q8), None] {
                assert!(
                    provider_contract(provider, &tier_spec(&q4, route, mismatch)).is_err(),
                    "{route}: q4 weights admitted a {mismatch:?} request"
                );
            }
            let dense = tier_root(tmp.path(), route, None);
            assert_eq!(
                provider_contract(provider, &tier_spec(&dense, route, None))
                    .unwrap()
                    .calibration
                    .unwrap()
                    .fingerprint,
                format!("sensenova-u1-{slug}-bf16-candle-request-memory-ladder-v1"),
                "{route}"
            );
            assert!(
                provider_contract(provider, &tier_spec(&dense, route, Some(Quant::Q4))).is_err(),
                "{route}: dense weights admitted a q4 request"
            );
            // The TABLE still answers for the request knob — the refusal is the binding's.
            assert!(production_calibration_fingerprint(
                provider,
                &tier_spec(&dense, route, Some(Quant::Q4))
            )
            .is_some());
        }
    }

    /// **A load with no resolvable snapshot root publishes NO identity** (sc-22734). Nothing about
    /// any artifact has been proven on that branch, so an anchor key there would be evidence for a
    /// load whose tier was never read — fail closed.
    ///
    /// Mutation that fails this: publishing the identity outside the `Some(inventory)` match arm.
    #[test]
    fn a_rootless_load_publishes_no_production_identity() {
        // The root must not exist, but it must still carry the route's repository component so
        // `validate_resolved_artifact_binding` passes and the refusal under test is the INVENTORY
        // branch rather than the binding. Minted from a tempfile guard (never a bare
        // `env::temp_dir()` path, which survives a panicking test and collides at the same PID)
        // and then joined with a name nothing creates inside it.
        let temp = tempfile::tempdir().unwrap();
        for (provider, route) in every_route() {
            let spec = LoadSpec::new(WeightsSource::Dir(
                temp.path()
                    .join(format!("SceneWorks__{}-mlx", route.replace('_', "-")))
                    .join("sensenova-does-not-exist"),
            ))
            .with_resolved_route(route);
            let contract = provider_contract(provider, &spec).unwrap();
            assert!(
                contract.calibration.is_none(),
                "{provider} {route}: published an identity with no inventory"
            );
            // The weights-free seam, which proves nothing by construction, still declares its own
            // conformance identity — a different namespace entirely.
            assert!(weights_free_contract(provider, &spec)
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint
                .contains("weights-free-conformance"));
        }
    }

    /// **The `_fast` route publishes an identity ONLY for the pre-merged turnkey shape** (sc-22734
    /// review). `validate_load_spec` admits a `distill_lora` component on `MODEL_ID_FAST`, and
    /// `lib.rs` merges a LoRA into the dense base at load whenever `DISTILL_MERGED_MARKER` is
    /// absent — a different resident shape from the pre-merged turnkey the campaign measures. Both
    /// marker-less and component-bearing `_fast` loads must therefore withhold the identity, while
    /// the marker-bearing turnkey still publishes and the QUALITY id (which has no distill path at
    /// all) is untouched by the guard.
    ///
    /// Mutation that fails this: removing the `fast_spec_is_the_premerged_turnkey` filter in
    /// `provider_contract` — a load-time LoRA merge is filed under the turnkey's anchor key.
    #[test]
    fn a_fast_load_that_would_merge_a_lora_publishes_no_production_identity() {
        let tmp = tempfile::tempdir().unwrap();
        for route in FAST_ROUTES {
            let provider = crate::MODEL_ID_FAST;
            // The turnkey shape `tier_root` mints (marker present, no components) still publishes.
            let turnkey = tier_root(tmp.path(), route, None);
            assert!(turnkey.join(crate::DISTILL_MERGED_MARKER).is_file());
            let published = provider_contract(provider, &tier_spec(&turnkey, route, None))
                .unwrap()
                .calibration
                .expect("the pre-merged turnkey publishes");
            assert_eq!(
                published.fingerprint,
                format!(
                    "sensenova-u1-{}-bf16-candle-request-memory-ladder-v1",
                    route_label(route).unwrap()
                ),
                "{route}"
            );

            // (a) The SAME root with the marker removed: `lib.rs` would resolve and merge the
            // co-located distill LoRA at load, so no identity may be published.
            let markerless = tmp
                .path()
                .join(format!("{route}-markerless"))
                .join(format!("SceneWorks__{}-mlx", route.replace('_', "-")));
            write_tier_fixture(&markerless, None);
            assert!(!markerless.join(crate::DISTILL_MERGED_MARKER).exists());
            assert!(
                provider_contract(provider, &tier_spec(&markerless, route, None))
                    .unwrap()
                    .calibration
                    .is_none(),
                "{route}: a marker-less _fast root published a turnkey identity"
            );

            // (b) A caller-supplied `distill_lora` component merges at load even over the
            // marker-bearing turnkey, so that spec must withhold too.
            let mut with_component = tier_spec(&turnkey, route, None);
            with_component.components.insert(
                "distill_lora".to_owned(),
                WeightsSource::File(turnkey.join(crate::distill::DISTILL_LORA_FILE)),
            );
            assert!(
                validate_load_spec(provider, &with_component).is_ok(),
                "{route}: the component is admitted by validation — the guard is what refuses it"
            );
            assert!(
                provider_contract(provider, &with_component)
                    .unwrap()
                    .calibration
                    .is_none(),
                "{route}: a component-bearing _fast spec published a turnkey identity"
            );
        }

        // The quality id has no distill path, so the guard never withholds there.
        for route in QUALITY_ROUTES {
            let root = tier_root(tmp.path(), route, None);
            assert!(
                provider_contract(crate::MODEL_ID, &tier_spec(&root, route, None))
                    .unwrap()
                    .calibration
                    .is_some(),
                "{route}: the guard withheld a quality identity"
            );
        }
    }

    /// AC (epic SC-22657, E2): the architecture axes are READ from the same `<root>/config.json`
    /// keys `NeoChatConfig::from_dir` parses — never asserted from the published 8B-MoT values —
    /// the four SenseNova structurally lacks stay absent, and the weights-free surface is empty.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        fn config_spec(temp: &Path, heads: u64) -> LoadSpec {
            std::fs::create_dir_all(temp).unwrap();
            std::fs::write(
                temp.join("config.json"),
                format!(
                    r#"{{"patch_size": 16,
                        "llm_config": {{"model_type": "qwen3", "hidden_size": 4096,
                                        "num_hidden_layers": 42, "num_attention_heads": {heads},
                                        "num_key_value_heads": 8, "head_dim": 128}},
                        "vision_config": {{"hidden_size": 1024, "llm_hidden_size": 4096,
                                           "num_channels": 3, "patch_size": 16}}}}"#
                ),
            )
            .unwrap();
            LoadSpec::new(WeightsSource::Dir(temp.to_path_buf()))
        }

        let temp = tempfile::tempdir().unwrap();
        let published = temp.path().join("published");
        let contract =
            weights_free_contract(crate::MODEL_ID, &config_spec(&published, 32)).unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // `llm_config.{num_attention_heads,head_dim,num_hidden_layers}` + `patch_size`.
                attention_heads: Some(32),
                head_dim: Some(128),
                transformer_blocks: Some(42),
                patch_size: Some(16),
                // No latent space at all: the flow-matching head emits RGB patches directly.
                latent_channels: None,
                // SenseNova ships no VAE, so neither decode scale exists to declare.
                vae_spatial_scale: None,
                vae_temporal_scale: None,
                // This snapshot ships config.json but no shards, so there is no probe tensor and no
                // observed store width; the load-path f32 fallback is not published as a fact.
                activation_dtype_width: None,
            }
        );
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The activation width is PROBED from the tier's own dense tensors and mapped through
        // `quant::store_dtype_for`, exactly as `backbone_vb` does: a bf16 checkpoint loads bf16
        // (2 B), and anything else — an f32 store here — loads f32 (4 B). Reading the width off the
        // config's `torch_dtype`, or pinning it to a crate constant, would disagree with a tier
        // whose packer emitted something else.
        for (label, probe, expected) in [
            ("bf16 store", DType::BF16, Some(2)),
            ("f32 store", DType::F32, Some(4)),
        ] {
            let root = temp.path().join(label.replace(' ', "-"));
            let spec = config_spec(&root, 32);
            candle_gen::candle_core::safetensors::save(
                &HashMap::from([(
                    "language_model.model.norm.weight".to_owned(),
                    Tensor::zeros((4,), probe, &Device::Cpu).unwrap(),
                )]),
                root.join("model.safetensors"),
            )
            .unwrap();
            let contract = weights_free_contract(crate::MODEL_ID, &spec).unwrap();
            assert_eq!(
                contract.architecture_facts.activation_dtype_width, expected,
                "{label}"
            );
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }

        // The axes are READ, not asserted: a config declaring a different head count publishes it,
        // and the omitted-`head_dim` fallback is `hidden_size / num_attention_heads` exactly as
        // `NeoLlmConfig::head_dim()` computes it.
        let other = temp.path().join("other");
        let other = weights_free_contract(crate::MODEL_ID, &config_spec(&other, 16)).unwrap();
        assert_eq!(other.architecture_facts.attention_heads, Some(16));
        let derived = temp.path().join("derived");
        std::fs::create_dir_all(&derived).unwrap();
        std::fs::write(
            derived.join("config.json"),
            br#"{"llm_config": {"hidden_size": 4096, "num_attention_heads": 32}}"#,
        )
        .unwrap();
        let derived =
            weights_free_contract(crate::MODEL_ID, &LoadSpec::new(WeightsSource::Dir(derived)))
                .unwrap();
        assert_eq!(derived.architecture_facts.head_dim, Some(128));

        // The registry's weights-free surface resolves no snapshot, so no axis is knowable.
        let surface = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert!(weights_free_contract(crate::MODEL_ID, &surface)
            .unwrap()
            .architecture_facts
            .is_empty());
    }

    /// The fused checkpoint is priced as TWO resident sets, split by the keys the loader routes,
    /// never as one number stamped into every field. The synthetic layout mirrors the real
    /// `SenseNova-U1-8B` header: understanding twins, `_mot_gen` twins, shared embeddings, the
    /// vision encoder and the FM modules.
    #[test]
    fn asset_facts_split_understanding_and_generation_paths_by_tensor_key() {
        let root = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        let bf16 = |rows: usize, cols: usize| Tensor::zeros((rows, cols), DType::BF16, &device);
        let tensors = HashMap::from([
            // understanding path: 2 * 64 * 2 B = 256 B each
            (
                "language_model.model.layers.0.self_attn.k_proj.weight".to_owned(),
                bf16(2, 64).unwrap(),
            ),
            (
                "language_model.model.layers.0.mlp.up_proj.weight".to_owned(),
                bf16(2, 64).unwrap(),
            ),
            (
                "language_model.model.layers.0.input_layernorm.weight".to_owned(),
                bf16(1, 64).unwrap(),
            ),
            (
                "language_model.model.embed_tokens.weight".to_owned(),
                bf16(4, 64).unwrap(),
            ),
            (
                "language_model.lm_head.weight".to_owned(),
                bf16(4, 64).unwrap(),
            ),
            (
                "language_model.model.norm.weight".to_owned(),
                bf16(1, 64).unwrap(),
            ),
            (
                "vision_model.embeddings.patch_embedding.weight".to_owned(),
                bf16(1, 64).unwrap(),
            ),
            // generation path
            (
                "language_model.model.layers.0.self_attn.k_proj_mot_gen.weight".to_owned(),
                bf16(2, 64).unwrap(),
            ),
            (
                "language_model.model.layers.0.mlp_mot_gen.up_proj.weight".to_owned(),
                bf16(2, 64).unwrap(),
            ),
            (
                "language_model.model.layers.0.self_attn.q_norm_hw_mot_gen.weight".to_owned(),
                bf16(1, 64).unwrap(),
            ),
            (
                "language_model.model.norm_mot_gen.weight".to_owned(),
                bf16(1, 64).unwrap(),
            ),
            (
                "fm_modules.timestep_embedder.0.weight".to_owned(),
                bf16(3, 64).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&tensors, root.path().join("model.safetensors"))
            .unwrap();
        std::fs::write(root.path().join("config.json"), "{}").unwrap();

        let facts = CheckpointInventory::capture(root.path())
            .unwrap()
            .asset_facts()
            .unwrap();
        // Rows that ride the bf16 STORE (`vb.get_unchecked`): the bulk projections, `embed_tokens`
        // and `lm_head`. Rows the loader WIDENS to f32 (`quant::get_f32`) cost twice that: every
        // norm vector, the `vision_model` tower and everything under `fm_modules`.
        let row = 64 * 2; // one bf16 row of 64
        let understanding = (2 + 2 + 4 + 4) * row + (1 + 1 + 1) * 2 * row;
        let generation = (2 + 2) * row + (1 + 1 + 3) * 2 * row;
        assert_eq!(
            facts,
            MemoryAssetFacts {
                base_bytes: understanding + generation,
                conditioning_bytes: understanding,
                transformer_bytes: generation,
                decoder_bytes: 0,
                overlay_bytes: 0,
            }
        );
        // The split is the loader's routing rule, not a substring accident on the layer index.
        assert_eq!(
            asset_component("language_model.model.layers.10.self_attn.o_proj.weight"),
            Some(AssetComponent::Understanding)
        );
        assert_eq!(
            asset_component("language_model.model.layers.10.self_attn.o_proj_mot_gen.weight"),
            Some(AssetComponent::Generation)
        );
        assert_eq!(asset_component("unexpected.weight"), None);
    }

    /// AC (epic SC-22657, E1): the contract prices what the LOADER materializes, not what the shard
    /// stores. A packed tier's `.scales` / `.biases` are stored BF16 but requested at `DType::F32`
    /// (`quant::detect_linear`), so they must be priced at 4 B per element — pricing them at their
    /// stored width halves ~11% of a q4 transformer's bytes, an under-price. The `U32` code tensor
    /// is read at its native dtype and so stays at exactly its stored bytes.
    #[test]
    fn packed_affine_planes_are_priced_at_the_f32_width_the_loader_reads() {
        let root = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        let base = "language_model.model.layers.0.self_attn.k_proj";
        // q4 over one 64-wide affine group: `[2, 64 * 4 / 32]` codes, `[2, 1]` planes.
        let lanes = 64 * 4 / 32;
        let tensors = HashMap::from([
            (
                format!("{base}.weight"),
                Tensor::zeros((2, lanes), DType::U32, &device).unwrap(),
            ),
            (
                format!("{base}.scales"),
                Tensor::ones((2, 1), DType::BF16, &device).unwrap(),
            ),
            (
                format!("{base}.biases"),
                Tensor::zeros((2, 1), DType::BF16, &device).unwrap(),
            ),
            // The always-dense store probe `snapshot_store_dtype` reads: bf16 ⇒ a 2 B store.
            (
                "language_model.model.norm.weight".to_owned(),
                Tensor::zeros((4,), DType::BF16, &device).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&tensors, root.path().join("model.safetensors"))
            .unwrap();
        std::fs::write(root.path().join("config.json"), "{}").unwrap();

        let facts = CheckpointInventory::capture(root.path())
            .unwrap()
            .asset_facts()
            .unwrap();
        let plane_elements = 2_u64; // one `[2, 1]` plane
        let codes = 2 * lanes as u64 * 4; // U32, read as stored
        let planes = 2 * plane_elements * 4; // scales + biases, at f32
        let norm = 4 * 4; // `get_f32`, not the 2 B store
        assert_eq!(
            facts,
            MemoryAssetFacts {
                base_bytes: codes + planes + norm,
                conditioning_bytes: codes + planes + norm,
                transformer_bytes: 0,
                decoder_bytes: 0,
                overlay_bytes: 0,
            }
        );
        // Stated as the property rather than only as a total: the planes are charged strictly more
        // than they occupy on disk, and by exactly the bf16 → f32 doubling.
        let stored_planes = 2 * plane_elements * 2;
        assert_eq!(planes, 2 * stored_planes);
        assert!(facts.base_bytes > codes + stored_planes + 4 * 2);
        // The class rule itself, independent of the fixture geometry.
        assert_eq!(materialized_element_width(&format!("{base}.scales"), 2), 4);
        assert_eq!(materialized_element_width(&format!("{base}.biases"), 2), 4);
        assert_eq!(materialized_element_width(&format!("{base}.weight"), 2), 2);
        assert_eq!(
            materialized_element_width("language_model.model.layers.0.input_layernorm.weight", 2),
            4
        );
        assert_eq!(
            materialized_element_width(
                "language_model.model.layers.0.self_attn.q_norm_hw_mot_gen.weight",
                2
            ),
            4
        );
        assert_eq!(
            materialized_element_width("fm_modules.fm_head.0.weight", 2),
            4
        );
        assert_eq!(
            materialized_element_width("language_model.model.embed_tokens.weight", 2),
            2
        );
    }

    /// A tensor outside the known layout fails closed instead of being folded into either path.
    #[test]
    fn asset_facts_refuse_an_unattributable_tensor() {
        let root = tempfile::tempdir().unwrap();
        let tensors = HashMap::from([
            (
                "language_model.model.layers.0.self_attn.k_proj.weight".to_owned(),
                Tensor::zeros((2, 64), DType::BF16, &Device::Cpu).unwrap(),
            ),
            (
                "new_family.weight".to_owned(),
                Tensor::zeros((2, 64), DType::BF16, &Device::Cpu).unwrap(),
            ),
        ]);
        candle_gen::candle_core::safetensors::save(&tensors, root.path().join("model.safetensors"))
            .unwrap();
        std::fs::write(root.path().join("config.json"), "{}").unwrap();
        let error = CheckpointInventory::capture(root.path())
            .unwrap()
            .asset_facts()
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("cannot attribute tensor new_family.weight"),
            "{error}"
        );
    }

    #[test]
    fn contract_declares_only_structurally_real_rungs() {
        let eager =
            weights_free_contract(crate::MODEL_ID, &spec(LoadShape::EagerMaterialization)).unwrap();
        gen_core_testkit::check_memory_strategy_contract(&eager).unwrap();
        let support = |strategy| {
            &eager
                .strategies
                .iter()
                .find(|capability| capability.strategy == strategy)
                .unwrap()
                .support
        };
        assert!(matches!(
            support(MemoryStrategy::StagedResidency),
            MemoryStrategySupport::StructurallyNotApplicable { .. }
        ));
        assert!(matches!(
            support(MemoryStrategy::BoundedDecode),
            MemoryStrategySupport::StructurallyNotApplicable { .. }
        ));
        assert_eq!(
            support(MemoryStrategy::BoundedAttention),
            &MemoryStrategySupport::Implemented
        );
        assert_eq!(
            support(MemoryStrategy::BoundedTransformerResidency),
            &MemoryStrategySupport::Missing
        );
    }

    #[test]
    fn request_budget_is_selected_only_when_attention_is_engaged() {
        let mut request = GenerationRequest {
            prompt: "x".into(),
            width: 1024,
            height: 1024,
            ..Default::default()
        };
        assert_eq!(
            request_attention_budget(&request),
            candle_gen::ATTN_SCORES_BUDGET as u64
        );
        request.memory = Some(gen_core::GenerationMemory {
            chunk_attention: true,
            attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
            ..Default::default()
        });
        assert_eq!(
            request_attention_budget(&request),
            ATTENTION_CHUNK_SIZE as u64
        );
    }

    /// The registry's synthetic identity is never production evidence.
    ///
    /// **Updated by sc-22734.** This used to assert that production published *nothing at all* —
    /// which was the defect, not the guarantee: no Candle SenseNova load could be anchored. The
    /// separation is now expressed as two disjoint NAMESPACES rather than as an absent production
    /// identity, so a fixture contract still can never be filed as evidence of a real load while
    /// every shipped cell remains measurable.
    #[test]
    fn synthetic_registry_identity_never_becomes_production_cuda_evidence() {
        let tmp = tempfile::tempdir().unwrap();
        write_tier_fixture(tmp.path(), None);
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
        let fixture = weights_free_contract(crate::MODEL_ID, &spec)
            .unwrap()
            .calibration
            .unwrap();
        let production = provider_contract(crate::MODEL_ID, &spec)
            .unwrap()
            .calibration
            .unwrap();
        assert_eq!(
            fixture.fingerprint,
            "sensenova-u1-quality-bf16-candle-weights-free-conformance-v1"
        );
        assert_eq!(
            production.fingerprint,
            "sensenova-u1-quality-bf16-candle-request-memory-ladder-v1"
        );
        assert_ne!(fixture.fingerprint, production.fingerprint);
    }

    #[test]
    fn pinned_inventory_rejects_replacement_and_shard_set_changes() {
        let tmp = tempfile::tempdir().unwrap();
        let model = tmp.path().join("model.safetensors");
        std::fs::write(&model, [1_u8; 8]).unwrap();
        std::fs::write(tmp.path().join("config.json"), "{}").unwrap();
        let inventory = CheckpointInventory::capture(tmp.path()).unwrap();
        let replacement = tmp.path().join("replacement.safetensors.tmp");
        std::fs::write(&replacement, [2_u8; 8]).unwrap();
        std::fs::rename(&replacement, &model).unwrap();
        assert!(inventory.ensure_unchanged().is_err());

        let inventory = CheckpointInventory::capture(tmp.path()).unwrap();
        let config_replacement = tmp.path().join("config.json.tmp");
        std::fs::write(&config_replacement, r#"{"crossed":true}"#).unwrap();
        std::fs::rename(&config_replacement, tmp.path().join("config.json")).unwrap();
        assert!(inventory.ensure_unchanged().is_err());

        let inventory = CheckpointInventory::capture(tmp.path()).unwrap();
        std::fs::write(
            tmp.path().join("model-00002-of-00002.safetensors"),
            [3_u8; 8],
        )
        .unwrap();
        assert!(inventory.ensure_unchanged().is_err());
    }

    /// SW-7285: a Candle-native GGML SenseNova tier (stored `U8 [out, in / 32, block_bytes]`
    /// projections, `{bits, storage: "ggml"}` provenance with no group) is the tier its block type
    /// encodes; a crossed provenance, the other request and a both-forms projection are refused.
    #[test]
    fn stored_ggml_tier_matches_its_block_width_and_storage_provenance() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("tier");
        let base = "language_model.model.layers.0.self_attn.k_proj";
        let write = |block: usize, config: &str, scales: bool| {
            std::fs::create_dir_all(&root).unwrap();
            let mut tensors = HashMap::from([(
                format!("{base}.weight"),
                Tensor::zeros((2, 2, block), DType::U8, &Device::Cpu).unwrap(),
            )]);
            if scales {
                tensors.insert(
                    format!("{base}.scales"),
                    Tensor::ones((2, 1), DType::BF16, &Device::Cpu).unwrap(),
                );
            }
            candle_gen::candle_core::safetensors::save(&tensors, root.join("model.safetensors"))
                .unwrap();
            std::fs::write(root.join("config.json"), config).unwrap();
        };
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        for (bits, block, quant, other) in
            [(4, 20, Quant::Q4, Quant::Q8), (8, 34, Quant::Q8, Quant::Q4)]
        {
            let ggml = format!(r#"{{"quantization":{{"bits":{bits},"storage":"ggml"}}}}"#);
            write(block, &ggml, false);
            validate_artifact_tier(&spec.clone().with_quant(quant)).unwrap();
            assert!(validate_artifact_tier(&spec.clone().with_quant(other)).is_err());
            assert!(validate_artifact_tier(&spec).is_err(), "dense request");
            // An affine provenance (group 64, no storage marker) crosses stored blocks.
            write(
                block,
                &format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
                false,
            );
            assert!(validate_artifact_tier(&spec.clone().with_quant(quant)).is_err());
            write(block, &ggml, true);
            assert!(validate_artifact_tier(&spec.clone().with_quant(quant)).is_err());
        }
        // SW-7285 review: a Q8_0 projection a q4 marker declares as a `--keep-q8` override is the
        // q4 tier; the same block undeclared or miscounted is refused.
        let marker = |count: usize| {
            format!(
                r#"{{"quantization":{{"bits":4,"storage":"ggml","overrides":[
                    {{"pattern":"k_proj$","bits":8,"count":{count}}}]}}}}"#
            )
        };
        write(34, &marker(1), false);
        validate_artifact_tier(&spec.clone().with_quant(Quant::Q4)).unwrap();
        write(34, &marker(2), false);
        assert!(validate_artifact_tier(&spec.clone().with_quant(Quant::Q4)).is_err());
        write(34, r#"{"quantization":{"bits":4,"storage":"ggml"}}"#, false);
        assert!(validate_artifact_tier(&spec.clone().with_quant(Quant::Q4)).is_err());
    }

    #[test]
    fn declared_numeric_tier_must_match_turnkey_provenance() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("tier");
        let base = LoadSpec::new(WeightsSource::Dir(root.clone()));

        write_tier_fixture(&root, None);
        assert!(validate_artifact_tier(&base).is_ok());
        assert!(validate_artifact_tier(&base.clone().with_quant(Quant::Q4)).is_err());

        write_tier_fixture(&root, Some(4));
        assert!(validate_artifact_tier(&base.clone().with_quant(Quant::Q4)).is_ok());
        assert!(validate_artifact_tier(&base.clone().with_quant(Quant::Q8)).is_err());
        assert!(validate_artifact_tier(&base).is_err());

        write_tier_fixture(&root, Some(8));
        assert!(validate_artifact_tier(&base.clone().with_quant(Quant::Q8)).is_ok());

        // Metadata alone can never authorize a packed tier over dense tensors.
        write_tier_fixture(&root, None);
        std::fs::write(
            root.join("config.json"),
            r#"{"quantization":{"bits":4,"group_size":64}}"#,
        )
        .unwrap();
        assert!(validate_artifact_tier(&base.clone().with_quant(Quant::Q4)).is_err());
    }

    #[test]
    fn numeric_tiers_reject_crossed_tensor_dtypes_before_loading() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("tier");
        let dense = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let q4 = dense.clone().with_quant(Quant::Q4);

        for dtype in [DType::F16, DType::F32] {
            write_tier_fixture_with_dtypes(&root, None, dtype, DType::BF16);
            assert!(validate_artifact_tier(&dense).is_err(), "dense {dtype:?}");
        }

        write_tier_fixture_with_dtypes(&root, Some(4), DType::BF16, DType::BF16);
        assert!(
            validate_artifact_tier(&q4).is_err(),
            "packed-shape BF16 weights must not masquerade as U32 codes"
        );

        write_tier_fixture_with_dtypes(&root, Some(4), DType::U32, DType::F32);
        assert!(
            validate_artifact_tier(&q4).is_err(),
            "packed affine metadata must retain exact BF16 dtype"
        );
    }

    #[test]
    fn exact_six_routes_accept_bf16_q4_q8_and_reject_cross_provider_aliases() {
        for (provider, routes) in [
            (crate::MODEL_ID, QUALITY_ROUTES),
            (crate::MODEL_ID_FAST, FAST_ROUTES),
        ] {
            for route in routes {
                for quant in [None, Some(Quant::Q4), Some(Quant::Q8)] {
                    let mut exact =
                        spec(LoadShape::EagerMaterialization).with_resolved_route(*route);
                    exact.quantize = quant;
                    let contract = weights_free_contract(provider, &exact)
                        .unwrap_or_else(|error| panic!("{provider}/{route}/{quant:?}: {error}"));
                    assert_eq!(contract.provider_id, provider);
                    assert_eq!(exact.quantize, quant);
                }
            }
        }

        let quality_as_fast =
            spec(LoadShape::EagerMaterialization).with_resolved_route(QUALITY_ROUTES[0]);
        assert!(weights_free_contract(crate::MODEL_ID_FAST, &quality_as_fast).is_err());
        let fast_as_quality =
            spec(LoadShape::EagerMaterialization).with_resolved_route(FAST_ROUTES[0]);
        assert!(weights_free_contract(crate::MODEL_ID, &fast_as_quality).is_err());
    }

    #[test]
    fn each_public_route_is_bound_to_its_repository_artifact() {
        let tmp = tempfile::tempdir().unwrap();
        for route in QUALITY_ROUTES.iter().chain(FAST_ROUTES) {
            let repository = expected_repository(route).unwrap();
            let exact = LoadSpec::new(WeightsSource::Dir(
                tmp.path().join(&repository).join("snapshots/revision/q8"),
            ))
            .with_resolved_route(*route);
            assert!(
                validate_resolved_artifact_binding(&exact).is_ok(),
                "{route}"
            );

            let crossed_route = QUALITY_ROUTES
                .iter()
                .chain(FAST_ROUTES)
                .find(|candidate| *candidate != route)
                .unwrap();
            assert!(validate_resolved_artifact_binding(
                &exact.clone().with_resolved_route(*crossed_route)
            )
            .is_err());

            // SW-7285: a Candle twin binds only once its exact row is published; until then the
            // `-candle` repository is refused at any revision.
            let twin_repository = repository.replace("-mlx", "-candle");
            match candle_twin(route) {
                Some(twin) => {
                    assert_eq!(twin.repository, twin_repository);
                    for tier in ["q4", "q8"] {
                        let bound = LoadSpec::new(WeightsSource::Dir(
                            tmp.path()
                                .join(twin.hf_cache_dir())
                                .join("snapshots")
                                .join(twin.revision)
                                .join(tier),
                        ))
                        .with_resolved_route(*route);
                        assert!(
                            validate_resolved_artifact_binding(&bound).is_ok(),
                            "{route}"
                        );
                    }
                    for (revision, tier) in [(twin.revision, "bf16"), ("revision", "q4")] {
                        let crossed = LoadSpec::new(WeightsSource::Dir(
                            tmp.path()
                                .join(twin.hf_cache_dir())
                                .join("snapshots")
                                .join(revision)
                                .join(tier),
                        ))
                        .with_resolved_route(*route);
                        assert!(validate_resolved_artifact_binding(&crossed).is_err());
                    }
                }
                None => {
                    let unpublished = LoadSpec::new(WeightsSource::Dir(
                        tmp.path()
                            .join(format!("models--SceneWorks--{twin_repository}"))
                            .join("snapshots")
                            .join("0".repeat(40))
                            .join("q4"),
                    ))
                    .with_resolved_route(*route);
                    assert!(
                        validate_resolved_artifact_binding(&unpublished).is_err(),
                        "{route}"
                    );
                }
            }
        }
    }

    #[test]
    fn direct_execution_requires_the_exact_admitted_mode_and_geometry() {
        let contract =
            weights_free_contract(crate::MODEL_ID, &spec(LoadShape::EagerMaterialization)).unwrap();
        let context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedAttention,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("vqa".into()),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        assert!(validate_direct_operation_identity(
            crate::MODEL_ID,
            &context,
            &context.mode,
            context.geometry,
        )
        .is_ok());
        assert!(validate_direct_operation_identity(
            crate::MODEL_ID,
            &context,
            &MemoryMode::Other("interleave".into()),
            context.geometry,
        )
        .is_err());
        let mut crossed_geometry = context.geometry;
        crossed_geometry.reference_count = 2;
        assert!(validate_direct_operation_identity(
            crate::MODEL_ID,
            &context,
            &context.mode,
            crossed_geometry,
        )
        .is_err());
    }

    #[test]
    fn advertised_mode_census_keeps_direct_modes_quality_only() {
        for provider_id in [crate::MODEL_ID, crate::MODEL_ID_FAST] {
            let contract =
                weights_free_contract(provider_id, &spec(LoadShape::EagerMaterialization)).unwrap();
            for (mode, reference_count, supported) in [
                (MemoryMode::TextToImage, 0, true),
                (MemoryMode::Edit, 1, true),
                (MemoryMode::Other("character_image".into()), 5, true),
                (
                    MemoryMode::Other("vqa".into()),
                    1,
                    provider_id == crate::MODEL_ID,
                ),
                (
                    MemoryMode::Other("interleave".into()),
                    0,
                    provider_id == crate::MODEL_ID,
                ),
            ] {
                let interleave = matches!(&mode, MemoryMode::Other(name) if name == "interleave");
                let mut context = gen_core::standard_memory_behavior_context(
                    &contract,
                    MemoryStrategy::BoundedAttention,
                    MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                    MemoryBehaviorRoute {
                        mode,
                        reference_count,
                        use_pid: false,
                        has_phases: false,
                        overlay: None,
                    },
                )
                .unwrap();
                if interleave {
                    context.geometry.batch = 10;
                }
                assert_eq!(
                    validate_context(provider_id, &contract, &context, None).is_ok(),
                    supported,
                    "{provider_id} {}/{}",
                    context.mode.as_key(),
                    reference_count
                );
            }
        }
    }

    #[test]
    fn calibrated_admission_conforms_to_the_advertised_generation_count_table() {
        let load_spec = spec(LoadShape::EagerMaterialization);
        for provider_id in [crate::MODEL_ID, crate::MODEL_ID_FAST] {
            let contract = weights_free_contract(provider_id, &load_spec).unwrap();
            for (count, expected_admission) in [
                (0, false),
                (1, true),
                (2, true),
                (3, false),
                (4, true),
                (5, false),
            ] {
                let mut context = gen_core::standard_memory_behavior_context(
                    &contract,
                    MemoryStrategy::BoundedAttention,
                    MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                    MemoryBehaviorRoute {
                        mode: MemoryMode::TextToImage,
                        reference_count: 0,
                        use_pid: false,
                        has_phases: false,
                        overlay: None,
                    },
                )
                .unwrap();
                context.geometry.batch = count;
                let admission =
                    registered_begin_request(provider_id, &load_spec, &contract, &context);
                if expected_admission {
                    assert!(
                        admission.is_ok(),
                        "{provider_id}: calibrated count {count} must be admitted"
                    );
                } else {
                    let error = match admission {
                        Ok(_) => panic!(
                            "{provider_id}: unsupported/unfitted count {count} must be refused"
                        ),
                        Err(error) => error,
                    };
                    let gen_core::Error::Unsupported(reason) = error else {
                        panic!(
                            "{provider_id}: unsupported/unfitted count {count} must use the shared typed refusal"
                        );
                    };
                    assert_eq!(
                        safety_check(provider_id, &contract, &context, None),
                        MemorySafetyDecision::Reject {
                            reason: format!("unsupported: {reason}"),
                        },
                        "{provider_id}: registry admission and request scope must preserve the same refusal"
                    );
                }
            }
        }
    }

    #[test]
    fn interleave_admission_binds_one_through_ten_generated_images() {
        let contract =
            weights_free_contract(crate::MODEL_ID, &spec(LoadShape::EagerMaterialization)).unwrap();
        for count in 1..=10 {
            let mut context = gen_core::standard_memory_behavior_context(
                &contract,
                MemoryStrategy::BoundedAttention,
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
                MemoryBehaviorRoute {
                    mode: MemoryMode::Other("interleave".into()),
                    reference_count: 0,
                    use_pid: false,
                    has_phases: false,
                    overlay: None,
                },
            )
            .unwrap();
            context.geometry.batch = count;
            assert!(validate_context(crate::MODEL_ID, &contract, &context, None).is_ok());
        }
        for count in [0, 11] {
            let mut context = gen_core::standard_memory_behavior_context(
                &contract,
                MemoryStrategy::BoundedAttention,
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: None,
                    component_precision_floors: &[],
                },
                MemoryBehaviorRoute {
                    mode: MemoryMode::Other("interleave".into()),
                    reference_count: 0,
                    use_pid: false,
                    has_phases: false,
                    overlay: None,
                },
            )
            .unwrap();
            context.geometry.batch = count;
            assert!(validate_context(crate::MODEL_ID, &contract, &context, None).is_err());
        }
    }

    #[test]
    fn an_existing_but_incomplete_snapshot_fails_contract_construction() {
        let root = tempfile::tempdir().unwrap();
        let exact = LoadSpec::new(WeightsSource::Dir(root.path().to_path_buf()))
            .with_resolved_route(QUALITY_ROUTES[0]);
        assert!(provider_contract(crate::MODEL_ID, &exact).is_err());
    }

    /// Understanding scope is single-provider (see `validate_route`'s doc). Pin BOTH halves through
    /// the registered behavior seam a caller actually reaches: `MODEL_ID` ADMITS `vqa`/`interleave`,
    /// and `MODEL_ID_FAST` refuses them with the exact typed route refusal — not merely "some
    /// error", which the geometry/prerequisite guards above would also produce.
    #[test]
    fn understanding_routes_are_admitted_only_on_the_quality_provider() {
        let load_spec = spec(LoadShape::EagerMaterialization);
        for (mode, reference_count) in [
            (MemoryMode::Other("vqa".into()), 1_u32),
            (MemoryMode::Other("interleave".into()), 0),
        ] {
            let route = |provider_id: &str| {
                let contract = weights_free_contract(provider_id, &load_spec).unwrap();
                let context = gen_core::standard_memory_behavior_context(
                    &contract,
                    MemoryStrategy::BoundedAttention,
                    MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: None,
                        component_precision_floors: &[],
                    },
                    MemoryBehaviorRoute {
                        mode: mode.clone(),
                        reference_count,
                        use_pid: false,
                        has_phases: false,
                        overlay: None,
                    },
                )
                .unwrap();
                (contract, context)
            };

            let (contract, context) = route(crate::MODEL_ID);
            registered_prepare_execution(crate::MODEL_ID, &load_spec, &contract, &context)
                .unwrap_or_else(|error| {
                    panic!("{mode:?} must be admitted on the quality provider: {error}")
                })
                .expect("SenseNova always installs an execution handle");
            registered_begin_request(crate::MODEL_ID, &load_spec, &contract, &context)
                .unwrap_or_else(|error| {
                    panic!("{mode:?} must be admitted on the quality provider: {error}")
                })
                .expect("SenseNova always installs a request scope");

            let (contract, context) = route(crate::MODEL_ID_FAST);
            assert!(registered_prepare_execution(
                crate::MODEL_ID_FAST,
                &load_spec,
                &contract,
                &context
            )
            .is_err());
            let refusal =
                registered_begin_request(crate::MODEL_ID_FAST, &load_spec, &contract, &context)
                    .err()
                    .expect("understanding has no fast loader; the fast route must fail closed");
            let gen_core::Error::Unsupported(reason) = &refusal else {
                panic!("fast understanding refusal must be Unsupported, got {refusal:?}");
            };
            assert_eq!(
                reason,
                &format!(
                    "{}: memory mode {mode:?} with {reference_count} references is not an executable SenseNova route",
                    crate::MODEL_ID_FAST
                )
            );
            // The weights-free conformance fixtures must agree with that refusal rather than
            // handing the fast id an understanding route it can never execute.
            let fixtures =
                registered_valid_fixture(&load_spec, &contract, MemoryStrategy::BoundedAttention)
                    .unwrap();
            assert!(
                fixtures.iter().all(|fixture| fixture.context.mode != mode),
                "fast fixtures must not offer {mode:?}"
            );
        }
    }

    #[test]
    fn vqa_refuses_generation_only_transformer_window() {
        let contract =
            weights_free_contract(crate::MODEL_ID, &spec(LoadShape::DeferredMaterialization))
                .unwrap();
        let selection = MemorySelection {
            strategy: MemoryStrategy::BoundedTransformerResidency,
            parameters: MemoryStrategyParameters {
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                transformer_window_size: Some(TRANSFORMER_WINDOW_SIZE),
                transformer_window_component: Some(TransformerComponent::Dit),
                ..Default::default()
            },
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
        };
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("vqa".into()),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        context.selection = selection;
        assert!(matches!(
            safety_check(crate::MODEL_ID, &contract, &context, None),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// sc-27307: every production calibration fingerprint, byte for byte, pinned before the table
    /// conversion and after it — six routes by three tiers, plus the unshipped cells.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        let routes = [
            ("sensenova_u1_8b", "quality"),
            ("sensenova_u1_8b_fast", "fast"),
            ("sensenova_u1_8b_infographic_v2", "infographic2"),
            ("sensenova_u1_8b_infographic_v2_fast", "infographic2-fast"),
            ("sensenova_u1_8b_infographic_v3", "infographic3"),
            ("sensenova_u1_8b_infographic_v3_fast", "infographic3-fast"),
        ];
        for (route, slug) in routes {
            for (quant, tier) in [
                (None, "bf16"),
                (Some(Quant::Q4), "q4"),
                (Some(Quant::Q8), "q8"),
            ] {
                let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir("/pin".into()));
                spec.quantize = quant;
                spec.resolved_route = Some(route.to_owned());
                assert_eq!(
                    production_calibration_fingerprint(crate::MODEL_ID, &spec),
                    Some(format!(
                        "sensenova-u1-{slug}-{tier}-candle-request-memory-ladder-v1"
                    )),
                    "{route} {tier}"
                );
            }
        }
        let mut plain = LoadSpec::new(gen_core::WeightsSource::Dir("/pin".into()));
        assert_eq!(
            production_calibration_fingerprint(crate::MODEL_ID_FAST, &plain).as_deref(),
            Some("sensenova-u1-fast-bf16-candle-request-memory-ladder-v1")
        );
        plain.quantize = Some(Quant::Nvfp4);
        assert_eq!(
            production_calibration_fingerprint(crate::MODEL_ID, &plain),
            None
        );
        plain.quantize = None;
        plain.resolved_route = Some("sensenova_unknown".to_owned());
        assert_eq!(
            production_calibration_fingerprint(crate::MODEL_ID, &plain),
            None
        );
    }
}
