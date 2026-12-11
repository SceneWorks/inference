//! Exact request-scoped Candle/CUDA memory contract for the three shipped SD3.5 routes.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::snapshot_inventory::{hex_lower, update_framed};
use candle_gen::gen_core::snapshot_source::{path_components, SceneWorksSnapshot, TierSources};
#[cfg(test)]
use candle_gen::gen_core::MemoryStrategySupport;
use candle_gen::gen_core::{
    self, AdapterKind, GenerationMemory, GenerationRequest, LoadSpec, MemoryAssetFacts,
    MemoryComponentKind, MemoryComponentResidency, MemoryFormulaVariable, MemoryGeometry,
    MemoryMode, MemoryNumericTier, MemoryProviderContract, MemoryResidentComponent,
    MemoryRunContext, MemoryRunHandle, MemorySafetyDecision, MemoryStrategy, Precision,
    PreparedMemoryExecution, Quant, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryDerivationMode, RouteMemoryFormulaSpec,
    RouteMemoryLoadRules, RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RouteStagedResidencyMode, RouteSynchronizedPhaseRelease, WeightsSource,
};
use candle_gen::gen_core::{
    MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryBudget, MemoryCacheState,
    MemoryCalibrationIdentity, MemoryOptimizationAuthority,
};
use sha2::{Digest, Sha256};

pub const REQUEST_EVIDENCE_REVISION: &str = "sd3.5-candle-request-contract-v1";
pub const PHYSICAL_RECEIPT_PREFIX: &str = "sd3.5.candle.physical.sha256:";
pub const ADAPTER_RECEIPT_PREFIX: &str = "sd3.5.adapters.ordered-additive.sha256:";
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_OVERLAP: u32 = 128;
pub const DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const ATTENTION_CHUNK_SIZES: &[u32] = &[ATTENTION_CHUNK_SIZE];
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const TRANSFORMER_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];
const SD3_ADDITIONAL_PREREQUISITES: &[gen_core::RoutePrerequisiteEdge] =
    &[gen_core::RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: gen_core::MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: gen_core::RoutePrerequisiteEmission::WhenStrategyImplemented,
    }];

const COMMON_TIER_FILES: &[&str] = &[
    "LICENSE.md",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model.fp16.safetensors",
    "text_encoder/model.safetensors",
    "text_encoder_2/config.json",
    "text_encoder_2/model.fp16.safetensors",
    "text_encoder_2/model.safetensors",
    "text_encoder_3/config.json",
    "text_encoder_3/model-00001-of-00002.safetensors",
    "text_encoder_3/model-00002-of-00002.safetensors",
    "text_encoder_3/model.fp16-00001-of-00002.safetensors",
    "text_encoder_3/model.fp16-00002-of-00002.safetensors",
    "text_encoder_3/model.safetensors.index.fp16.json",
    "text_encoder_3/model.safetensors.index.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer_2/merges.txt",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/vocab.json",
    "tokenizer_3/special_tokens_map.json",
    "tokenizer_3/spiece.model",
    "tokenizer_3/tokenizer.json",
    "tokenizer_3/tokenizer_config.json",
    "transformer/config.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sd35Route {
    Large,
    LargeTurbo,
    Medium,
}

impl Sd35Route {
    pub const fn provider_id(self) -> &'static str {
        match self {
            Self::Large => crate::MODEL_ID,
            Self::LargeTurbo => crate::MODEL_ID_TURBO,
            Self::Medium => crate::MODEL_ID_MEDIUM,
        }
    }

    pub const fn repository(self) -> &'static str {
        match self {
            Self::Large => "sd3.5-large-mlx",
            Self::LargeTurbo => "sd3.5-large-turbo-mlx",
            Self::Medium => "sd3.5-medium-mlx",
        }
    }

    pub const fn revision(self) -> &'static str {
        match self {
            Self::Large => "0cf819d00d30d296cee58e02c59b0daa5b8ede89",
            Self::LargeTurbo => "e9166f4632ec64f74d560be3ac778d346f89a364",
            Self::Medium => "5413e962bb326db248be2026a93b147c323392b6",
        }
    }

    /// The published Candle-native GGML twin of this route's q4/q8 tiers (SW-7285), which
    /// SceneWorks resolves on Windows/Linux instead of the MLX tree. `None` until it is published:
    /// add the exact `SceneWorksSnapshot::new("sd3.5-…-candle", "<rev>")` row here.
    pub const fn candle_twin(self) -> Option<SceneWorksSnapshot> {
        match self {
            Self::Large => Some(SceneWorksSnapshot::new(
                "sd3.5-large-candle",
                "4924caaf5648ea61562a6e9bdd780d7b4bfc1426",
            )),
            Self::LargeTurbo => Some(SceneWorksSnapshot::new(
                "sd3.5-large-turbo-candle",
                "478ff0921a9170e8d9ced8d53023ad9fba97530c",
            )),
            Self::Medium => Some(SceneWorksSnapshot::new(
                "sd3.5-medium-candle",
                "546b11d6e36a74caa8bf0add74fa2e31af861406",
            )),
        }
    }

    /// Every exact identity a tier root of this route may be bound to.
    pub const fn sources(self) -> TierSources {
        TierSources {
            primary: SceneWorksSnapshot::new(self.repository(), self.revision()),
            candle_twin: self.candle_twin(),
        }
    }

    /// The production calibration identity this route publishes once a physical load receipt has
    /// admitted its artifact (sc-22730, epic sc-22723 E1/E4).
    ///
    /// These are exactly the strings the SceneWorks manifest already declares for the three
    /// `candle.memoryStrategyContract` blocks. Until now the provider published
    /// `calibration: None` on every path, so the declaration named an identity the loaded contract
    /// could never return and a memory anchor had nothing to bind: the SceneWorks capture arm reads
    /// `contract.calibration` off the loaded generator and refuses a contract without one.
    ///
    /// The identity is keyed on the ROUTE, not on the tier, and deliberately not on the offload
    /// policy or the load shape: `Sd35Route::repository()`/`revision()` pin one artifact family per
    /// route, `MemoryCalibrationIdentity::load_shape` carries the materialization axis separately,
    /// and the tier is carried by the receipt that authorises publication at all (see
    /// `production_calibration_identity`). All three tiers of one route share the shipped
    /// snapshot's ladder, which is why one row in the manifest covers `["q4", "q8", "bf16"]`.
    /// A q4/q8 root bound to the route's Candle twin (SW-7285) publishes the same identity; its
    /// resident bytes are still priced from its own stored-GGML headers by the receipt.
    pub const fn production_calibration_fingerprint(self) -> &'static str {
        match self {
            Self::Large => "sd35-large-candle-resident-staged-v1",
            Self::LargeTurbo => "sd35-large-turbo-candle-resident-staged-v1",
            Self::Medium => "sd35-medium-candle-resident-staged-v1",
        }
    }

    fn from_provider(provider_id: &str) -> gen_core::Result<Self> {
        match provider_id {
            crate::MODEL_ID => Ok(Self::Large),
            crate::MODEL_ID_TURBO => Ok(Self::LargeTurbo),
            crate::MODEL_ID_MEDIUM => Ok(Self::Medium),
            _ => Err(gen_core::Error::Unsupported(format!(
                "unknown SD3.5 memory provider {provider_id}"
            ))),
        }
    }

    fn public_geometries(self) -> &'static [(u32, u32)] {
        const LARGE: &[(u32, u32)] = &[
            (1024, 1024),
            (1152, 896),
            (896, 1152),
            (1216, 832),
            (832, 1216),
            (1344, 768),
            (768, 1344),
        ];
        const MEDIUM: &[(u32, u32)] = &[
            (1024, 1024),
            (1440, 1440),
            (1152, 896),
            (896, 1152),
            (1216, 832),
            (832, 1216),
            (1344, 768),
            (768, 1344),
        ];
        match self {
            Self::Large | Self::LargeTurbo => LARGE,
            Self::Medium => MEDIUM,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileReceipt {
    lexical_path: PathBuf,
    canonical_path: PathBuf,
    projected_resident_bytes: u64,
    pin: gen_core::PinnedWeightsFile,
}

impl FileReceipt {
    fn capture(
        spec: &LoadSpec,
        path: &Path,
        projected_resident_bytes: u64,
    ) -> gen_core::Result<Self> {
        if projected_resident_bytes == 0 {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 component {} has zero realized bytes",
                path.display()
            )));
        }
        let pin = prepared_or_current_pin(spec, path)?;
        let receipt = Self {
            lexical_path: pin.loader_path().to_path_buf(),
            canonical_path: pin.canonical_target_path().to_path_buf(),
            projected_resident_bytes,
            pin,
        };
        receipt.ensure_unchanged()?;
        Ok(receipt)
    }

    fn ensure_unchanged(&self) -> gen_core::Result<()> {
        self.pin.verify_unchanged()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdapterReceipt {
    pub order: usize,
    pub kind: AdapterKind,
    pub scale_bits: u32,
    pub realized_bytes: u64,
    file: FileReceipt,
}

#[derive(Clone, Debug)]
pub struct Sd35LoadReceipt {
    pub route: Sd35Route,
    /// The exact identity `validate_snapshot_binding` bound the root to: the route's MLX tree or
    /// its Candle twin. Every receipt digest names this one, never the route's default.
    pub source: SceneWorksSnapshot,
    pub tier: Option<Quant>,
    pub group_size: Option<usize>,
    root: PathBuf,
    inventory: Vec<(PathBuf, gen_core::PinnedWeightsFile)>,
    transformer_config: gen_core::PinnedWeightsFile,
    pub components: gen_core::PerComponentBytes,
    pub adapters: Vec<AdapterReceipt>,
    physical_identity: String,
}

impl Sd35LoadReceipt {
    pub fn capture(route: Sd35Route, spec: &LoadSpec) -> gen_core::Result<Self> {
        validate_load_shape(route, spec)?;
        let WeightsSource::Dir(root) = &spec.weights else {
            unreachable!("validated directory source")
        };
        let source = validate_snapshot_binding(root, route)?;
        let root = std::path::absolute(root)?;
        let inventory_paths = exact_inventory(&root, route)?;
        let mut inventory = Vec::with_capacity(inventory_paths.len());
        for path in inventory_paths {
            let pin = prepared_or_current_pin(spec, &path)?;
            inventory.push((path, pin));
        }
        let config = prepared_or_current_pin(spec, &root.join("transformer/config.json"))?;
        let transformer_paths = direct_safetensors(&root.join("transformer"))?;
        let (tier, group_size, transformer_bytes) =
            inspect_transformer(&transformer_paths, &config)?;
        let expected_tier = tier_from_root(&root)?;
        if tier != expected_tier {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: path tier crossed physical transformer headers",
                route.provider_id()
            )));
        }
        let text_encoder = ["text_encoder", "text_encoder_2", "text_encoder_3"]
            .iter()
            .try_fold(0_u64, |total, sub| {
                selected_float_bytes(&direct_safetensors(&root.join(sub))?, 2)
                    .and_then(|bytes| checked_add(total, bytes, "text encoder bytes"))
            })?;
        let vae_paths = direct_safetensors(&root.join("vae"))?;
        // The autoencoder is materialized TWICE, at two widths, over two different key subsets
        // (epic SC-22657, E1):
        //
        // * `pipeline::load_decoder` builds the whole `AutoEncoderKL` at the pipeline dtype —
        //   bf16 — on every route, and
        // * `pipeline::load_vae_encoder` builds a *separate* raw `VaeEncoder` over the `encoder.`
        //   prefix at `vae::ENC_DTYPE` (f32) on the img2img / `Reference` route, which the
        //   generator caches for the rest of the load.
        //
        // Both are charged, each at the width its own loader lands it at. The previous
        // `vae_bf16.max(vae_f32)` was neither: `max` always selects the f32 total, so the decoder
        // field carried exactly twice the bf16 `AutoEncoderKL` a t2i load holds — a stamped
        // "widest phase" literal rather than any quantity the loader materializes. A txt2img-only
        // load never builds the f32 encoder, but the contract carries no route discriminator, and
        // the conservative direction is to declare the encoder that a cached img2img load does
        // hold. One network, one field: both materializations are the autoencoder, so they are
        // charged once, together, in `decoder_bytes`.
        let vae_decoder_bf16 = selected_float_bytes(&vae_paths, 2)?;
        let vae_encoder_f32 =
            selected_float_bytes_where(&vae_paths, 4, |name| name.starts_with("encoder."))?;
        let adapters = capture_adapters(spec)?;
        let components = gen_core::PerComponentBytes {
            text_encoder,
            dit: transformer_bytes,
            vae: checked_add(vae_decoder_bf16, vae_encoder_f32, "VAE bytes")?,
        };
        let physical_identity = physical_identity(route, source, tier, &inventory, &adapters);
        let receipt = Self {
            route,
            source,
            tier,
            group_size,
            root,
            inventory,
            transformer_config: config,
            components,
            adapters,
            physical_identity,
        };
        receipt.ensure_unchanged()?;
        Ok(receipt)
    }

    pub fn ensure_unchanged(&self) -> gen_core::Result<()> {
        let current = exact_inventory(&self.root, self.route)?;
        let expected = self
            .inventory
            .iter()
            .map(|(path, _)| path.clone())
            .collect::<Vec<_>>();
        if current != expected {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: immutable tier inventory changed after admission",
                self.route.provider_id()
            )));
        }
        for (_, pin) in &self.inventory {
            pin.verify_unchanged()?;
        }
        self.transformer_config.verify_unchanged()?;
        let physical = inspect_transformer(
            &direct_safetensors(&self.root.join("transformer"))?,
            &self.transformer_config,
        )?;
        if physical.0 != self.tier || physical.1 != self.group_size {
            return Err(gen_core::Error::Unsupported(
                "SD3.5 transformer packing changed after admission".into(),
            ));
        }
        for adapter in &self.adapters {
            adapter.file.ensure_unchanged()?;
        }
        Ok(())
    }

    pub fn physical_identity(&self) -> &str {
        &self.physical_identity
    }

    pub fn adapter_identity(&self) -> Option<String> {
        if self.adapters.is_empty() {
            return None;
        }
        let mut digest = Sha256::new();
        update_framed(&mut digest, self.route.provider_id().as_bytes());
        update_framed(&mut digest, self.source.repository.as_bytes());
        update_framed(&mut digest, self.source.revision.as_bytes());
        for adapter in &self.adapters {
            update_framed(&mut digest, &(adapter.order as u64).to_le_bytes());
            update_framed(
                &mut digest,
                match adapter.kind {
                    AdapterKind::Lora => b"lora",
                    AdapterKind::Lokr => b"lokr",
                },
            );
            update_framed(&mut digest, &adapter.scale_bits.to_le_bytes());
            update_framed(&mut digest, &adapter.realized_bytes.to_le_bytes());
            update_framed(
                &mut digest,
                adapter.file.lexical_path.as_os_str().as_encoded_bytes(),
            );
            update_framed(
                &mut digest,
                adapter.file.canonical_path.as_os_str().as_encoded_bytes(),
            );
            update_framed(&mut digest, &adapter.file.pin.content_or_identity_digest());
        }
        Some(format!(
            "{ADAPTER_RECEIPT_PREFIX}{}",
            hex_lower(&digest.finalize())
        ))
    }
}

fn checked_add(left: u64, right: u64, label: &str) -> gen_core::Result<u64> {
    left.checked_add(right)
        .ok_or_else(|| gen_core::Error::Unsupported(format!("SD3.5 {label} overflow")))
}

fn prepared_or_current_pin(
    spec: &LoadSpec,
    path: &Path,
) -> gen_core::Result<gen_core::PinnedWeightsFile> {
    if spec.prepared_file_pins().is_prepared() {
        let absolute = std::path::absolute(path)?;
        spec.prepared_file_pins()
            .get(&absolute)
            .cloned()
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "SD3.5 prepared load receipt is missing {}",
                    absolute.display()
                ))
            })
    } else {
        gen_core::PinnedWeightsFile::pin(path)
    }
}

fn validate_load_shape(route: Sd35Route, spec: &LoadSpec) -> gen_core::Result<()> {
    if spec.resolved_route.as_deref() != Some(route.provider_id()) {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: exact resolved_route is required",
            route.provider_id()
        )));
    }
    if spec.precision != Precision::Bf16 || spec.quantize.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: physical q4/q8/bf16 turnkeys require precision=Bf16 and quantize=None",
            route.provider_id()
        )));
    }
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: requires a turnkey snapshot directory",
            route.provider_id()
        )));
    }
    if spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: control, IP, PiD, identity, and external components are unsupported",
            route.provider_id()
        )));
    }
    Ok(())
}

/// Bind the tier root to one exact identity of `route`: its MLX tree at any tier, or its published
/// Candle twin at q4/q8 (SW-7285). Every other repository or revision is refused.
fn validate_snapshot_binding(
    root: &Path,
    route: Sd35Route,
) -> gen_core::Result<SceneWorksSnapshot> {
    let components = path_components(&std::path::absolute(root)?);
    let tier = components.last().map(String::as_str).unwrap_or_default();
    if !matches!(tier, "q4" | "q8" | "bf16") {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: path must end in q4, q8, or bf16",
            route.provider_id()
        )));
    }
    let sources = route.sources();
    sources
        .bind(&components, tier)
        .map(|(source, _)| source)
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{}: source must be exact {}",
                route.provider_id(),
                sources.describe(tier)
            ))
        })
}

fn expected_inventory(route: Sd35Route, tier: &str) -> Vec<String> {
    let mut files = COMMON_TIER_FILES
        .iter()
        .map(|file| (*file).to_owned())
        .collect::<Vec<_>>();
    match tier {
        "q4" | "q8" => files.push("transformer/diffusion_pytorch_model.safetensors".into()),
        "bf16" if route == Sd35Route::Medium => {
            files.push("transformer/diffusion_pytorch_model.safetensors".into())
        }
        "bf16" => {
            files.extend([
                "transformer/diffusion_pytorch_model-00001-of-00002.safetensors".into(),
                "transformer/diffusion_pytorch_model-00002-of-00002.safetensors".into(),
                "transformer/diffusion_pytorch_model.safetensors.index.json".into(),
            ]);
        }
        _ => {}
    }
    files.sort();
    files
}

/// The shared snapshot-inventory policy (sc-27253). No marker refusal: the exact-inventory set
/// comparison already fails a stray partial-download file as an extra entry.
fn collect_files(root: &Path, out: &mut Vec<PathBuf>) -> gen_core::Result<()> {
    out.extend(gen_core::snapshot_inventory::collect_regular_files(
        "SD3.5",
        root,
        gen_core::snapshot_inventory::InventoryPolicy::STRUCTURAL,
    )?);
    Ok(())
}

fn exact_inventory(root: &Path, route: Sd35Route) -> gen_core::Result<Vec<PathBuf>> {
    let tier = root
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    let mut actual = Vec::new();
    collect_files(root, &mut actual)?;
    actual.sort();
    let mut relative = actual
        .iter()
        .map(|path| {
            path.strip_prefix(root)
                .map(|value| value.to_string_lossy().replace('\\', "/"))
                .map_err(|_| {
                    gen_core::Error::Unsupported("SD3.5 inventory escaped tier root".into())
                })
        })
        .collect::<gen_core::Result<Vec<_>>>()?;
    relative.sort();
    let expected = expected_inventory(route, tier);
    if relative != expected {
        let expected_set = expected.iter().collect::<BTreeSet<_>>();
        let actual_set = relative.iter().collect::<BTreeSet<_>>();
        let missing = expected_set
            .difference(&actual_set)
            .copied()
            .collect::<Vec<_>>();
        let extra = actual_set
            .difference(&expected_set)
            .copied()
            .collect::<Vec<_>>();
        return Err(gen_core::Error::Unsupported(format!(
            "{}: immutable {tier} inventory differs from upstream; missing={missing:?} extra={extra:?}",
            route.provider_id()
        )));
    }
    Ok(actual)
}

fn direct_safetensors(dir: &Path) -> gen_core::Result<Vec<PathBuf>> {
    let mut files = std::fs::read_dir(dir)
        .map_err(|error| {
            gen_core::Error::Unsupported(format!(
                "SD3.5 cannot inventory {}: {error}",
                dir.display()
            ))
        })?
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| {
            path.extension().and_then(|ext| ext.to_str()) == Some("safetensors")
                && !gen_core::weightsmeta::is_hidden_file(path)
        })
        .collect::<Vec<_>>();
    files.sort();
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "SD3.5 component {} contains no safetensors",
            dir.display()
        )));
    }
    Ok(files)
}

fn selected_headers(
    paths: &[PathBuf],
) -> gen_core::Result<BTreeMap<String, gen_core::weightsmeta::SafetensorsTensorHeader>> {
    let mut selected = BTreeMap::new();
    // The production mmap loader is lexical last-file-wins. Preserve that exact duplicate policy.
    for path in paths {
        for header in gen_core::weightsmeta::safetensors_path_tensor_headers(path)? {
            selected.insert(header.name.clone(), header);
        }
    }
    if selected.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "SD3.5 selected tensor inventory is empty".into(),
        ));
    }
    Ok(selected)
}

fn selected_float_bytes(paths: &[PathBuf], realized_width: u64) -> gen_core::Result<u64> {
    selected_float_bytes_where(paths, realized_width, |_| true)
}

/// [`selected_float_bytes`] restricted to the tensors `keep` admits — the seam a component that is
/// materialized twice, at two widths, over two different key subsets needs.
fn selected_float_bytes_where(
    paths: &[PathBuf],
    realized_width: u64,
    keep: impl Fn(&str) -> bool,
) -> gen_core::Result<u64> {
    use gen_core::weightsmeta::Dtype;
    selected_headers(paths)?
        .values()
        .try_fold(0_u64, |total, header| {
            if !matches!(header.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                return Err(gen_core::Error::Unsupported(format!(
                    "SD3.5 dense component tensor {} must be floating point, got {:?}",
                    header.name, header.dtype
                )));
            }
            if !keep(&header.name) {
                return Ok(total);
            }
            checked_add(
                total,
                header.materialized_bytes(realized_width)?,
                "component bytes",
            )
        })
}

/// The transformer config's packed `(bits, group)` and, for a stored-GGML tier, its width
/// declaration (`bits` plus any `overrides`, SW-7285).
type ConfigQuant = (
    Option<(u8, usize)>,
    Option<candle_gen::quant::stored_ggml::StoredGgmlWidths>,
);

fn config_quant(config: &gen_core::PinnedWeightsFile) -> gen_core::Result<ConfigQuant> {
    config.read_unchanged(|path| {
        let value: serde_json::Value = serde_json::from_reader(std::fs::File::open(path)?)
            .map_err(|error| {
                gen_core::Error::Unsupported(format!(
                    "SD3.5 malformed transformer config {}: {error}",
                    path.display()
                ))
            })?;
        let widths = candle_gen::quant::stored_ggml::StoredGgmlWidths::from_config(&value)
            .map_err(|error| gen_core::Error::Unsupported(format!("SD3.5 {error}")))?;
        let Some(packed) = candle_gen::quant::PackedConfig::from_config(&value) else {
            return Ok((None, widths));
        };
        let bits = u8::try_from(packed.bits)
            .map_err(|_| gen_core::Error::Unsupported("SD3.5 quant bits overflow".into()))?;
        let group = usize::try_from(packed.group_size)
            .map_err(|_| gen_core::Error::Unsupported("SD3.5 group size overflow".into()))?;
        Ok((Some((bits, group)), widths))
    })
}

fn inspect_transformer(
    files: &[PathBuf],
    config: &gen_core::PinnedWeightsFile,
) -> gen_core::Result<(Option<Quant>, Option<usize>, u64)> {
    use gen_core::weightsmeta::Dtype;
    let headers = selected_headers(files)?;
    let packed_bases = headers
        .keys()
        .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    let (config_packed, stored_widths) = config_quant(config)?;
    // A Candle-native GGML tier (SW-7285): `{base}.weight` stored as GGML blocks (`U8 [out, in /
    // 32, block_bytes]`, no affine sidecars), resident at its own stored bytes (a declared Q8_0
    // override included) and admitted against the marker's declared widths.
    let stored_bases = headers
        .values()
        .filter(|header| header.is_stored_ggml_block())
        .filter_map(|header| header.name.strip_suffix(".weight").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    if packed_bases.is_empty() && stored_bases.is_empty() {
        if config_packed.is_some() || headers.values().any(|header| header.dtype != Dtype::BF16) {
            return Err(gen_core::Error::Unsupported(
                "SD3.5 dense transformer requires BF16 tensors and no packing config".into(),
            ));
        }
        let bytes = headers.values().try_fold(0_u64, |total, header| {
            checked_add(
                total,
                header.materialized_bytes(2)?,
                "dense transformer bytes",
            )
        })?;
        return Ok((None, None, bytes));
    }
    let Some((bits, group)) = config_packed else {
        return Err(gen_core::Error::Unsupported(
            "SD3.5 packed transformer has no matching quantization config".into(),
        ));
    };
    if !matches!(bits, 4 | 8) || group != candle_gen::quant::MLX_GROUP_SIZE {
        return Err(gen_core::Error::Unsupported(format!(
            "SD3.5 supports only group-64 q4/q8 packed transformers, got q{bits}/group-{group}"
        )));
    }
    let mut bytes = 0_u64;
    if !stored_bases.is_empty() && !packed_bases.is_empty() {
        return Err(gen_core::Error::Unsupported(
            "SD3.5 transformer mixes stored GGML blocks with affine triples".into(),
        ));
    }
    if !stored_bases.is_empty() {
        candle_gen::quant::stored_ggml::StoredGgmlWidths::resolve(
            stored_widths.as_ref(),
            usize::from(bits),
        )
        .and_then(|widths| widths.admit_headers(headers.values()))
        .map_err(|error| gen_core::Error::Unsupported(format!("SD3.5 transformer: {error}")))?;
    }
    for base in &stored_bases {
        let weight = &headers[&format!("{base}.weight")];
        if headers.contains_key(&format!("{base}.biases")) {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 stored GGML {base} carries affine sidecars"
            )));
        }
        bytes = checked_add(bytes, weight.data_bytes, "stored transformer bytes")?;
    }
    for base in &packed_bases {
        let weight = headers.get(&format!("{base}.weight")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("SD3.5 packed {base} lacks weight"))
        })?;
        let scales = headers
            .get(&format!("{base}.scales"))
            .expect("base came from scales");
        let biases = headers.get(&format!("{base}.biases")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!("SD3.5 packed {base} lacks biases"))
        })?;
        if weight.dtype != Dtype::U32 || scales.dtype != Dtype::BF16 || biases.dtype != Dtype::BF16
        {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 packed {base} must use U32/BF16/BF16"
            )));
        }
        let [rows, packed_columns] = weight.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 packed {base}.weight must be rank 2"
            )));
        };
        let [scale_rows, scale_columns] = scales.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 packed {base}.scales must be rank 2"
            )));
        };
        let input = scale_columns.checked_mul(group).ok_or_else(|| {
            gen_core::Error::Unsupported("SD3.5 packed input width overflow".into())
        })?;
        let encoded = packed_columns
            .checked_mul(32)
            .ok_or_else(|| gen_core::Error::Unsupported("SD3.5 packed width overflow".into()))?;
        if rows != scale_rows
            || scales.shape != biases.shape
            || input == 0
            || encoded.checked_div(input) != Some(usize::from(bits))
            || !encoded.is_multiple_of(input)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 packed {base} crosses config width or affine sidecar geometry"
            )));
        }
        bytes = checked_add(
            bytes,
            candle_gen::quant::mlx_packed_qtensor_resident_bytes(weight, scales, biases, group)?,
            "packed transformer bytes",
        )?;
    }
    for (name, header) in &headers {
        let base = name
            .strip_suffix(".weight")
            .or_else(|| name.strip_suffix(".scales"))
            .or_else(|| name.strip_suffix(".biases"));
        if base.is_some_and(|base| packed_bases.contains(base)) {
            continue;
        }
        if name
            .strip_suffix(".weight")
            .is_some_and(|base| stored_bases.contains(base))
        {
            continue;
        }
        if header.dtype != Dtype::BF16 {
            return Err(gen_core::Error::Unsupported(format!(
                "SD3.5 non-packed transformer tensor {name} must be BF16"
            )));
        }
        bytes = checked_add(
            bytes,
            header.materialized_bytes(2)?,
            "transformer leaf bytes",
        )?;
    }
    Ok((
        Some(if bits == 4 { Quant::Q4 } else { Quant::Q8 }),
        Some(group),
        bytes,
    ))
}

fn tier_from_root(root: &Path) -> gen_core::Result<Option<Quant>> {
    match root.file_name().and_then(|name| name.to_str()) {
        Some("q4") => Ok(Some(Quant::Q4)),
        Some("q8") => Ok(Some(Quant::Q8)),
        Some("bf16") => Ok(None),
        _ => Err(gen_core::Error::Unsupported(
            "SD3.5 physical tier must be q4, q8, or bf16".into(),
        )),
    }
}

fn capture_adapters(spec: &LoadSpec) -> gen_core::Result<Vec<AdapterReceipt>> {
    let mut lexical = BTreeSet::new();
    let mut canonical = BTreeSet::new();
    spec.adapters
        .iter()
        .enumerate()
        .map(|(order, adapter)| {
            if !adapter.scale.is_finite() || adapter.pass_scales.is_some() || adapter.moe_expert.is_some() {
                return Err(gen_core::Error::Unsupported(format!(
                    "SD3.5 adapter {order} requires a finite uniform scale and no pass/MoE target"
                )));
            }
            let meta = gen_core::weightsmeta::CheckpointMeta::from_file(&adapter.path)?;
            let keys = meta.keys().collect::<Vec<_>>();
            let metadata_lokr = gen_core::weightsmeta::is_lokr_network_type(meta.metadata("networkType"));
            let keys_lokr = gen_core::weightsmeta::keys_contain_lokr(keys.iter().copied());
            let has_lora_down = keys.iter().any(|key| {
                key.ends_with(".lora_A.weight") || key.ends_with(".lora_down.weight")
            });
            let has_lora_up = keys.iter().any(|key| {
                key.ends_with(".lora_B.weight") || key.ends_with(".lora_up.weight")
            });
            match adapter.kind {
                AdapterKind::Lora if metadata_lokr || keys_lokr || !has_lora_down || !has_lora_up => {
                    return Err(gen_core::Error::Unsupported(format!(
                        "SD3.5 adapter {order} declared LoRA but its tensor layout is not an exact LoRA pair"
                    )))
                }
                AdapterKind::Lokr if !metadata_lokr || !keys_lokr => {
                    return Err(gen_core::Error::Unsupported(format!(
                        "SD3.5 adapter {order} declared LoKr without stamped LoKr factors"
                    )))
                }
                _ => {}
            }
            let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(&adapter.path)?;
            let realized_bytes = headers.iter().try_fold(0_u64, |total, header| {
                use gen_core::weightsmeta::Dtype;
                if !matches!(header.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
                    return Err(gen_core::Error::Unsupported(format!(
                        "SD3.5 adapter tensor {} has unsupported additive dtype {:?}",
                        header.name, header.dtype
                    )));
                }
                checked_add(total, header.materialized_bytes(4)?, "adapter realized bytes")
            })?;
            let file = FileReceipt::capture(spec, &adapter.path, realized_bytes)?;
            if !lexical.insert(file.lexical_path.clone()) || !canonical.insert(file.canonical_path.clone()) {
                return Err(gen_core::Error::Unsupported(
                    "SD3.5 duplicate lexical or canonical adapter source".into(),
                ));
            }
            Ok(AdapterReceipt {
                order,
                kind: adapter.kind,
                scale_bits: adapter.scale.to_bits(),
                realized_bytes,
                file,
            })
        })
        .collect()
}

fn physical_identity(
    route: Sd35Route,
    source: SceneWorksSnapshot,
    tier: Option<Quant>,
    inventory: &[(PathBuf, gen_core::PinnedWeightsFile)],
    adapters: &[AdapterReceipt],
) -> String {
    let mut digest = Sha256::new();
    update_framed(&mut digest, route.provider_id().as_bytes());
    update_framed(&mut digest, source.repository.as_bytes());
    update_framed(&mut digest, source.revision.as_bytes());
    update_framed(&mut digest, format!("{tier:?}").as_bytes());
    for (path, pin) in inventory {
        update_framed(&mut digest, path.as_os_str().as_encoded_bytes());
        update_framed(
            &mut digest,
            pin.canonical_target_path().as_os_str().as_encoded_bytes(),
        );
        update_framed(&mut digest, &pin.content_or_identity_digest());
    }
    for adapter in adapters {
        update_framed(&mut digest, &(adapter.order as u64).to_le_bytes());
        update_framed(&mut digest, &adapter.scale_bits.to_le_bytes());
        update_framed(&mut digest, &adapter.realized_bytes.to_le_bytes());
    }
    format!("{PHYSICAL_RECEIPT_PREFIX}{}", hex_lower(&digest.finalize()))
}

pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    const FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
        MemoryFormulaVariable::AssetBytes,
        MemoryFormulaVariable::PixelCount,
        MemoryFormulaVariable::BatchCount,
        MemoryFormulaVariable::ConditioningTokenCount,
        MemoryFormulaVariable::OverlayBytes,
    ];
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: SD3_ADDITIONAL_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec::default(),
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn validate_load(provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    let route = Sd35Route::from_provider(provider_id)?;
    validate_load_shape(route, spec)
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

fn runtime_facts_from_receipt(
    spec: &LoadSpec,
    receipt: &Sd35LoadReceipt,
) -> RouteMemoryRuntimeFacts {
    let mut components = vec![MemoryResidentComponent {
        id: receipt.physical_identity().to_owned(),
        kind: MemoryComponentKind::TransformerSubStack(gen_core::TransformerComponent::Dit),
        resident_bytes: receipt.components.dit,
        bounded_by: Some(MemoryStrategy::StagedResidency),
        residency: MemoryComponentResidency::WholeRender,
    }];
    let adapter_bytes = receipt.adapters.iter().fold(0_u64, |total, adapter| {
        total.saturating_add(adapter.realized_bytes)
    });
    if adapter_bytes > 0 {
        components.push(MemoryResidentComponent {
            id: receipt
                .adapter_identity()
                .expect("nonempty adapter stack has identity"),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: adapter_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: receipt
                .components
                .text_encoder
                .saturating_add(receipt.components.dit)
                .saturating_add(receipt.components.vae),
            conditioning_bytes: receipt.components.text_encoder,
            transformer_bytes: receipt.components.dit,
            decoder_bytes: receipt.components.vae,
            overlay_bytes: adapter_bytes,
        },
        resident_components: components,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: Some(production_calibration_identity(spec, receipt)),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: Some(architecture_facts_from_snapshot(
            receipt.route.provider_id(),
            &receipt.root,
            spec,
        )),
        resolved_quant_override: None,
    }
}

fn architecture_facts_from_snapshot(
    provider_id: &str,
    _root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    // `provider_id` is the route's own id (`architecture_facts`), so it always resolves.
    let Ok(route) = Sd35Route::from_provider(provider_id) else {
        return gen_core::MemoryArchitectureFacts::default();
    };
    // The same variant -> preset selection `pipeline::Variant::config` performs at load.
    let config = match route {
        Sd35Route::Large | Sd35Route::LargeTurbo => crate::config::Sd3Config::large(),
        Sd35Route::Medium => crate::config::Sd3Config::medium(),
    };
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(config.num_heads),
        head_dim: af::declared(config.head_dim),
        transformer_blocks: af::declared(config.num_layers),
        patch_size: af::declared(config.patch_size),
        // `vae::LATENT_CHANNELS` is the encoder's own declaration of what it produces; the DiT's
        // `in_channels` is the consumer's view of the same 16 channels.
        latent_channels: af::declared(crate::vae::LATENT_CHANNELS),
        vae_spatial_scale: af::declared(crate::vae::SPATIAL_SCALE as usize),
        // SD3.5 ships the image `AutoencoderKL`: there is no temporal axis to declare at all.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
        attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
    }
}

pub(crate) fn runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let route = Sd35Route::from_provider(provider_id)?;
    let receipt = Sd35LoadReceipt::capture(route, spec)?;
    Ok(runtime_facts_from_receipt(spec, &receipt))
}

pub fn provider_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    crate::route_for_id(provider_id)?.memory_contract_for_route(spec)
}

/// The production calibration identity a loaded SD3.5 route publishes, bound to the artifact the
/// receipt admitted (sc-22730).
///
/// This is the BINDING; [`Sd35Route::production_calibration_fingerprint`] is the table. A
/// `Sd35LoadReceipt` only exists for a snapshot that passed [`validate_snapshot_binding`] (the exact
/// `SceneWorks/<repository>@<revision>/<tier>` path for THIS route) and whose transformer packing
/// was read off the safetensors headers and cross-checked against the path tier
/// (`Sd35LoadReceipt::capture`), so the tier in the identity is the tier on disk and never a request
/// knob — `validate_load_shape` refuses `LoadSpec::quantize` outright on these turnkeys.
///
/// A LOADED ADAPTER STACK publishes no identity: it adds resident bytes no anchor measured, and the
/// clean base cell is the one the memory anchor prices. The weights-free contract paths publish
/// none either, so a registry-conformance surface can never be mistaken for a measured route.
fn production_calibration_identity(
    spec: &LoadSpec,
    receipt: &Sd35LoadReceipt,
) -> Option<MemoryCalibrationIdentity> {
    if !receipt.adapters.is_empty() {
        return None;
    }
    Some(MemoryCalibrationIdentity::new(
        receipt.route.production_calibration_fingerprint(),
        spec.load_shape,
    ))
}

pub fn contract_from_receipt(spec: &LoadSpec, receipt: &Sd35LoadReceipt) -> MemoryProviderContract {
    crate::route_for_id(receipt.route.provider_id())
        .expect("verified SD3.5 route id")
        .derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            runtime_facts_from_receipt(spec, receipt),
        )
        .expect("sealed SD3.5 receipt matches route load rules")
}

/// Activation dtype the loaded SD3.5 pipeline computes in. `lib.rs` pins `DType::BF16`
/// unconditionally on every route, so this is the provider's real activation width rather than a
/// memory-model literal.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::BF16;

/// Snapshot-scoped architecture axes for an SD3.5 route (epic SC-22657, E2).
///
/// SD3.5's geometry is deliberately *not* read from `transformer/config.json`: the loader builds
/// the MMDiT from the crate's own [`crate::config::Sd3Config`] preset, selected from the variant
/// exactly as `pipeline::Variant::config` does (Large/Turbo share the Large preset; Medium is the
/// MMDiT-X preset). Reading a config the loader ignores would describe a model this provider never
/// constructs, so the axes come off the same struct the loader hands to the transformer builder.
///
/// A weights-free contract — the registry's sentinel surface path, or a single-file import —
/// publishes `MemoryArchitectureFacts::default()`: nothing that *would* be loaded is resolved
/// there, so no axis is knowable.
fn contract_adapter_identity(contract: &MemoryProviderContract) -> gen_core::Result<Option<&str>> {
    let mut found = contract
        .resident_components()
        .iter()
        .filter_map(|component| {
            component
                .id
                .starts_with(ADAPTER_RECEIPT_PREFIX)
                .then_some(component.id.as_str())
        });
    let first = found.next();
    if found.next().is_some() {
        return Err(gen_core::Error::Unsupported(
            "SD3.5 contract contains multiple adapter identities".into(),
        ));
    }
    Ok(first)
}

pub fn validate_context(
    route: Sd35Route,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    tier: Option<Quant>,
) -> gen_core::Result<()> {
    if contract.calibration.is_none()
        && (context.calibration_abi != 0
            || !context.calibration_fingerprint.is_empty()
            || context.load_shape != contract.load_shape)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: structural-estimate handshake crossed ABI, fingerprint, or load shape",
            route.provider_id()
        )));
    }
    if let MemorySafetyDecision::Reject { reason } = gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(MemoryNumericTier {
            precision: Precision::Bf16,
            quant: tier,
            component_precision_floors: &[],
        }),
        None,
    ) {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let exact_mode = matches!(
        (
            &context.mode,
            context.geometry.reference_count,
            context.has_reference
        ),
        (MemoryMode::TextToImage, 0, false) | (MemoryMode::ImageToImage, 1, true)
    );
    if contract.provider_id != route.provider_id()
        || !exact_mode
        || context.use_pid
        || context.has_phases
        || context.geometry.frames != 1
        || !matches!(context.geometry.batch, 1 | 2 | 4)
        || !route
            .public_geometries()
            .contains(&(context.geometry.width, context.geometry.height))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: exact T2I/ref0 or I2I/ref1 public geometry is required",
            route.provider_id()
        )));
    }
    if context.overlay.as_deref() != contract_adapter_identity(contract)? {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: public adapter identity crossed the sealed ordered LoRA/LoKr receipt",
            route.provider_id()
        )));
    }
    if context.evidence_revision != REQUEST_EVIDENCE_REVISION {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: request evidence revision is not exact",
            route.provider_id()
        )));
    }
    Ok(())
}

fn registered_tier_and_contract(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<(Sd35Route, Option<Quant>)> {
    let route = Sd35Route::from_provider(&contract.provider_id)?;
    validate_load_shape(route, spec)?;
    if contract.asset_facts == MemoryAssetFacts::default() {
        let expected =
            crate::route_for_id(route.provider_id())?.weights_free_memory_contract(spec)?;
        if expected != *contract {
            return Err(gen_core::Error::Unsupported(
                "SD3.5 caller contract crossed the registry witness".into(),
            ));
        }
        Ok((route, physical_tier_hint(spec)))
    } else {
        let receipt = Sd35LoadReceipt::capture(route, spec)?;
        let expected = contract_from_receipt(spec, &receipt);
        if expected != *contract {
            return Err(gen_core::Error::Unsupported(
                "SD3.5 caller contract crossed the sealed artifact receipt".into(),
            ));
        }
        receipt.ensure_unchanged()?;
        Ok((route, receipt.tier))
    }
}

fn physical_tier_hint(spec: &LoadSpec) -> Option<Quant> {
    spec.quantize.or_else(|| match &spec.weights {
        WeightsSource::Dir(root)
            if root.file_name().and_then(|name| name.to_str()) == Some("q4") =>
        {
            Some(Quant::Q4)
        }
        WeightsSource::Dir(root)
            if root.file_name().and_then(|name| name.to_str()) == Some("q8") =>
        {
            Some(Quant::Q8)
        }
        _ => None,
    })
}

pub fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    MemorySafetyDecision::from_validation(
        registered_tier_and_contract(spec, contract)
            .and_then(|(route, tier)| validate_context(route, contract, context, tier)),
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestBinding {
    address: usize,
    geometry: MemoryGeometry,
    memory: Option<GenerationMemory>,
    prompt: String,
    negative_prompt: Option<String>,
    conditioning_identity: [u8; 32],
    seed: Option<u64>,
    steps: Option<u32>,
    guidance_bits: Option<u32>,
    sampler: Option<String>,
    scheduler: Option<String>,
    shift_bits: Option<u32>,
    strength_bits: Option<u32>,
}

fn request_reference_count(request: &GenerationRequest) -> u32 {
    request
        .memory_reference_count()
        .saturating_add(u32::from(request.source_image.is_some()))
}

impl RequestBinding {
    fn from_request(request: &GenerationRequest) -> Self {
        let mut conditioning = Sha256::new();
        if let Some(image) = &request.source_image {
            update_framed(&mut conditioning, b"source_image");
            update_framed(&mut conditioning, &image.width.to_le_bytes());
            update_framed(&mut conditioning, &image.height.to_le_bytes());
            update_framed(&mut conditioning, &image.pixels);
        }
        for item in &request.conditioning {
            match item {
                gen_core::Conditioning::Reference { image, strength } => {
                    update_framed(&mut conditioning, b"reference");
                    update_framed(&mut conditioning, &image.width.to_le_bytes());
                    update_framed(&mut conditioning, &image.height.to_le_bytes());
                    update_framed(&mut conditioning, &image.pixels);
                    update_framed(
                        &mut conditioning,
                        &strength.map(f32::to_bits).unwrap_or_default().to_le_bytes(),
                    );
                }
                other => update_framed(&mut conditioning, format!("{other:?}").as_bytes()),
            }
        }
        Self {
            address: std::ptr::from_ref(request).addr(),
            geometry: MemoryGeometry {
                width: request.width,
                height: request.height,
                batch: request.count,
                frames: request.frames.unwrap_or(1),
                reference_count: request_reference_count(request),
            },
            memory: request.memory,
            prompt: request.prompt.clone(),
            negative_prompt: request.negative_prompt.clone(),
            conditioning_identity: conditioning.finalize().into(),
            seed: request.seed,
            steps: request.steps,
            guidance_bits: request.guidance.map(f32::to_bits),
            sampler: request.sampler.as_deref().map(str::to_owned),
            scheduler: request.scheduler.as_deref().map(str::to_owned),
            shift_bits: request.scheduler_shift.map(f32::to_bits),
            strength_bits: request.strength.map(f32::to_bits),
        }
    }
}

struct ActiveAdmission {
    token: u64,
    context: MemoryRunContext,
    expected_memory: Option<GenerationMemory>,
    binding: Option<RequestBinding>,
    consumed: bool,
}

#[derive(Default)]
struct AdmissionState {
    next: u64,
    approved: Option<MemoryRunContext>,
    active: Option<ActiveAdmission>,
}

#[derive(Clone)]
pub struct AdmissionRegistry {
    provider_id: &'static str,
    state: Arc<Mutex<AdmissionState>>,
}

fn is_source_image_only_img2img(context: &MemoryRunContext, request: &GenerationRequest) -> bool {
    context.mode == MemoryMode::ImageToImage
        && context.geometry.reference_count == 1
        && request.source_image.is_some()
        && request.conditioning.is_empty()
}

impl AdmissionRegistry {
    pub fn new(provider_id: &'static str) -> Self {
        Self {
            provider_id,
            state: Arc::new(Mutex::new(AdmissionState::default())),
        }
    }

    pub fn approve(&self, context: &MemoryRunContext) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: another request is active",
                self.provider_id
            )));
        }
        state.approved = Some(context.clone());
        Ok(())
    }

    pub fn clear(&self) {
        candle_gen::lock_recover(&self.state).approved = None;
    }

    fn begin_execution(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> gen_core::Result<u64> {
        let mut state = candle_gen::lock_recover(&self.state);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: another request is active",
                self.provider_id
            )));
        }
        if contract.provider_id != self.provider_id {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: crossed or changed safety context",
                self.provider_id
            )));
        }
        if let Some(approved) = state.approved.take() {
            if approved != *context {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: crossed or changed safety context",
                    self.provider_id
                )));
            }
        }
        state.next = state.next.wrapping_add(1).max(1);
        let token = state.next;
        state.active = Some(ActiveAdmission {
            token,
            context: context.clone(),
            expected_memory: contract.generation_memory(&context.selection),
            binding: None,
            consumed: false,
        });
        Ok(token)
    }

    fn configure_execution(
        &self,
        token: u64,
        execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        let active = state.active.as_mut().ok_or_else(|| {
            gen_core::Error::Unsupported(format!("{}: inactive execution guard", self.provider_id))
        })?;
        let effective_memory = execution.effective_memory_for(request);
        let mut binding = RequestBinding::from_request(request);
        binding.memory = effective_memory;
        let expected_execution_geometry = if is_source_image_only_img2img(&active.context, request)
            && execution.geometry.reference_count == 0
        {
            MemoryGeometry {
                reference_count: 0,
                ..active.context.geometry
            }
        } else {
            active.context.geometry
        };
        if active.token != token
            || active.consumed
            || binding.geometry != active.context.geometry
            || execution.geometry != expected_execution_geometry
            || !GenerationMemory::ladder_eq(
                effective_memory.as_ref(),
                active.expected_memory.as_ref(),
            )
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: stale or changed request",
                self.provider_id
            )));
        }
        active.binding = Some(binding);
        Ok(())
    }

    pub fn consume(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.state);
        let constrained = !GenerationMemory::ladder_eq(request.memory.as_ref(), None);
        let Some(active) = state.active.as_mut() else {
            return if constrained {
                Err(gen_core::Error::Unsupported(format!(
                    "{}: constrained request lacks admission",
                    self.provider_id
                )))
            } else {
                Ok(())
            };
        };
        if active.binding.as_ref() != Some(&RequestBinding::from_request(request))
            || active.consumed
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request changed or was already consumed",
                self.provider_id
            )));
        }
        active.consumed = true;
        Ok(())
    }

    pub fn consume_for_generate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        self.consume(request)
    }

    fn abandon(&self, token: u64) {
        let mut state = candle_gen::lock_recover(&self.state);
        if state
            .active
            .as_ref()
            .is_some_and(|active| active.token == token)
        {
            state.active = None;
        }
    }
}

pub(crate) fn decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |use_pid, tile_edge, tile_overlap| {
        if use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: PiD decode is unsupported"
            )));
        }
        if !DECODE_TILE_EDGES.contains(&tile_edge) || tile_overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: unsupported decode tile geometry ({tile_edge}, {tile_overlap})"
            )));
        }
        Ok(())
    }
}

pub(crate) struct ResolvedMemoryOptions {
    pub decode_tiling: Option<candle_gen::gen_core::tiling::TilingConfig>,
    pub attn_scores_budget: Option<usize>,
    pub stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    provider_id: &'static str,
    memory: &GenerationMemory,
    has_adapters: bool,
) -> gen_core::Result<ResolvedMemoryOptions> {
    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(candle_gen::gen_core::tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: decode tile parameters require tile_vae_decode=true"
            )));
        }
        None
    };

    let attn_scores_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if !ATTENTION_CHUNK_SIZES.contains(&chunk) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size={chunk} is outside published domain"
            )));
        }
        Some(chunk as usize)
    } else {
        if memory.attention_chunk_size.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention_chunk_size requires chunk_attention=true"
            )));
        }
        None
    };

    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: stream_transformer_blocks requires stage_residency=true"
            )));
        }
        if has_adapters {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: stream_transformer_blocks is unsupported with runtime adapters"
            )));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != gen_core::TransformerComponent::Dit {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: transformer_window_component={component:?} is unsupported (expected Dit)"
                )));
            }
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if !TRANSFORMER_WINDOW_SIZES.contains(&window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer_window_size={window} is outside published domain"
            )));
        }
        Some(window as usize)
    } else {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer window parameters require stream_transformer_blocks=true"
            )));
        }
        None
    };

    Ok(ResolvedMemoryOptions {
        decode_tiling,
        attn_scores_budget,
        stream_window_size,
    })
}

fn route_variant(route: Sd35Route) -> crate::Variant {
    match route {
        Sd35Route::Large => crate::Variant::Large,
        Sd35Route::LargeTurbo => crate::Variant::LargeTurbo,
        Sd35Route::Medium => crate::Variant::Medium,
    }
}

fn route_transformer_blocks(route: Sd35Route) -> usize {
    match route {
        Sd35Route::Large | Sd35Route::LargeTurbo => 38,
        Sd35Route::Medium => 24,
    }
}

fn prepare_bound_execution(
    route: Sd35Route,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    request: Option<&GenerationRequest>,
    admission: AdmissionRegistry,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let source_img2img = request.is_some_and(|req| is_source_image_only_img2img(context, req));
    let lifetimes = gen_core::ComponentLifetimes::from_residency_surface(
        &crate::route_for(route_variant(route)).structure.residency,
    );
    let blocks = route_transformer_blocks(route);
    let mut plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        route.provider_id(),
        device.clone(),
        contract,
        context,
    )?;
    if source_img2img {
        plan.execution.geometry.reference_count = 0;
        plan = plan.with_request_validator(|req| {
            if req.source_image.is_some() && req.conditioning.is_empty() {
                Ok(())
            } else {
                Err(gen_core::Error::Unsupported(
                    "sd3.5: source_image img2img admission cannot be reused for a non-source_image request".into(),
                ))
            }
        });
    }
    let plan = plan
        .with_component_lifetimes(Some(lifetimes))
        .with_transformer_blocks(blocks)?;
    let token = admission.begin_execution(contract, context)?;
    let admission_for_apply = admission.clone();
    let admission_for_cleanup = admission;
    let sync_device = device;
    Ok(Some(
        plan.with_on_apply(move |execution, request| {
            admission_for_apply.configure_execution(token, execution, request)
        })
        .into_handle_with_action(move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
            )
            .map_err(gen_core::Error::from);
            admission_for_cleanup.abandon(token);
            sync
        }),
    ))
}

pub fn prepare_execution<'a>(
    receipt: &Sd35LoadReceipt,
    contract: &MemoryProviderContract,
    admission: AdmissionRegistry,
    device: Device,
    context: &MemoryRunContext,
    request: &GenerationRequest,
) -> gen_core::Result<Option<MemoryRunHandle<'a>>> {
    receipt.ensure_unchanged()?;
    validate_context(receipt.route, contract, context, receipt.tier)?;
    Ok(prepare_bound_execution(
        receipt.route,
        device,
        contract,
        context,
        Some(request),
        admission,
    )?
    .map(|handle| {
        let (execution, guard) = handle.into_parts();
        MemoryRunHandle::from_boxed(execution, guard)
    }))
}

pub fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let (route, tier) = registered_tier_and_contract(spec, contract)?;
    if route.provider_id() != provider_id {
        return Err(gen_core::Error::Unsupported(
            "SD3.5 registered route crossed".into(),
        ));
    }
    validate_context(route, contract, context, tier)?;
    let admission = AdmissionRegistry::new(provider_id);
    admission.approve(context)?;
    prepare_bound_execution(route, Device::Cpu, contract, context, None, admission)
}

/// The calibration ABI a context must claim to satisfy `contract` — `0` when the contract publishes
/// no identity, which is the structural-estimate handshake `validate_context` requires.
fn calibration_abi(contract: &MemoryProviderContract) -> u32 {
    contract
        .calibration
        .as_ref()
        .map_or(0, |identity| identity.abi)
}

/// The calibration fingerprint a context must claim to satisfy `contract` — empty when it publishes
/// no identity.
fn calibration_fingerprint(contract: &MemoryProviderContract) -> String {
    contract
        .calibration
        .as_ref()
        .map_or_else(String::new, |identity| identity.fingerprint.clone())
}

/// The load shape a context must claim. A published identity carries its own materialization axis,
/// and `standard_memory_strategy_safety_check` compares the context against THAT, not against
/// `contract.load_shape`; the two agree on every route this crate builds, and reading the identity
/// keeps them from silently diverging if one ever moves.
fn declared_load_shape(contract: &MemoryProviderContract) -> gen_core::LoadShape {
    contract
        .calibration
        .as_ref()
        .map_or(contract.load_shape, |identity| identity.load_shape)
}

pub fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if strategy == MemoryStrategy::Resident
        || !matches!(
            contract.capability(strategy).map(|c| &c.support),
            Some(gen_core::MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let route = Sd35Route::from_provider(&contract.provider_id)?;
    let exact_spec = weights_free_behavior_spec(route, spec)?;
    let tier = physical_tier_hint(&exact_spec);
    [
        MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::ImageToImage,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    ]
    .into_iter()
    .map(|request_route| {
        let context = MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            selection: contract.representative_selection(
                strategy,
                MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: tier,
                    component_precision_floors: &[],
                },
                false,
            )?,
            optimization_authority: MemoryOptimizationAuthority::Estimated,
            // The handshake is READ OFF the contract rather than stamped empty (sc-22730). A
            // receipt-backed contract now publishes a production calibration identity, and
            // `validate_context` holds a context to whichever handshake its contract declares:
            // empty for the weights-free surface, the published identity for a loaded route.
            calibration_abi: calibration_abi(contract),
            calibration_fingerprint: calibration_fingerprint(contract),
            load_shape: declared_load_shape(contract),
            mode: request_route.mode,
            has_reference: request_route.reference_count == 1,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: request_route.reference_count,
            },
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 64 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 32 * 1024 * 1024 * 1024,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: REQUEST_EVIDENCE_REVISION.into(),
        };
        validate_context(route, contract, &context, tier)?;
        Ok(MemoryBehaviorFixture::new(context).with_load_spec(exact_spec.clone()))
    })
    .collect()
}

fn weights_free_behavior_spec(route: Sd35Route, spec: &LoadSpec) -> gen_core::Result<LoadSpec> {
    let tier = match physical_tier_hint(spec) {
        Some(Quant::Q4) => "q4",
        Some(Quant::Q8) => "q8",
        None => "bf16",
        Some(Quant::Nvfp4) => {
            return Err(gen_core::Error::Unsupported(
                "SD3.5 has no NVFP4 tier".into(),
            ))
        }
        Some(Quant::Fp8Rowwise) => {
            return Err(gen_core::Error::Unsupported(
                "SD3.5 has no FP8 rowwise tier".into(),
            ))
        }
    };
    let mut exact = spec.clone();
    exact.weights = WeightsSource::Dir(
        PathBuf::from(format!("models--SceneWorks--{}", route.repository()))
            .join("snapshots")
            .join(route.revision())
            .join(tier),
    );
    exact.resolved_route = Some(route.provider_id().to_owned());
    exact.precision = Precision::Bf16;
    exact.quantize = None;
    Ok(exact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        AdapterSpec, LoadShape, MemoryBudget, MemoryCacheState, MemorySelection,
        MemoryStrategyParameters, OffloadPolicy,
    };

    /// SW-7285: a Candle-native GGML SD3.5 transformer (stored `U8 [out, in / 32, block_bytes]`
    /// blocks under a `{bits, storage: "ggml"}` config) resolves to its block tier, prices the
    /// blocks at their stored bytes plus the bf16 residual, and refuses the other width, a missing
    /// config and a both-forms projection. Header-only.
    #[test]
    fn stored_ggml_transformer_resolves_and_prices_its_blocks() {
        let tmp = tempfile::tempdir().unwrap();
        for (bits, block, other) in [(4u8, 20usize, 34usize), (8, 34, 20)] {
            let dir = tmp.path().join(format!("q{bits}"));
            std::fs::create_dir_all(&dir).unwrap();
            let model = dir.join("model.safetensors");
            let config = dir.join("config.json");
            let pin = |marker: bool| {
                let body = if marker {
                    format!(r#"{{"quantization":{{"bits":{bits},"storage":"ggml"}}}}"#)
                } else {
                    "{}".to_owned()
                };
                std::fs::write(&config, body).unwrap();
                gen_core::PinnedWeightsFile::pin(&config).unwrap()
            };
            let files = vec![model.clone()];
            write_safetensors(
                &model,
                None,
                &[
                    ("a.weight", "U8", &[4, 2, block], 4 * 2 * block),
                    ("n.weight", "BF16", &[4], 8),
                ],
            );
            let (tier, _, bytes) = inspect_transformer(&files, &pin(true)).unwrap();
            assert_eq!(tier.map(|q| q.bits()), Some(i32::from(bits)));
            assert_eq!(bytes, (4 * 2 * block + 4 * 2) as u64);
            assert!(inspect_transformer(&files, &pin(false)).is_err());
            write_safetensors(
                &model,
                None,
                &[("a.weight", "U8", &[4, 2, other], 4 * 2 * other)],
            );
            assert!(inspect_transformer(&files, &pin(true)).is_err());
            write_safetensors(
                &model,
                None,
                &[
                    ("a.weight", "U8", &[4, 2, block], 4 * 2 * block),
                    ("a.scales", "BF16", &[4, 1], 8),
                    ("a.biases", "BF16", &[4, 1], 8),
                ],
            );
            assert!(inspect_transformer(&files, &pin(true)).is_err());
        }
    }

    fn write_safetensors(
        path: &Path,
        metadata: Option<serde_json::Value>,
        tensors: &[(&str, &str, &[usize], usize)],
    ) {
        let mut offset = 0_usize;
        let mut header = serde_json::Map::new();
        if let Some(metadata) = metadata {
            header.insert("__metadata__".into(), metadata);
        }
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let mut encoded = serde_json::to_vec(&header).unwrap();
        while !encoded.len().is_multiple_of(8) {
            encoded.push(b' ');
        }
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.resize(bytes.len() + offset, 0);
        std::fs::write(path, bytes).unwrap();
    }

    fn fixture(route: Sd35Route, tier: &str) -> (tempfile::TempDir, PathBuf) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join(format!("SceneWorks__{}", route.repository()))
            .join(route.revision())
            .join(tier);
        for relative in expected_inventory(route, tier) {
            let path = root.join(&relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            if relative.ends_with(".safetensors") {
                let name = relative.replace(['/', '.', '-'], "_");
                write_safetensors(&path, None, &[(&name, "BF16", &[1], 2)]);
            } else if relative.ends_with(".json") {
                std::fs::write(&path, b"{}").unwrap();
            } else {
                std::fs::write(&path, b"fixture").unwrap();
            }
        }
        let transformer = direct_safetensors(&root.join("transformer")).unwrap()[0].clone();
        match tier {
            "q4" | "q8" => {
                let bits = if tier == "q4" { 4 } else { 8 };
                let packed_columns = if bits == 4 { 8 } else { 16 };
                write_safetensors(
                    &transformer,
                    None,
                    &[
                        (
                            "blocks.0.proj.weight",
                            "U32",
                            &[1, packed_columns],
                            packed_columns * 4,
                        ),
                        ("blocks.0.proj.scales", "BF16", &[1, 1], 2),
                        ("blocks.0.proj.biases", "BF16", &[1, 1], 2),
                        ("norm.weight", "BF16", &[1], 2),
                    ],
                );
                std::fs::write(
                    root.join("transformer/config.json"),
                    format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
                )
                .unwrap();
            }
            "bf16" => {
                for (index, path) in direct_safetensors(&root.join("transformer"))
                    .unwrap()
                    .into_iter()
                    .enumerate()
                {
                    write_safetensors(
                        &path,
                        None,
                        &[(&format!("blocks.{index}.weight"), "BF16", &[2, 2], 8)],
                    );
                }
            }
            _ => unreachable!(),
        }
        (temp, root)
    }

    fn adapter(temp: &Path, kind: AdapterKind, name: &str) -> PathBuf {
        let path = temp.join(name);
        match kind {
            AdapterKind::Lora => write_safetensors(
                &path,
                Some(serde_json::json!({"networkType":"lora"})),
                &[
                    (
                        "transformer.blocks.0.proj.lora_A.weight",
                        "BF16",
                        &[1, 2],
                        4,
                    ),
                    (
                        "transformer.blocks.0.proj.lora_B.weight",
                        "BF16",
                        &[2, 1],
                        4,
                    ),
                ],
            ),
            AdapterKind::Lokr => write_safetensors(
                &path,
                Some(serde_json::json!({"networkType":"lokr"})),
                &[
                    ("blocks.0.proj.lokr_w1", "BF16", &[1, 2], 4),
                    ("blocks.0.proj.lokr_w2", "BF16", &[2, 1], 4),
                ],
            ),
        }
        path
    }

    fn spec(route: Sd35Route, root: &Path, adapters: Vec<AdapterSpec>) -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
            .with_resolved_route(route.provider_id())
            .with_load_shape(LoadShape::DeferredMaterialization)
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_adapters(adapters);
        spec.precision = Precision::Bf16;
        spec
    }

    /// sc-22730 (epic sc-22723, E1 measurable / E4 production loader): every clean SD3.5 base load
    /// publishes its route's production calibration identity, on every shipped tier and under both
    /// worker load shapes, so a memory anchor has something to bind. Before this, `build_contract`
    /// wrote `calibration: None` on every path, and the SceneWorks capture arm — which reads
    /// `contract.calibration` off the LOADED generator — refused all nine candle cells.
    ///
    /// *Mutations this kills:* restoring `calibration: None`; keying the identity on the load shape
    /// or the offload policy (the resident and staged specs would then disagree); replaying one
    /// route's string on another; publishing an identity for an adapter-carrying load, whose
    /// resident set no anchor measured; and letting the weights-free surface hand out a production
    /// string.
    #[test]
    fn component_storage_dtype_does_not_change_realized_memory_or_tier() {
        for route in [Sd35Route::Large, Sd35Route::LargeTurbo, Sd35Route::Medium] {
            for tier in ["bf16", "q4", "q8"] {
                let (_temp, root) = fixture(route, tier);
                let load = spec(route, &root, Vec::new());
                let baseline = Sd35LoadReceipt::capture(route, &load).unwrap();
                let path = direct_safetensors(&root.join("text_encoder")).unwrap()[0].clone();
                for (dtype, width) in [("F16", 2), ("F32", 4), ("BF16", 2)] {
                    write_safetensors(
                        &path,
                        None,
                        &[(
                            "text_model.embeddings.position_embedding.weight",
                            dtype,
                            &[1],
                            width,
                        )],
                    );
                    let receipt = Sd35LoadReceipt::capture(route, &load).unwrap();
                    assert_eq!(receipt.tier, baseline.tier);
                    assert_eq!(
                        contract_from_receipt(&load, &receipt).asset_facts,
                        contract_from_receipt(&load, &baseline).asset_facts
                    );
                }
                write_safetensors(
                    &path,
                    None,
                    &[(
                        "text_model.embeddings.position_embedding.weight",
                        "I32",
                        &[1],
                        4,
                    )],
                );
                assert!(Sd35LoadReceipt::capture(route, &load).is_err());
            }
        }
    }

    #[test]
    fn every_clean_base_load_publishes_its_routes_production_identity() {
        let mut published = BTreeSet::new();
        for route in [Sd35Route::Large, Sd35Route::LargeTurbo, Sd35Route::Medium] {
            let expected = route.production_calibration_fingerprint();
            for tier in ["q4", "q8", "bf16"] {
                let (temp, root) = fixture(route, tier);
                for load_shape in [
                    LoadShape::EagerMaterialization,
                    LoadShape::DeferredMaterialization,
                ] {
                    let load = spec(route, &root, Vec::new()).with_load_shape(load_shape);
                    let receipt = Sd35LoadReceipt::capture(route, &load).unwrap();
                    let contract = contract_from_receipt(&load, &receipt);
                    let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                        panic!("{} {tier} publishes an identity", route.provider_id())
                    });
                    assert_eq!(identity.fingerprint, expected, "{tier} {load_shape:?}");
                    assert_eq!(identity.load_shape, load_shape);
                    assert_eq!(contract.load_shape, load_shape);
                    assert!(contract.conformance_errors().is_empty());
                    // The published contract must admit its own fixture; the empty handshake a
                    // `None` contract requires must now be refused.
                    let mut stale = context(&receipt, MemoryMode::TextToImage);
                    stale.calibration_fingerprint = "stale-sd35-fingerprint".to_owned();
                    assert!(validate_context(route, &contract, &stale, receipt.tier).is_err());
                }

                // A loaded adapter stack is a different resident set and publishes no identity.
                let overlaid = spec(
                    route,
                    &root,
                    vec![AdapterSpec::new(
                        adapter(
                            temp.path(),
                            AdapterKind::Lora,
                            &format!("{tier}-identity.safetensors"),
                        ),
                        0.75,
                        AdapterKind::Lora,
                    )],
                );
                let receipt = Sd35LoadReceipt::capture(route, &overlaid).unwrap();
                assert!(contract_from_receipt(&overlaid, &receipt)
                    .calibration
                    .is_none());

                // The registry-conformance surface never hands out a production string.
                let weights_free = crate::route_for_id(route.provider_id())
                    .unwrap()
                    .weights_free_memory_contract(&spec(route, &root, Vec::new()))
                    .unwrap();
                assert!(
                    weights_free.calibration.is_none(),
                    "{}",
                    route.provider_id()
                );
            }
            published.insert(expected);
        }
        assert_eq!(
            published.len(),
            3,
            "no route replays another route's identity"
        );
    }

    /// AC (epic SC-22657, E1): `decoder_bytes` is what the two VAE loaders materialize — the whole
    /// `AutoEncoderKL` at the pipeline's bf16 plus the img2img route's separate f32 `VaeEncoder`
    /// over the `encoder.` prefix — never a `max()` of two hypothetical widths.
    ///
    /// *Mutation that reds this:* restoring `vae: vae_bf16.max(vae_f32)`, the shape under review,
    /// which always resolves to the f32 total (twice the bf16 decoder a t2i load holds) and is
    /// blind to which half of the component the second materialization actually covers.
    #[test]
    fn the_decoder_field_prices_both_vae_materializations_at_their_own_widths() {
        let route = Sd35Route::Large;
        let (_temp, root) = fixture(route, "bf16");
        // An asymmetric VAE: the encoder half is deliberately NOT half the file, so a `max()` over
        // whole-component widths cannot coincide with the honest sum.
        write_safetensors(
            &root.join("vae/diffusion_pytorch_model.safetensors"),
            None,
            &[
                ("encoder.conv_in.weight", "BF16", &[4, 4], 32),
                ("decoder.conv_out.weight", "BF16", &[16, 4], 128),
            ],
        );
        let load = spec(route, &root, Vec::new());
        let receipt = Sd35LoadReceipt::capture(route, &load).unwrap();

        let whole_component_elements = 4 * 4 + 16 * 4;
        let encoder_elements = 4 * 4;
        assert_eq!(
            receipt.components.vae,
            whole_component_elements * 2 + encoder_elements * 4,
            "bf16 AutoEncoderKL + the f32 encoder-half the img2img route caches"
        );
        assert_ne!(
            receipt.components.vae,
            whole_component_elements * 4,
            "the decoder field must not be the whole component stamped at f32"
        );
        let contract = contract_from_receipt(&load, &receipt);
        assert_eq!(contract.asset_facts.decoder_bytes, receipt.components.vae);
        assert_eq!(
            contract.asset_facts.base_bytes,
            contract.asset_facts.conditioning_bytes
                + contract.asset_facts.transformer_bytes
                + contract.asset_facts.decoder_bytes
        );
    }

    /// AC (epic SC-22657, E2): every SD3.5 route publishes the architecture axes of the
    /// `Sd3Config` preset its loader actually builds, and the weights-free surface publishes none.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        for (route, heads, layers) in [
            (Sd35Route::Large, 38, 38),
            (Sd35Route::LargeTurbo, 38, 38),
            (Sd35Route::Medium, 24, 24),
        ] {
            let (_temp, root) = fixture(route, "bf16");
            // The shared fixture gives the encoders and the DiT the same byte total, which the
            // conformance check reads as one component borrowing another's price. Widen the DiT
            // shards so every component is priced from its own distinct bytes.
            for (index, path) in direct_safetensors(&root.join("transformer"))
                .unwrap()
                .into_iter()
                .enumerate()
            {
                write_safetensors(
                    &path,
                    None,
                    &[(&format!("blocks.{index}.weight"), "BF16", &[8, 8], 128)],
                );
            }
            let load = spec(route, &root, Vec::new());
            let receipt = Sd35LoadReceipt::capture(route, &load).unwrap();
            let contract = contract_from_receipt(&load, &receipt);
            assert_eq!(
                contract.architecture_facts,
                gen_core::MemoryArchitectureFacts {
                    // `Sd3Config::large()` / `::medium()`: `num_heads`, `head_dim`, `num_layers`,
                    // `patch_size` — the exact struct `Variant::config` hands the MMDiT builder.
                    attention_heads: Some(heads),
                    head_dim: Some(64),
                    transformer_blocks: Some(layers),
                    patch_size: Some(2),
                    // `vae::LATENT_CHANNELS` / `vae::SPATIAL_SCALE`.
                    latent_channels: Some(16),
                    vae_spatial_scale: Some(8),
                    // SD3.5 ships the image `AutoencoderKL`: no temporal axis exists to declare.
                    vae_temporal_scale: None,
                    // `lib.rs` pins `DType::BF16` on every route.
                    activation_dtype_width: Some(2),
                    attention_score_budget_elements: Some(candle_gen::ATTN_SCORES_BUDGET as u64),
                },
                "{} architecture facts",
                route.provider_id()
            );
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);

            // The registry's weights-free surface resolves no snapshot, so no axis is knowable.
            let weights_free = crate::route_for_id(route.provider_id())
                .unwrap()
                .weights_free_memory_contract(&LoadSpec::new(WeightsSource::Dir(
                    "/__sceneworks_memory_contract_surface__".into(),
                )))
                .unwrap();
            assert!(weights_free.architecture_facts.is_empty());
        }
    }

    #[test]
    fn registry_behavior_fixtures_bind_each_exact_route_and_estimate_handshake() {
        let generic = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for route in [Sd35Route::Large, Sd35Route::LargeTurbo, Sd35Route::Medium] {
            let contract = crate::route_for_id(route.provider_id())
                .unwrap()
                .weights_free_memory_contract(&generic)
                .unwrap();
            for fixture in
                registered_valid_fixture(&generic, &contract, MemoryStrategy::StagedResidency)
                    .unwrap()
            {
                let exact = fixture
                    .load_spec
                    .as_ref()
                    .expect("provider-owned load spec");
                assert_eq!(exact.resolved_route.as_deref(), Some(route.provider_id()));
                assert!(matches!(
                    registered_safety_check(exact, &contract, &fixture.context),
                    MemorySafetyDecision::Accept
                ));
                let mut crossed = fixture.context.clone();
                crossed.load_shape = LoadShape::DeferredMaterialization;
                assert!(matches!(
                    registered_safety_check(exact, &contract, &crossed),
                    MemorySafetyDecision::Reject { .. }
                ));
            }
        }
    }

    fn context(receipt: &Sd35LoadReceipt, mode: MemoryMode) -> MemoryRunContext {
        let contract =
            contract_from_receipt(&spec(receipt.route, &receipt.root, Vec::new()), receipt);
        let refs = u32::from(mode == MemoryMode::ImageToImage);
        MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            selection: MemorySelection {
                strategy: MemoryStrategy::StagedResidency,
                parameters: MemoryStrategyParameters::default(),
                tier: MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: receipt.tier,
                    component_precision_floors: &[],
                },
            },
            optimization_authority: gen_core::MemoryOptimizationAuthority::Estimated,
            // Echo whatever handshake this receipt's contract publishes: a clean base load now
            // carries the route's production identity, an adapter-carrying load still carries none.
            calibration_abi: calibration_abi(&contract),
            calibration_fingerprint: calibration_fingerprint(&contract),
            load_shape: declared_load_shape(&contract),
            mode,
            has_reference: refs == 1,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: refs,
            },
            overlay: receipt.adapter_identity(),
            budget: MemoryBudget {
                total_bytes: u64::MAX,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: REQUEST_EVIDENCE_REVISION.into(),
        }
    }

    #[test]
    fn complete_route_tier_adapter_and_mode_surface_is_exact() {
        for route in [Sd35Route::Large, Sd35Route::LargeTurbo, Sd35Route::Medium] {
            for tier in ["q4", "q8", "bf16"] {
                let (temp, root) = fixture(route, tier);
                for kind in [None, Some(AdapterKind::Lora), Some(AdapterKind::Lokr)] {
                    let adapters = kind
                        .map(|kind| {
                            vec![AdapterSpec::new(
                                adapter(temp.path(), kind, &format!("{tier}-{kind:?}.safetensors")),
                                0.75,
                                kind,
                            )]
                        })
                        .unwrap_or_default();
                    let load = spec(route, &root, adapters);
                    let receipt = Sd35LoadReceipt::capture(route, &load).unwrap();
                    assert_eq!(receipt.tier, tier_from_root(&root).unwrap());
                    assert!(receipt
                        .physical_identity()
                        .starts_with(PHYSICAL_RECEIPT_PREFIX));
                    if kind.is_some() {
                        assert_eq!(receipt.adapters[0].realized_bytes, 16);
                    }
                    let contract = contract_from_receipt(&load, &receipt);
                    for mode in [MemoryMode::TextToImage, MemoryMode::ImageToImage] {
                        for &(width, height) in route.public_geometries() {
                            for batch in [1, 2, 4] {
                                let mut request = context(&receipt, mode.clone());
                                request.geometry.width = width;
                                request.geometry.height = height;
                                request.geometry.batch = batch;
                                validate_context(route, &contract, &request, receipt.tier).unwrap();
                            }
                        }
                    }
                    for implemented in [
                        MemoryStrategy::BoundedDecode,
                        MemoryStrategy::BoundedAttention,
                    ] {
                        assert_eq!(
                            contract.capability(implemented).unwrap().support,
                            MemoryStrategySupport::Implemented
                        );
                    }
                    assert_eq!(
                        contract
                            .capability(MemoryStrategy::BoundedTransformerResidency)
                            .unwrap()
                            .support,
                        if kind.is_none() {
                            MemoryStrategySupport::Implemented
                        } else {
                            MemoryStrategySupport::Missing
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn crossed_headers_sources_receipts_and_mutations_fail_closed() {
        let (temp, root) = fixture(Sd35Route::Large, "q4");
        let load = spec(Sd35Route::Large, &root, Vec::new());
        let receipt = Sd35LoadReceipt::capture(Sd35Route::Large, &load).unwrap();
        assert!(Sd35LoadReceipt::capture(Sd35Route::Medium, &load).is_err());

        let mut crossed = context(&receipt, MemoryMode::TextToImage);
        crossed.selection.tier.quant = Some(Quant::Q8);
        let contract = contract_from_receipt(&load, &receipt);
        assert!(validate_context(Sd35Route::Large, &contract, &crossed, receipt.tier).is_err());

        std::fs::write(root.join("README.txt"), b"extra").unwrap();
        assert!(receipt.ensure_unchanged().is_err());
        std::fs::remove_file(root.join("README.txt")).unwrap();
        std::fs::write(root.join("LICENSE.md"), b"mutated").unwrap();
        assert!(receipt.ensure_unchanged().is_err());

        let bad_adapter = temp.path().join("bad.safetensors");
        write_safetensors(
            &bad_adapter,
            Some(serde_json::json!({"networkType":"lokr"})),
            &[("x.lokr_w1", "BF16", &[1], 2)],
        );
        let crossed_kind = spec(
            Sd35Route::Large,
            &root,
            vec![AdapterSpec::new(bad_adapter, 1.0, AdapterKind::Lora)],
        );
        assert!(Sd35LoadReceipt::capture(Sd35Route::Large, &crossed_kind).is_err());
    }

    /// SW-7285: the tier root binds to the route's exact MLX tree at any tier, or to its exact
    /// published Candle twin at q4/q8 only. A twin not yet published, a crossed repository/revision
    /// pair, and any other repository or revision stay refused. Path parsing only.
    #[test]
    fn snapshot_binding_admits_the_mlx_tree_and_only_a_published_candle_twin() {
        let hf = |repository: &str, revision: &str, tier: &str| {
            PathBuf::from("hub")
                .join(format!("models--SceneWorks--{repository}"))
                .join("snapshots")
                .join(revision)
                .join(tier)
        };
        let foreign_revision = "0".repeat(40);
        for route in [Sd35Route::Large, Sd35Route::LargeTurbo, Sd35Route::Medium] {
            let mlx = route.sources().primary;
            for tier in ["q4", "q8", "bf16"] {
                assert_eq!(
                    validate_snapshot_binding(&hf(mlx.repository, mlx.revision, tier), route)
                        .unwrap(),
                    mlx
                );
            }
            assert!(
                validate_snapshot_binding(&hf(mlx.repository, &foreign_revision, "q4"), route)
                    .is_err()
            );
            assert!(
                validate_snapshot_binding(&hf("sd3.5-other-mlx", mlx.revision, "q4"), route)
                    .is_err()
            );
            let twin_repository = mlx.repository.replace("-mlx", "-candle");
            match route.candle_twin() {
                Some(twin) => {
                    assert_eq!(twin.repository, twin_repository);
                    for tier in ["q4", "q8"] {
                        assert_eq!(
                            validate_snapshot_binding(
                                &hf(twin.repository, twin.revision, tier),
                                route
                            )
                            .unwrap(),
                            twin
                        );
                    }
                    for crossed in [
                        hf(twin.repository, twin.revision, "bf16"),
                        hf(twin.repository, mlx.revision, "q4"),
                        hf(mlx.repository, twin.revision, "q4"),
                        hf(twin.repository, &foreign_revision, "q4"),
                    ] {
                        assert!(validate_snapshot_binding(&crossed, route).is_err());
                    }
                }
                None => {
                    for revision in [mlx.revision, foreign_revision.as_str()] {
                        assert!(validate_snapshot_binding(
                            &hf(&twin_repository, revision, "q4"),
                            route
                        )
                        .is_err());
                    }
                }
            }
        }
    }

    #[test]
    fn packed_config_and_tensor_headers_must_agree() {
        let (_temp, root) = fixture(Sd35Route::Medium, "q4");
        std::fs::write(
            root.join("transformer/config.json"),
            r#"{"quantization":{"bits":8,"group_size":64}}"#,
        )
        .unwrap();
        let load = spec(Sd35Route::Medium, &root, Vec::new());
        assert!(Sd35LoadReceipt::capture(Sd35Route::Medium, &load).is_err());
    }

    #[test]
    fn every_dense_component_and_adapter_header_is_physically_sized_and_sealed() {
        for component in ["text_encoder", "text_encoder_2", "text_encoder_3", "vae"] {
            let (_temp, root) = fixture(Sd35Route::LargeTurbo, "bf16");
            let path = direct_safetensors(&root.join(component))
                .unwrap()
                .pop()
                .unwrap();
            write_safetensors(&path, None, &[("forged.weight", "I32", &[1], 4)]);
            let load = spec(Sd35Route::LargeTurbo, &root, Vec::new());
            assert!(
                Sd35LoadReceipt::capture(Sd35Route::LargeTurbo, &load).is_err(),
                "{component}"
            );
        }

        let (temp, root) = fixture(Sd35Route::Large, "bf16");
        let unsupported = temp.path().join("f64.safetensors");
        write_safetensors(
            &unsupported,
            Some(serde_json::json!({"networkType":"lora"})),
            &[
                ("x.lora_A.weight", "F64", &[1], 8),
                ("x.lora_B.weight", "F64", &[1], 8),
            ],
        );
        let load = spec(
            Sd35Route::Large,
            &root,
            vec![AdapterSpec::new(unsupported, 1.0, AdapterKind::Lora)],
        );
        assert!(Sd35LoadReceipt::capture(Sd35Route::Large, &load).is_err());
    }

    #[test]
    fn adapter_kind_scale_order_bytes_and_mutation_are_exact() {
        let (temp, root) = fixture(Sd35Route::Medium, "q8");
        let lora = adapter(temp.path(), AdapterKind::Lora, "first.safetensors");
        let lokr = adapter(temp.path(), AdapterKind::Lokr, "second.safetensors");
        let make = |items: Vec<(PathBuf, f32, AdapterKind)>| {
            spec(
                Sd35Route::Medium,
                &root,
                items
                    .into_iter()
                    .map(|(path, scale, kind)| AdapterSpec::new(path, scale, kind))
                    .collect(),
            )
        };
        let first = make(vec![
            (lora.clone(), 0.25, AdapterKind::Lora),
            (lokr.clone(), 0.75, AdapterKind::Lokr),
        ]);
        let receipt = Sd35LoadReceipt::capture(Sd35Route::Medium, &first).unwrap();
        assert_eq!(
            receipt
                .adapters
                .iter()
                .map(|value| value.realized_bytes)
                .collect::<Vec<_>>(),
            [16, 16]
        );
        let identity = receipt.adapter_identity().unwrap();
        for crossed in [
            make(vec![
                (lokr.clone(), 0.75, AdapterKind::Lokr),
                (lora.clone(), 0.25, AdapterKind::Lora),
            ]),
            make(vec![
                (lora.clone(), 0.5, AdapterKind::Lora),
                (lokr.clone(), 0.75, AdapterKind::Lokr),
            ]),
        ] {
            assert_ne!(
                Sd35LoadReceipt::capture(Sd35Route::Medium, &crossed)
                    .unwrap()
                    .adapter_identity()
                    .unwrap(),
                identity
            );
        }
        std::fs::write(&lora, b"mutated").unwrap();
        assert!(receipt.ensure_unchanged().is_err());
    }

    #[test]
    fn admission_is_request_authoritative_and_drop_cleans_up() {
        let (_temp, root) = fixture(Sd35Route::Medium, "bf16");
        let load = spec(Sd35Route::Medium, &root, Vec::new());
        let receipt = Sd35LoadReceipt::capture(Sd35Route::Medium, &load).unwrap();
        let contract = contract_from_receipt(&load, &receipt);
        let context = context(&receipt, MemoryMode::TextToImage);
        let admission = AdmissionRegistry::new(crate::MODEL_ID_MEDIUM);
        admission.approve(&context).unwrap();
        let handle = prepare_bound_execution(
            Sd35Route::Medium,
            Device::Cpu,
            &contract,
            &context,
            None,
            admission.clone(),
        )
        .unwrap()
        .unwrap();
        drop(handle);
        admission.approve(&context).unwrap();
        assert!(prepare_bound_execution(
            Sd35Route::Medium,
            Device::Cpu,
            &contract,
            &context,
            None,
            admission,
        )
        .is_ok());
    }

    #[test]
    fn complete_cancel_error_and_panic_drop_release_for_warm_and_concurrent_reuse() {
        let (_temp, root) = fixture(Sd35Route::Large, "q4");
        let load = spec(Sd35Route::Large, &root, Vec::new());
        let receipt = Sd35LoadReceipt::capture(Sd35Route::Large, &load).unwrap();
        let contract = contract_from_receipt(&load, &receipt);
        let context = context(&receipt, MemoryMode::TextToImage);
        let admission = AdmissionRegistry::new(crate::MODEL_ID);
        for outcome in [
            gen_core::MemoryRunOutcome::Complete,
            gen_core::MemoryRunOutcome::Canceled,
            gen_core::MemoryRunOutcome::Error {
                message: "expected".into(),
            },
        ] {
            admission.approve(&context).unwrap();
            let mut handle = prepare_bound_execution(
                Sd35Route::Large,
                Device::Cpu,
                &contract,
                &context,
                None,
                admission.clone(),
            )
            .unwrap()
            .unwrap();
            assert!(
                admission.approve(&context).is_err(),
                "concurrent reuse must refuse"
            );
            handle.finish(outcome).unwrap();
        }
        admission.approve(&context).unwrap();
        let handle = prepare_bound_execution(
            Sd35Route::Large,
            Device::Cpu,
            &contract,
            &context,
            None,
            admission.clone(),
        )
        .unwrap()
        .unwrap();
        drop(handle);
        admission.approve(&context).unwrap();
    }

    #[test]
    fn source_image_img2img_request_passes_denoise_and_decode_geometry_under_request_scope() {
        use gen_core::PhaseObserver as _;

        let (_temp, root) = fixture(Sd35Route::Medium, "bf16");
        let load = spec(Sd35Route::Medium, &root, Vec::new());
        let receipt = Sd35LoadReceipt::capture(Sd35Route::Medium, &load).unwrap();
        let contract = contract_from_receipt(&load, &receipt);
        let ctx = context(&receipt, MemoryMode::ImageToImage);

        let mut req = GenerationRequest {
            prompt: "source_image img2img scope".into(),
            width: 1024,
            height: 1024,
            steps: Some(10),
            source_image: Some(gen_core::Image {
                width: 1200,
                height: 700,
                pixels: vec![64u8; 1200 * 700 * 3],
            }),
            strength: Some(0.4),
            features: candle_gen::gen_core::FeatureParams {
                low_res_start: Some(gen_core::LowResStartSpec::new(3, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };

        let admission = AdmissionRegistry::new(crate::MODEL_ID_MEDIUM);
        admission.approve(&ctx).unwrap();
        let mut handle = prepare_execution(
            &receipt,
            &contract,
            admission.clone(),
            Device::Cpu,
            &ctx,
            &req,
        )
        .unwrap()
        .expect("execution handle");

        handle
            .apply_to_request(&mut req)
            .expect("source_image img2img request must match normalized reference_count=0");
        admission
            .consume(&req)
            .expect("consumed request binding must match configured source_image binding");

        let plan = crate::compile_trajectory_for(crate::Variant::Medium, &req)
            .unwrap()
            .bind_load(&load);
        {
            let mut observer = handle
                .execution()
                .observer()
                .with_decode_validator(decode_validator(crate::MODEL_ID_MEDIUM));
            let run =
                gen_core::RenderRun::with_phase_observer(&plan, &req.cancel, Some(&mut observer));
            run.encode(|| Ok::<_, gen_core::Error>(()))
                .expect("conditioning phase");
            run.begin_rendering().expect("begin_rendering");
            run.reset_image_denoise_phases();
            run.begin_denoise_phase(0).expect("enter phase-0 denoise");
            run.end_denoise_phase(0).expect("leave phase-0 denoise");
            run.begin_denoise_phase(1).expect("enter phase-1 denoise");
            run.end_denoise_phase(1).expect("leave phase-1 denoise");
            run.finish_image_denoise_phases()
                .expect("finish denoise phases");
            run.decode_phase(|| Ok::<_, gen_core::Error>(()))
                .expect("decode phase geometry validation");
            run.finish_rendering();

            // on_configure_decode validates normalized hook geometry, accepts declared SD3.5
            // tile geometry before checking bounded-decode admission, and rejects undeclared overlaps:
            let not_admitted = observer
                .on_configure_decode(512, 128, handle.execution().geometry)
                .expect_err("resident/staged handle did not admit bounded decode")
                .to_string();
            assert!(
                not_admitted.contains("bounded decode was not admitted"),
                "valid (512, 128) tile geometry must pass validator and hit admission check, got: {not_admitted}"
            );
            let decode_err = observer
                .on_configure_decode(512, 64, handle.execution().geometry)
                .expect_err("SD3.5 bounded decode rejects undeclared overlap 64")
                .to_string();
            assert!(
                decode_err.contains("unsupported decode tile geometry"),
                "on_configure_decode must pass geometry check and reach decode_validator, got: {decode_err}"
            );
        }

        handle
            .finish(gen_core::MemoryRunOutcome::Complete)
            .expect("finish");
    }
}
