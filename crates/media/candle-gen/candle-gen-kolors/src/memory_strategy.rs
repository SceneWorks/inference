//! Candle/CUDA Kolors memory contract.
//!
//! This is intentionally a narrow contract: the registered provider owns only base T2I and the
//! single-reference edit route.  IP-Adapter and pose ControlNet have independent model identities
//! and must never borrow this base receipt or memory evidence.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::gen_core::snapshot_inventory::{hex_lower, update_framed};
use candle_gen::gen_core::{
    self, AdapterKind, AdapterSpec, GenerationMemory, GenerationRequest, LoadSpec,
    MemoryAssetFacts, MemoryCalibrationIdentity, MemoryComponentKind, MemoryComponentResidency,
    MemoryFormulaVariable, MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryProviderContract,
    MemoryRequestScope, MemoryResidentComponent, MemoryRunContext, MemoryRunHandle,
    MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport, PidWeights, Precision,
    PreparedMemoryExecution, Quant, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, TransformerComponent, WeightsSource,
};
#[cfg(test)]
use candle_gen::gen_core::{MemoryPhase, MemoryRunOutcome};
use sha2::{Digest, Sha256};

pub const REQUEST_EVIDENCE_REVISION: &str = "kolors-candle-request-contract-v1";
/// Bespoke IP-Adapter-Plus composition id. It owns a contract but no registered generator, so the
/// catalog reconciles it through an explicit `BespokeMemoryRouteWaiver` rather than a registration.
pub const IP_PROVIDER_ID: &str = "candle_kolors_ipadapter";
/// Bespoke strict-pose ControlNet composition id. Waived for the same reason as [`IP_PROVIDER_ID`].
pub const CONTROL_PROVIDER_ID: &str = "candle_kolors_control";
pub const KOLORS_REPOSITORY: &str = "SceneWorks/kolors-mlx";
pub const KOLORS_REVISION: &str = "aadbd49f53b66a33ef1be09384eac409cbc44061";
/// Dense upstream source used by Kolors training and adapter sample reloads.
pub const KOLORS_DIFFUSERS_REPOSITORY: &str = "Kwai-Kolors/Kolors-diffusers";
pub const KOLORS_DIFFUSERS_REVISION: &str = "7e091c75199e910a26cd1b51ed52c28de5db3711";
pub const IP_REPOSITORY: &str = "Kwai-Kolors/Kolors-IP-Adapter-Plus";
pub const IP_REVISION: &str = "5c72aa86cd8d9d23ff406d293c5473820e09e1d9";
pub const CONTROL_REPOSITORY: &str = "Kwai-Kolors/Kolors-ControlNet-Pose";
pub const CONTROL_REVISION: &str = "83e35a8033a89d2e75044b412d0e2474111578f7";
pub const PID_SDXL_REVISION: &str = "70b494831561dc2c181f04a7f057260b8785419a";
pub const PID_GEMMA_REVISION: &str = "684c553b5b41a1c835989d89f62f585e6269a7de";
pub const PHYSICAL_RECEIPT_PREFIX: &str = "kolors.physical.sha256:";
pub const ADAPTER_RECEIPT_PREFIX: &str = "kolors.adapters.ordered.sha256:";
pub const IP_RECEIPT_PREFIX: &str = "kolors.ip.sha256:";
pub const CONTROL_RECEIPT_PREFIX: &str = "kolors.control.sha256:";
pub const PID_RECEIPT_PREFIX: &str = "kolors.pid.sdxl.sha256:";
const IP_CACHE_NAMESPACE: &str = "ipadapter-kolors";
const CONTROL_CACHE_NAMESPACE: &str = "controlnet-kolors";

#[derive(Clone, Debug)]
struct SealedInventory {
    label: &'static str,
    root: PathBuf,
    paths: Vec<PathBuf>,
    files: Vec<gen_core::PinnedWeightsFile>,
}

#[derive(Clone, Debug)]
pub(crate) struct KolorsLoadSeal {
    contract: MemoryProviderContract,
    tier: MemoryNumericTier,
    inventories: Vec<SealedInventory>,
}

impl KolorsLoadSeal {
    fn capture_inventory(label: &'static str, root: &Path) -> gen_core::Result<SealedInventory> {
        let root = std::path::absolute(root)?;
        let mut paths = Vec::new();
        collect_files(&root, &mut paths)?;
        paths = paths
            .into_iter()
            .map(std::path::absolute)
            .collect::<std::io::Result<Vec<_>>>()?;
        paths.sort();
        paths.dedup();
        if paths.is_empty() {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: {label} has an empty sealed inventory"
            )));
        }
        let files = paths
            .iter()
            .map(gen_core::PinnedWeightsFile::pin)
            .collect::<gen_core::Result<Vec<_>>>()?;
        Ok(SealedInventory {
            label,
            root,
            paths,
            files,
        })
    }

    fn capture(
        provider_id: &str,
        root: &Path,
        adapters: &[AdapterSpec],
        auxiliary: Option<(&str, MemoryComponentKind, &Path, &str, &str, &str)>,
        pid: Option<&PidWeights>,
        contract: MemoryProviderContract,
        load_shape: gen_core::LoadShape,
    ) -> gen_core::Result<Self> {
        let source = validate_base_source(root)?;
        if let Some((_, _, path, repository, revision, namespace)) = auxiliary {
            validate_immutable_component_source(path, repository, revision, namespace)?;
        }
        let tier = source.physical_tier(root)?;
        validate_float_tensor_inventory(&root.join("vae"), "vae")?;
        let mut inventories = vec![Self::capture_inventory("base", root)?];
        if let Some((_, _, path, _, _, _)) = auxiliary {
            validate_float_tensor_inventory(path, "auxiliary")?;
            inventories.push(Self::capture_inventory("auxiliary", path)?);
        }
        for adapter in adapters {
            validate_float_tensor_inventory(&adapter.path, "ordered-adapter")?;
            inventories.push(Self::capture_inventory("ordered-adapter", &adapter.path)?);
        }
        if let Some(pid) = pid {
            validate_pid_source(pid)?;
            validate_float_tensor_inventory(source_path(&pid.checkpoint), "pid-student")?;
            validate_float_tensor_inventory(source_path(&pid.gemma), "pid-gemma")?;
            inventories.push(Self::capture_inventory(
                "pid-student",
                source_path(&pid.checkpoint),
            )?);
            inventories.push(Self::capture_inventory(
                "pid-gemma",
                source_path(&pid.gemma),
            )?);
        }
        if contract.provider_id != provider_id {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: sealed provider contract belongs to {}",
                contract.provider_id
            )));
        }
        let seal = Self {
            contract,
            tier,
            inventories,
        };
        seal.ensure_unchanged()?;
        let recaptured = sealed_contract(provider_id, root, adapters, auxiliary, pid, load_shape)?;
        if recaptured != seal.contract {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: artifact assembly changed while admission was sealed"
            )));
        }
        seal.ensure_unchanged()?;
        Ok(seal)
    }

    pub(crate) fn capture_load(
        root: &Path,
        adapters: &[AdapterSpec],
        pid: Option<&PidWeights>,
        load_shape: gen_core::LoadShape,
    ) -> gen_core::Result<Self> {
        let contract = sealed_contract(crate::MODEL_ID, root, adapters, None, pid, load_shape)?;
        Self::capture(
            crate::MODEL_ID,
            root,
            adapters,
            None,
            pid,
            contract,
            load_shape,
        )
    }

    pub(crate) fn capture_ip(paths: &crate::IpAdapterKolorsPaths) -> gen_core::Result<Self> {
        let contract = provider_contract_for_ip(paths)?;
        Self::capture(
            "candle_kolors_ipadapter",
            &paths.kolors_base,
            &paths.adapters,
            Some((
                IP_RECEIPT_PREFIX,
                MemoryComponentKind::IpAdapter,
                &paths.ip_adapter,
                IP_REPOSITORY,
                IP_REVISION,
                IP_CACHE_NAMESPACE,
            )),
            None,
            contract,
            gen_core::LoadShape::EagerMaterialization,
        )
    }

    pub(crate) fn capture_control(
        paths: &crate::KolorsControlPaths,
        pid: Option<&PidWeights>,
    ) -> gen_core::Result<Self> {
        let contract = provider_contract_for_control(paths, pid)?;
        Self::capture(
            "candle_kolors_control",
            &paths.kolors_base,
            &paths.adapters,
            Some((
                CONTROL_RECEIPT_PREFIX,
                MemoryComponentKind::ControlBranch,
                &paths.controlnet,
                CONTROL_REPOSITORY,
                CONTROL_REVISION,
                CONTROL_CACHE_NAMESPACE,
            )),
            pid,
            contract,
            gen_core::LoadShape::EagerMaterialization,
        )
    }

    pub(crate) fn contract(&self) -> &MemoryProviderContract {
        &self.contract
    }

    pub(crate) fn tier(&self) -> MemoryNumericTier {
        self.tier
    }

    pub(crate) fn ensure_unchanged(&self) -> gen_core::Result<()> {
        for inventory in &self.inventories {
            let mut current = Vec::new();
            collect_files(&inventory.root, &mut current)?;
            current = current
                .into_iter()
                .map(std::path::absolute)
                .collect::<std::io::Result<Vec<_>>>()?;
            current.sort();
            current.dedup();
            if current != inventory.paths {
                return Err(gen_core::Error::Unsupported(format!(
                    "kolors: {} inventory changed after admission",
                    inventory.label
                )));
            }
            for pin in &inventory.files {
                pin.verify_unchanged()?;
            }
        }
        Ok(())
    }
}

#[derive(Default)]
struct ComponentReceipt {
    bytes: u64,
    runtime_bytes: u64,
    encoded: bool,
    digest: Sha256,
}

/// The shared snapshot-inventory policy (sc-27253), refusing hidden/partial-download markers.
fn collect_files(path: &Path, files: &mut Vec<PathBuf>) -> gen_core::Result<()> {
    files.extend(gen_core::snapshot_inventory::collect_regular_files(
        "kolors receipt",
        path,
        gen_core::snapshot_inventory::InventoryPolicy::REJECT_MARKERS,
    )?);
    Ok(())
}

fn validate_float_tensor_inventory(path: &Path, label: &str) -> gen_core::Result<()> {
    let mut files = Vec::new();
    collect_files(path, &mut files)?;
    files.retain(|file| file.extension().and_then(|ext| ext.to_str()) == Some("safetensors"));
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: {label} has no safetensors tensor inventory"
        )));
    }
    let (headers, encoded) = component_header_rows(&files, label)?;
    if headers.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: {label} tensor inventory is empty"
        )));
    }
    for h in &headers {
        if !h.is_float() && !encoded.contains_key(&h.name) {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: {label} tensor {} uses non-floating {:?} storage",
                h.name, h.dtype
            )));
        }
    }
    Ok(())
}

fn receipt_for(label: &str, path: &Path) -> gen_core::Result<ComponentReceipt> {
    let mut files = Vec::new();
    collect_files(path, &mut files)?;
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors receipt component {label} is empty"
        )));
    }
    files.sort();
    let mut receipt = ComponentReceipt::default();
    update_framed(&mut receipt.digest, label.as_bytes());
    let shards: Vec<_> = files
        .iter()
        .filter(|path| path.extension().is_some_and(|ext| ext == "safetensors"))
        .cloned()
        .collect();
    let (headers, encoded) = component_header_rows(&shards, label)?;
    receipt.encoded = !encoded.is_empty();
    receipt.runtime_bytes = headers.iter().try_fold(0_u64, |sum, h| {
        let width = if h.is_float() {
            4
        } else {
            h.dtype.size() as u64
        };
        let bytes = match encoded.get(&h.name) {
            Some(&bytes) => bytes,
            None => h.materialized_bytes(width)?,
        };
        sum.checked_add(bytes).ok_or_else(|| {
            gen_core::Error::Unsupported("kolors runtime tensor bytes overflow".into())
        })
    })?;
    for file in files {
        let relative = file.strip_prefix(path).unwrap_or(file.as_path());
        update_framed(&mut receipt.digest, relative.to_string_lossy().as_bytes());
        let mut reader = BufReader::new(File::open(&file).map_err(|error| {
            gen_core::Error::Msg(format!("kolors receipt opens {}: {error}", file.display()))
        })?);
        let mut file_digest = Sha256::new();
        let mut buffer = [0_u8; 1024 * 1024];
        loop {
            let count = reader.read(&mut buffer).map_err(|error| {
                gen_core::Error::Msg(format!("kolors receipt reads {}: {error}", file.display()))
            })?;
            if count == 0 {
                break;
            }
            receipt.bytes = receipt.bytes.saturating_add(count as u64);
            file_digest.update(&buffer[..count]);
        }
        update_framed(&mut receipt.digest, &file_digest.finalize());
    }
    Ok(receipt)
}

type ComponentHeaderRows = (
    Vec<gen_core::weightsmeta::SafetensorsTensorHeader>,
    BTreeMap<String, u64>,
);

fn component_header_rows(files: &[PathBuf], label: &str) -> gen_core::Result<ComponentHeaderRows> {
    let mut headers = Vec::new();
    for path in files {
        headers.extend(gen_core::weightsmeta::safetensors_path_tensor_headers(
            path,
        )?);
    }
    // ChatGLM word embeddings have an indexed lookup. LoRA/LoKr factors are
    // coefficients for the additive operator. Neither is a base matrix GEMM.
    let encoded = gen_core::checkpoint_codec::projected_checkpoint_bytes(
        files,
        &headers,
        |_| 4,
        &candle_gen::logical_weights::CandleCodecResidency::default_device_for_admission(),
        |name, shape| {
            !matches!(label, "adapter" | "ordered-adapter")
                && shape.len() == 2
                && name.ends_with(".weight")
                && !name.ends_with("embeddings.weight")
                && !name.ends_with("embedding.weight")
        },
    )?;
    Ok((headers, encoded))
}

fn source_path(source: &WeightsSource) -> &Path {
    match source {
        WeightsSource::Dir(path) | WeightsSource::File(path) => path,
    }
}

fn adapter_receipt(adapters: &[AdapterSpec]) -> gen_core::Result<Option<ComponentReceipt>> {
    if adapters.is_empty() {
        return Ok(None);
    }
    let mut combined = ComponentReceipt::default();
    update_framed(&mut combined.digest, b"ordered-kolors-adapters-v1");
    for (index, adapter) in adapters.iter().enumerate() {
        let item = receipt_for("adapter", &adapter.path)?;
        combined.bytes = combined.bytes.saturating_add(item.bytes);
        combined.runtime_bytes = combined.runtime_bytes.saturating_add(item.runtime_bytes);
        update_framed(&mut combined.digest, &(index as u64).to_le_bytes());
        update_framed(
            &mut combined.digest,
            match adapter.kind {
                AdapterKind::Lora => b"lora",
                AdapterKind::Lokr => b"lokr",
            },
        );
        update_framed(&mut combined.digest, &adapter.scale.to_bits().to_le_bytes());
        update_framed(&mut combined.digest, &item.digest.finalize());
    }
    Ok(Some(combined))
}

fn pid_receipt(pid: Option<&PidWeights>) -> gen_core::Result<Option<ComponentReceipt>> {
    let Some(pid) = pid else { return Ok(None) };
    validate_pid_source(pid)?;
    let student = receipt_for("pid-student", source_path(&pid.checkpoint))?;
    let gemma = receipt_for("pid-gemma", source_path(&pid.gemma))?;
    let mut combined = ComponentReceipt {
        bytes: student.bytes.saturating_add(gemma.bytes),
        runtime_bytes: student.runtime_bytes.saturating_add(gemma.runtime_bytes),
        ..Default::default()
    };
    update_framed(&mut combined.digest, b"kolors-pid-sdxl-v1");
    update_framed(&mut combined.digest, &student.digest.finalize());
    update_framed(&mut combined.digest, &gemma.digest.finalize());
    Ok(Some(combined))
}

fn validate_pid_source(pid: &PidWeights) -> gen_core::Result<()> {
    let WeightsSource::File(student) = &pid.checkpoint else {
        return Err(gen_core::Error::Unsupported(
            "kolors: PiD SDXL student must be one exact safetensors file".into(),
        ));
    };
    let WeightsSource::Dir(gemma) = &pid.gemma else {
        return Err(gen_core::Error::Unsupported(
            "kolors: PiD Gemma must be one exact snapshot directory".into(),
        ));
    };
    let filename = student
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or_default();
    if filename != "pid_sdxl_2kto4k.safetensors"
        || !(path_has_suffix(
            student,
            &[
                "models--SceneWorks--pid-sdxl",
                "snapshots",
                PID_SDXL_REVISION,
                filename,
            ],
        ) || path_has_suffix(
            student,
            &["SceneWorks__pid-sdxl", PID_SDXL_REVISION, filename],
        ) || path_has_suffix(student, &["pid-sdxl", PID_SDXL_REVISION, filename]))
        || !(path_has_suffix(
            gemma,
            &[
                "models--SceneWorks--gemma-2-2b-it",
                "snapshots",
                PID_GEMMA_REVISION,
            ],
        ) || path_has_suffix(gemma, &["SceneWorks__gemma-2-2b-it", PID_GEMMA_REVISION])
            || path_has_suffix(gemma, &["gemma-2-2b-it", PID_GEMMA_REVISION]))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: PiD requires exact SceneWorks/pid-sdxl@{PID_SDXL_REVISION} and SceneWorks/gemma-2-2b-it@{PID_GEMMA_REVISION}"
        )));
    }
    Ok(())
}

/// Activation dtype the loaded Kolors pipeline computes in. Unlike the rest of the SDXL family,
/// Kolors runs **f32 everywhere** (`pipeline::f32_vb`, `unet.rs`'s "the model runs at f32" recipe —
/// f32 activations over bf16 weights), so its activation elements cost four bytes, not two.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::F32;

/// Architecture axes for a materialized Kolors snapshot (epic SC-22657, E2).
///
/// Kolors' denoiser is the **SDXL UNet**, built from the crate's own [`crate::unet::UNetShape`]
/// rather than from any snapshot `config.json` (the loader never reads one), and its decoder is the
/// SDXL `AutoencoderKL` from `pipeline::sdxl_vae_config`. The axes are therefore read back off
/// those two structs.
///
/// Four axes are structurally absent for a UNet denoiser and are declared absent, never zero (E2):
///
/// * `attention_heads` — the head count is per stage (5/10/20 across `320/640/1280`); there is no
///   single uniform head count to declare.
/// * `transformer_blocks` — a UNet is a down/mid/up convolutional trunk, not a uniform block stack.
/// * `patch_size` — the UNet consumes the latent grid directly; nothing is patchified.
/// * `vae_temporal_scale` — the SDXL `AutoencoderKL` is an image VAE with no temporal axis.
///
/// `head_dim` *is* uniform (`out_channels / attention_head_dim` = 64 in all three stages) and is
/// published only when every stage agrees, so a non-uniform geometry declines it rather than
/// claiming a head width it does not have.
///
/// `root` is the caller's proof of a materialized snapshot: the weights-free contract surface
/// ([`provider_contract_for`]) has resolved nothing and keeps every axis `None`.
fn architecture_facts(root: &Path) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    if !root.is_dir() {
        return gen_core::MemoryArchitectureFacts::default();
    }
    let unet = crate::unet::UNetShape::sdxl();
    let mut stage_widths = unet
        .blocks
        .iter()
        .map(|block| match block.attention_head_dim {
            heads if heads != 0 && block.out_channels % heads == 0 => {
                af::declared(block.out_channels / heads)
            }
            _ => None,
        });
    let head_dim = match stage_widths.next() {
        Some(first) if first.is_some() && stage_widths.all(|width| width == first) => first,
        _ => None,
    };
    let vae = crate::pipeline::sdxl_vae_config();
    gen_core::MemoryArchitectureFacts {
        // Per-stage head counts (5/10/20): no uniform head count exists to declare.
        attention_heads: None,
        head_dim,
        // A UNet down/mid/up trunk is not a uniform transformer-block stack.
        transformer_blocks: None,
        // The UNet consumes the latent grid directly; there is no patchification.
        patch_size: None,
        latent_channels: af::declared(vae.latent_channels),
        // Each `block_out_channels` stage after the first halves both spatial axes: 4 stages => x8.
        vae_spatial_scale: vae
            .block_out_channels
            .len()
            .checked_sub(1)
            .filter(|shift| *shift <= 5)
            .map(|shift| 1_u32 << shift),
        // The SDXL `AutoencoderKL` is an image VAE: no temporal axis exists to declare.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
    }
}

fn sealed_contract(
    provider_id: &str,
    root: &Path,
    adapters: &[AdapterSpec],
    auxiliary: Option<(&str, MemoryComponentKind, &Path, &str, &str, &str)>,
    pid: Option<&PidWeights>,
    load_shape: gen_core::LoadShape,
) -> gen_core::Result<MemoryProviderContract> {
    let source = validate_base_source(root)?;
    // sc-22732: the proven tier is the production calibration key, not a discarded side effect.
    let tier = source.physical_tier(root)?;
    let conditioning_tokenizer = receipt_for("kolors-tokenizer", &root.join("tokenizer"))?;
    let conditioning_text = receipt_for("kolors-chatglm", &root.join("text_encoder"))?;
    let transformer = receipt_for("kolors-unet", &root.join("unet"))?;
    let decoder = receipt_for("kolors-vae-f32", &root.join("vae"))?;
    let mut encoded = conditioning_text.encoded || transformer.encoded || decoder.encoded;
    let conditioning_bytes = conditioning_text.runtime_bytes;
    if conditioning_bytes == 0 || transformer.runtime_bytes == 0 || decoder.runtime_bytes == 0 {
        return Err(gen_core::Error::Unsupported(
            "kolors receipt has an empty runtime component inventory".into(),
        ));
    }
    let mut physical = Sha256::new();
    update_framed(&mut physical, source.repository().as_bytes());
    update_framed(&mut physical, source.revision().as_bytes());
    update_framed(&mut physical, &conditioning_tokenizer.digest.finalize());
    update_framed(&mut physical, &conditioning_text.digest.finalize());
    update_framed(&mut physical, &transformer.digest.finalize());
    update_framed(&mut physical, &decoder.digest.finalize());
    let mut components = vec![MemoryResidentComponent {
        id: format!(
            "{PHYSICAL_RECEIPT_PREFIX}{}",
            hex_lower(&physical.finalize())
        ),
        kind: MemoryComponentKind::TransformerSubStack(TransformerComponent::Dit),
        resident_bytes: transformer.runtime_bytes,
        bounded_by: Some(MemoryStrategy::StagedResidency),
        residency: MemoryComponentResidency::WholeRender,
    }];
    let mut overlay_bytes = 0_u64;
    if let Some(adapter) = adapter_receipt(adapters)? {
        overlay_bytes = overlay_bytes.saturating_add(adapter.runtime_bytes);
        components.push(MemoryResidentComponent {
            id: format!(
                "{ADAPTER_RECEIPT_PREFIX}{}",
                hex_lower(&adapter.digest.finalize())
            ),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: adapter.runtime_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    if let Some((prefix, kind, path, repository, revision, cache_namespace)) = auxiliary {
        let canonical =
            validate_immutable_component_source(path, repository, revision, cache_namespace)?;
        let receipt = receipt_for(prefix, &canonical)?;
        encoded |= receipt.encoded;
        overlay_bytes = overlay_bytes.saturating_add(receipt.runtime_bytes);
        components.push(MemoryResidentComponent {
            id: format!("{prefix}{}", hex_lower(&receipt.digest.finalize())),
            kind,
            resident_bytes: receipt.runtime_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    if let Some(pid) = pid_receipt(pid)? {
        overlay_bytes = overlay_bytes.saturating_add(pid.runtime_bytes);
        components.push(MemoryResidentComponent {
            id: format!("{PID_RECEIPT_PREFIX}{}", hex_lower(&pid.digest.finalize())),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: pid.runtime_bytes,
            bounded_by: Some(MemoryStrategy::StagedResidency),
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    let calibration_override = if matches!(source, BaseSource::Rehost(_)) && !encoded {
        production_calibration_identity(provider_id, tier.quant, adapters, pid, load_shape)
    } else {
        None
    };
    let spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf())).with_load_shape(load_shape);
    route_for_id(provider_id)?.derive_memory_contract_with_overrides(
        &spec,
        RouteMemoryDerivationMode::Production,
        RouteMemoryRuntimeFacts {
            asset_facts: MemoryAssetFacts {
                conditioning_bytes,
                transformer_bytes: transformer.runtime_bytes,
                decoder_bytes: decoder.runtime_bytes,
                base_bytes: conditioning_bytes
                    .saturating_add(transformer.runtime_bytes)
                    .saturating_add(decoder.runtime_bytes),
                overlay_bytes,
            },
            resident_components: components,
            replace_resident_components: true,
            calibration_override: Some(calibration_override),
            // The seal is the only path that has proven a materialized snapshot, so it is the
            // only one that may publish architecture axes; `provider_contract_for` stays the empty
            // weights-free surface.
            architecture_facts_override: Some(architecture_facts(root)),
            ..Default::default()
        },
    )
}

fn path_has_suffix(path: &Path, suffix: &[&str]) -> bool {
    let components = path
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    components.ends_with(
        &suffix
            .iter()
            .map(|part| (*part).to_owned())
            .collect::<Vec<_>>(),
    )
}

/// Source provenance and declared packing are separate from the physical header proof. In
/// particular, an upstream snapshot's revision leaf is never interpreted as a numeric tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BaseSource {
    Rehost(Option<Quant>),
    Diffusers,
}

impl BaseSource {
    fn repository(self) -> &'static str {
        match self {
            Self::Rehost(_) => KOLORS_REPOSITORY,
            Self::Diffusers => KOLORS_DIFFUSERS_REPOSITORY,
        }
    }

    fn revision(self) -> &'static str {
        match self {
            Self::Rehost(_) => KOLORS_REVISION,
            Self::Diffusers => KOLORS_DIFFUSERS_REVISION,
        }
    }

    fn physical_tier(self, root: &Path) -> gen_core::Result<MemoryNumericTier> {
        let tier = physical_tier(root)?;
        let expected = match self {
            Self::Rehost(quant) => quant,
            Self::Diffusers => None,
        };
        if tier.quant != expected {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: {}@{} source packing disagrees with physical tensor tier",
                self.repository(),
                self.revision()
            )));
        }
        Ok(tier)
    }
}

fn validate_base_source(root: &Path) -> gen_core::Result<BaseSource> {
    let canonical = std::fs::canonicalize(root).map_err(|error| {
        gen_core::Error::Msg(format!(
            "kolors cannot canonicalize source {}: {error}",
            root.display()
        ))
    })?;
    if path_has_suffix(
        &canonical,
        &[
            "models--Kwai-Kolors--Kolors-diffusers",
            "snapshots",
            KOLORS_DIFFUSERS_REVISION,
        ],
    ) || path_has_suffix(
        &canonical,
        &["Kwai-Kolors__Kolors-diffusers", KOLORS_DIFFUSERS_REVISION],
    ) || path_has_suffix(&canonical, &["Kolors-diffusers", KOLORS_DIFFUSERS_REVISION])
    {
        return Ok(BaseSource::Diffusers);
    }
    let tier = canonical.file_name().and_then(|name| name.to_str());
    let quant = match tier {
        Some("q4") => Some(Quant::Q4),
        Some("q8") => Some(Quant::Q8),
        Some("bf16") => None,
        _ => {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors source must resolve to exact immutable {KOLORS_REPOSITORY}@{KOLORS_REVISION}/{{q4,q8,bf16}} or {KOLORS_DIFFUSERS_REPOSITORY}@{KOLORS_DIFFUSERS_REVISION}"
            )))
        }
    };
    let tier = tier.expect("matched a UTF-8 tier");
    let valid = path_has_suffix(
        &canonical,
        &[
            "models--SceneWorks--kolors-mlx",
            "snapshots",
            KOLORS_REVISION,
            tier,
        ],
    ) || path_has_suffix(
        &canonical,
        &["SceneWorks__kolors-mlx", KOLORS_REVISION, tier],
    ) || path_has_suffix(&canonical, &["kolors-mlx", KOLORS_REVISION, tier]);
    if !valid {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors source must resolve to exact immutable {KOLORS_REPOSITORY}@{KOLORS_REVISION}/{tier}"
        )));
    }
    Ok(BaseSource::Rehost(quant))
}

fn validate_immutable_component_source(
    path: &Path,
    repository: &str,
    revision: &str,
    cache_namespace: &str,
) -> gen_core::Result<PathBuf> {
    let lexical = std::path::absolute(path)?;
    std::fs::canonicalize(&lexical).map_err(|error| {
        gen_core::Error::Msg(format!(
            "kolors cannot canonicalize component source {}: {error}",
            path.display()
        ))
    })?;
    let repository_name = repository.rsplit('/').next().unwrap_or(repository);
    let repository_marker = format!("models--{}", repository.replace('/', "--"));
    let components = lexical
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    let has_snapshot = components
        .windows(3)
        .any(|window| window == [repository_marker.as_str(), "snapshots", revision]);
    let has_app_cache = components
        .windows(2)
        .any(|window| window == [cache_namespace, revision]);
    let has_plain = components
        .windows(2)
        .any(|window| window == [repository_name, revision]);
    if !(has_snapshot || has_app_cache || has_plain) {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors component source must resolve inside immutable {repository}@{revision}"
        )));
    }
    Ok(lexical)
}

pub fn provider_contract_for_load(
    root: &Path,
    adapters: &[AdapterSpec],
    pid: Option<&PidWeights>,
    load_shape: gen_core::LoadShape,
) -> gen_core::Result<MemoryProviderContract> {
    sealed_contract(crate::MODEL_ID, root, adapters, None, pid, load_shape)
}

/// The two composed routes are assembled from typed path structs, never from a [`LoadSpec`]
/// (`KolorsIpAdapterGenerator::load` / `KolorsControlGenerator::load` take `IpAdapterKolorsPaths` /
/// `KolorsControlPaths`), so there is no spec load shape to thread here — they eagerly materialize
/// and declare exactly that.
pub fn provider_contract_for_ip(
    paths: &crate::IpAdapterKolorsPaths,
) -> gen_core::Result<MemoryProviderContract> {
    sealed_contract(
        IP_PROVIDER_ID,
        &paths.kolors_base,
        &paths.adapters,
        Some((
            IP_RECEIPT_PREFIX,
            MemoryComponentKind::IpAdapter,
            &paths.ip_adapter,
            IP_REPOSITORY,
            IP_REVISION,
            IP_CACHE_NAMESPACE,
        )),
        None,
        gen_core::LoadShape::EagerMaterialization,
    )
}

/// See [`provider_contract_for_ip`]: the strict-pose composition likewise has no [`LoadSpec`].
pub fn provider_contract_for_control(
    paths: &crate::KolorsControlPaths,
    pid: Option<&PidWeights>,
) -> gen_core::Result<MemoryProviderContract> {
    sealed_contract(
        CONTROL_PROVIDER_ID,
        &paths.kolors_base,
        &paths.adapters,
        Some((
            CONTROL_RECEIPT_PREFIX,
            MemoryComponentKind::ControlBranch,
            &paths.controlnet,
            CONTROL_REPOSITORY,
            CONTROL_REVISION,
            CONTROL_CACHE_NAMESPACE,
        )),
        pid,
        gen_core::LoadShape::EagerMaterialization,
    )
}

pub fn provider_overlay_identity(contract: &MemoryProviderContract) -> Option<String> {
    let prefixes = [
        PHYSICAL_RECEIPT_PREFIX,
        ADAPTER_RECEIPT_PREFIX,
        IP_RECEIPT_PREFIX,
        CONTROL_RECEIPT_PREFIX,
        PID_RECEIPT_PREFIX,
    ];
    let identities = contract
        .resident_components()
        .iter()
        .filter(|component| {
            prefixes
                .iter()
                .any(|prefix| component.id.starts_with(prefix))
        })
        .map(|component| component.id.as_str())
        .collect::<Vec<_>>();
    (!identities.is_empty()).then(|| identities.join("+"))
}

/// Source-owned identity of the **weights-free registry-conformance** surface (sc-22732, epic
/// sc-22723 E1/E4).
///
/// `provider_contract_for` is reached both by the sealed production path and by every
/// declaration-only surface (`provider_contract`, `weights_free_contract`, `composed_contract_for`).
/// Until sc-22732 all of them stamped the production string, so a conformance context assembled with
/// no snapshot on disk satisfied a real load's calibration handshake. The declaration surfaces now
/// publish this namespace instead — an identity, not `None`, because `provider_contract()` has
/// always carried one and the registry conformance walk needs one (publishing `None` would require
/// `validate_context`'s structural-estimate branch, which is out of scope here).
pub const STATIC_BEHAVIOR_FINGERPRINT: &str = "kolors-candle-registry-behavior-v1";

/// The kebab route token that discriminates the three Kolors provider ids.
///
/// `MemoryProviderContract::conformance_errors` requires lowercase kebab tokens and the composed ids
/// are snake_case, so `candle_kolors_ipadapter` is spelled `ipadapter` here.
#[cfg(test)]
fn route_token(provider_id: &str) -> Option<&'static str> {
    match provider_id {
        crate::MODEL_ID => Some("kolors"),
        IP_PROVIDER_ID => Some("ipadapter"),
        CONTROL_PROVIDER_ID => Some("control"),
        _ => None,
    }
}

/// Per-route static behavior identity for the weights-free declaration surfaces.
///
/// Keyed on the route so one selector's handshake cannot be replayed against another's, exactly as
/// the production table is. It carries no tier token because a surface with no snapshot on disk has
/// proven no tier — that is the whole distinction between this namespace and the production one.
#[cfg(test)]
fn static_behavior_identity(
    provider_id: &str,
    load_shape: gen_core::LoadShape,
) -> MemoryCalibrationIdentity {
    let route = route_token(provider_id).unwrap_or("unknown");
    MemoryCalibrationIdentity::new(format!("{STATIC_BEHAVIOR_FINGERPRINT}-{route}"), load_shape)
}

/// Production calibration identity TABLE, keyed on (route, **proven artifact tier**) — sc-22732,
/// epic sc-22723 E1/E4.
///
/// This is the table, not the binding: only `production_calibration_identity`, fed the tier
/// [`physical_tier`] proved from real tensor headers, may turn one of these strings into a contract
/// identity.
///
/// The three Kolors contracts share one physical base but are deliberately independent evidence
/// identities (base T2I/edit, IP-Adapter, strict-pose ControlNet); a single shared fingerprint let
/// any one of them satisfy another's calibration check. What sc-22732 adds is the **tier**: the old
/// `kolors-candle-{route}-staged-chatglm-unet-f32-vae-v1` was one string for all three advertised
/// tiers, so an anchor captured on q4 was indistinguishable from one captured on q8 or bf16.
///
/// **No measured cell is retired by this rename.** The old string is not declared in any SceneWorks
/// manifest — `config/manifests/builtin.models.jsonc` has the kolors `candle` block as `null` — the
/// module documentation states no tier, date, revision or "measured" claim for it, and its own doc
/// justified it solely as a per-route collision guard. There is therefore no evidence keyed on the
/// old spelling to invalidate.
///
/// Offload policy and load shape are deliberately NOT inputs:
/// [`MemoryCalibrationIdentity::load_shape`] carries the materialization axis separately.
pub fn production_calibration_fingerprint(
    provider_id: &str,
    artifact_tier: Option<Quant>,
) -> Option<String> {
    MEMORY_PROFILE
        .fingerprint?
        .fingerprint(provider_id, Quant::affine_tier_label(artifact_tier)?)
}

const FINGERPRINTS: gen_core::MemoryFingerprintTable = gen_core::MemoryFingerprintTable {
    template: "kolors-candle-{route}-{tier}-staged-chatglm-unet-f32-vae-v1",
    routes: &[
        (crate::MODEL_ID, "kolors"),
        (IP_PROVIDER_ID, "ipadapter"),
        (CONTROL_PROVIDER_ID, "control"),
    ],
    pins: &[],
};

/// The identity a sealed rehost Kolors contract publishes, bound to the artifact it opened.
/// The caller withholds this table for the upstream diffusers source: no rehost cell certifies it.
///
/// The tier comes from [`physical_tier`], which cross-checks each component's `config.json` marker
/// against the real safetensors header dtypes, shapes and packed-triple geometry and refuses a
/// snapshot whose ChatGLM and UNet disagree — a strong proof, kept as-is.
///
/// **What withholds an identity.** A user LoRA stack or a PiD decode overlay is a resident set no
/// clean anchor priced, on ANY route, so either withholds. The IP-Adapter and ControlNet routes are
/// overlay identities *by construction* — the overlay they are named for is what the route IS, and
/// the cell already covers it — so their own auxiliary never withholds; only the user-supplied
/// stack does.
fn production_calibration_identity(
    provider_id: &str,
    artifact_tier: Option<Quant>,
    adapters: &[AdapterSpec],
    pid: Option<&PidWeights>,
    load_shape: gen_core::LoadShape,
) -> Option<MemoryCalibrationIdentity> {
    if !adapters.is_empty() || pid.is_some() {
        return None;
    }
    production_calibration_fingerprint(provider_id, artifact_tier)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, load_shape))
}

const KOLORS_STATIC_FINGERPRINT: &str = "kolors-candle-registry-behavior-v1-kolors";
const KOLORS_IP_STATIC_FINGERPRINT: &str = "kolors-candle-registry-behavior-v1-ipadapter";
const KOLORS_CONTROL_STATIC_FINGERPRINT: &str = "kolors-candle-registry-behavior-v1-control";

const KOLORS_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
];

pub(crate) fn snapshot_architecture_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    candle_gen::architecture_facts::snapshot_root(spec)
        .map(architecture_facts)
        .unwrap_or_default()
}

pub(crate) fn route_for_id(provider_id: &str) -> gen_core::Result<gen_core::RouteRecord> {
    match provider_id {
        crate::MODEL_ID => Ok(crate::route_base()),
        IP_PROVIDER_ID => Ok(crate::route_ip_composed()),
        CONTROL_PROVIDER_ID => Ok(crate::route_control_composed()),
        other => Err(gen_core::Error::Unsupported(format!(
            "kolors: {other} is not a Kolors memory route"
        ))),
    }
}

pub(crate) fn memory_contract_spec(provider_id: &str) -> RouteMemoryContractSpec {
    let static_fp = match provider_id {
        crate::MODEL_ID => KOLORS_STATIC_FINGERPRINT,
        IP_PROVIDER_ID => KOLORS_IP_STATIC_FINGERPRINT,
        CONTROL_PROVIDER_ID => KOLORS_CONTROL_STATIC_FINGERPRINT,
        _ => KOLORS_STATIC_FINGERPRINT,
    };
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STREAMABLE,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::Missing,
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: KOLORS_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(static_fp),
            production_default: RouteCalibrationSource::Fixed(static_fp),
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: None,
            validate_supported_quants_from_weight_plan: false,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::AllowOptional,
            allow_extra_controls: true,
            allow_ip_adapter: RouteOverlayDirRule::AllowAny,
            allow_pid_when_clean_base: true,
            allow_identity: true,
            allow_external_text_encoder: true,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// The declaration-only base contract, at the eager shape a caller holding no [`LoadSpec`] must
/// assume. Callers that DO hold one ([`ip_composed_contract`], [`control_composed_contract`])
/// pass the spec's own shape instead.
#[cfg(test)]
pub fn provider_contract() -> MemoryProviderContract {
    let load_shape = gen_core::LoadShape::EagerMaterialization;
    provider_contract_for(
        crate::MODEL_ID,
        load_shape,
        Some(static_behavior_identity(crate::MODEL_ID, load_shape)),
    )
}

/// Bespoke IP-Adapter and ControlNet routes deliberately mint independent contracts; they may share
/// a physical Kolors base but never a provider/evidence identity.
#[cfg(test)]
pub fn provider_contract_for(
    provider_id: &str,
    load_shape: gen_core::LoadShape,
    calibration: Option<MemoryCalibrationIdentity>,
) -> MemoryProviderContract {
    let spec =
        LoadSpec::new(WeightsSource::Dir("/__weights_free__".into())).with_load_shape(load_shape);
    route_for_id(provider_id)
        .expect("kolors provider_contract_for requires a registered Kolors route id")
        .derive_memory_contract_with_overrides(
            &spec,
            RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                calibration_override: Some(calibration),
                architecture_facts_override: Some(gen_core::MemoryArchitectureFacts::default()),
                ..Default::default()
            },
        )
        .expect("kolors route contract derivation must succeed")
}

fn component_quantization(root: &Path, component: &str) -> gen_core::Result<Option<(u8, usize)>> {
    let bytes = candle_gen::gen_core::__model_input_reader!(
std::fs::read(root.join(component).join("config.json")),
"crates/media/candle-gen/candle-gen-kolors/src/memory_strategy.rs::component_quantization::std::fs::read@43178",
ArtifactInput,
root.join(component).join("config.json"),
|__model_input_path| std::fs::read(__model_input_path)
).map_err(|error| {
        gen_core::Error::Msg(format!("kolors: read physical {component} tier: {error}"))
    })?;
    let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
        gen_core::Error::Msg(format!("kolors: parse physical {component} tier: {error}"))
    })?;
    let Some(quantization) = value.get("quantization") else {
        return Ok(None);
    };
    let bits = quantization
        .get("bits")
        .and_then(serde_json::Value::as_u64)
        .and_then(|bits| u8::try_from(bits).ok())
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "kolors: packed {component} lacks valid quantization.bits"
            ))
        })?;
    let group = quantization
        .get("group_size")
        .and_then(serde_json::Value::as_u64)
        .and_then(|group| usize::try_from(group).ok())
        .ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "kolors: packed {component} lacks valid quantization.group_size"
            ))
        })?;
    Ok(Some((bits, group)))
}

fn inspect_component_tier(root: &Path, component: &str) -> gen_core::Result<Option<(u8, usize)>> {
    use gen_core::weightsmeta::Dtype;
    let dir = root.join(component);
    let mut files = Vec::new();
    collect_files(&dir, &mut files)?;
    files.retain(|path| path.extension().and_then(|ext| ext.to_str()) == Some("safetensors"));
    if files.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: {component} has no safetensors inventory"
        )));
    }
    let (rows, encoded) = component_header_rows(&files, component)?;
    let mut headers = BTreeMap::new();
    for header in rows {
        if headers.insert(header.name.clone(), header).is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: duplicate {component} tensor across shards"
            )));
        }
    }
    let packed_bases = headers
        .keys()
        .filter_map(|name| name.strip_suffix(".scales").map(str::to_owned))
        .collect::<BTreeSet<_>>();
    let configured = component_quantization(root, component)?;
    if packed_bases.is_empty() {
        if configured.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: {component} config claims packing but tensor headers are dense"
            )));
        }
        // The shipped `SceneWorks/kolors-mlx` rehost stores the upstream Kwai `model.fp16-*` shards
        // as F16 (ChatGLM and UNet alike); the pipeline reads every dense tensor at F32 through
        // `mmap_var_builder`/`load_sorted_mmap`, so F16 and BF16 storage are the same load. Either
        // half-width storage resolves to the BF16 numeric identity below (sc-22738).
        if headers.is_empty()
            || !headers
                .values()
                .all(|header| is_dense_half(header.dtype) || encoded.contains_key(&header.name))
        {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: dense {component} must contain F16/BF16 tensors only"
            )));
        }
        return Ok(None);
    }
    let Some((bits, group)) = configured else {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: packed {component} headers have no matching quantization config"
        )));
    };
    if !matches!(bits, 4 | 8) || group != candle_gen::quant::MLX_GROUP_SIZE {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: unsupported packed {component} {bits}-bit/group-{group}"
        )));
    }
    for base in &packed_bases {
        let weight = headers.get(&format!("{base}.weight")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "kolors: packed {component} {base} is missing .weight"
            ))
        })?;
        let scales = headers
            .get(&format!("{base}.scales"))
            .expect("base came from scales");
        let biases = headers.get(&format!("{base}.biases")).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "kolors: packed {component} {base} is missing .biases"
            ))
        })?;
        if weight.dtype != Dtype::U32 || scales.dtype != Dtype::BF16 || biases.dtype != Dtype::BF16
        {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: packed {component} {base} must use U32/BF16/BF16"
            )));
        }
        let [weight_rows, packed_columns] = weight.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: packed {component} {base}.weight must be rank 2"
            )));
        };
        let [scale_rows, scale_columns] = scales.shape.as_slice() else {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: packed {component} {base}.scales must be rank 2"
            )));
        };
        let input = scale_columns.checked_mul(group).ok_or_else(|| {
            gen_core::Error::Unsupported("kolors: packed input width overflow".into())
        })?;
        let encoded = packed_columns.checked_mul(32).ok_or_else(|| {
            gen_core::Error::Unsupported("kolors: packed tensor width overflow".into())
        })?;
        let resolved = encoded
            .checked_div(input)
            .filter(|_| input > 0 && encoded.is_multiple_of(input));
        if weight_rows != scale_rows
            || resolved != Some(usize::from(bits))
            || scales.shape != biases.shape
        {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: packed {component} {base} crosses config width or affine geometry"
            )));
        }
    }
    for (name, header) in &headers {
        let base = name
            .strip_suffix(".weight")
            .or_else(|| name.strip_suffix(".scales"))
            .or_else(|| name.strip_suffix(".biases"));
        if base.is_some_and(|base| packed_bases.contains(base)) {
            continue;
        }
        // Packed tiers keep the embeddings/norms un-packed in the source's own F16 (see the dense
        // arm above); only the packed `.scales`/`.biases` are pinned to BF16.
        if !is_dense_half(header.dtype) && !encoded.contains_key(name) {
            return Err(gen_core::Error::Unsupported(format!(
                "kolors: non-packed {component} tensor {name} must be F16 or BF16"
            )));
        }
    }
    Ok(Some((bits, group)))
}

/// Half-width dense storage the F32 loader accepts unchanged: the rehost's F16 shards or BF16.
fn is_dense_half(dtype: gen_core::weightsmeta::Dtype) -> bool {
    use gen_core::weightsmeta::Dtype;
    matches!(dtype, Dtype::F16 | Dtype::BF16)
}

/// The selected numeric tier comes from physical tensor headers plus matching configuration, never
/// from a requested UI label. q4/q8 are valid only when ChatGLM and UNet have identical packing.
pub fn physical_tier(root: &Path) -> gen_core::Result<MemoryNumericTier> {
    let text = inspect_component_tier(root, "text_encoder")?;
    let unet = inspect_component_tier(root, "unet")?;
    if text != unet {
        return Err(gen_core::Error::Unsupported(
            "kolors: ChatGLM and UNet physical tensor tiers differ".into(),
        ));
    }
    let quant = text.map(|(bits, _)| if bits == 4 { Quant::Q4 } else { Quant::Q8 });
    // `Precision::Bf16` is the contract's native-dense sentinel, not a literal storage dtype.
    // Both the rehost's `bf16` directory and upstream F16 shards use the exact F32 loader/VAE
    // recipe. Source provenance and physical bytes remain in the receipt; upstream never borrows
    // a rehost calibration identity merely because both resolve to this native-dense tier.
    Ok(MemoryNumericTier {
        precision: Precision::Bf16,
        quant,
        component_precision_floors: &[],
    })
}

/// The Candle Kolors memory profile (sc-27307): the evidence-revision/PiD/overlay receipt binding
/// refuses before the shared pipeline and the T2I/one-reference route gate runs inside it, as the
/// hand-rolled gate ordered them. The registry tier stays provider-owned: it is the physical load
/// seal's, which a spec-only tier resolver cannot reproduce.
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::Resolved(registered_tier),
    rejection: gen_core::MemoryRejectionRendering::ValidationError,
    gates: gen_core::MemoryProfileGates {
        before: Some(receipt_gate),
        within: Some(route_gate),
        after: None,
    },
    fingerprint: Some(FINGERPRINTS),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn receipt_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    if context.evidence_revision != REQUEST_EVIDENCE_REVISION {
        return Err(gen_core::Error::Unsupported(format!(
            "kolors: evidence revision {} does not match {}",
            context.evidence_revision, REQUEST_EVIDENCE_REVISION
        )));
    }
    let receipt_has_pid = contract
        .resident_components()
        .iter()
        .any(|component| component.id.starts_with(PID_RECEIPT_PREFIX));
    if context.use_pid != receipt_has_pid {
        return Err(gen_core::Error::Unsupported(
            "kolors: crossed registered PiD receipt".into(),
        ));
    }
    if context.overlay != provider_overlay_identity(contract) {
        return Err(gen_core::Error::Unsupported(
            "kolors: crossed registered ordered-adapter/PiD receipt".into(),
        ));
    }
    Ok(())
}

fn route_gate(
    _contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    match context.mode {
        MemoryMode::TextToImage
            if !context.has_reference && context.geometry.reference_count == 0 =>
        {
            Ok(())
        }
        MemoryMode::Edit | MemoryMode::ImageToImage
            if context.has_reference && context.geometry.reference_count == 1 =>
        {
            Ok(())
        }
        _ => Err(gen_core::Error::Unsupported(
            "kolors: memory evidence is bound only to base T2I or one-reference edit".into(),
        )),
    }
}

pub fn validate_context(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, tier)
}

/// [`validate_context`] as a decision: the shared pipeline's reason is reported once, not
/// re-rendered through a second `unsupported: ` prefix.
pub fn safety_check(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    tier: MemoryNumericTier,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, tier)
}

pub fn validate_bespoke_context(
    contract: &MemoryProviderContract,
    root: &Path,
    context: &MemoryRunContext,
    require_reference: bool,
    require_pid: bool,
) -> gen_core::Result<()> {
    validate_bespoke_context_with_tier(
        contract,
        context,
        physical_tier(root)?,
        require_reference,
        require_pid,
    )
}

/// The bespoke admission with the numeric tier supplied rather than read off disk.
///
/// The loaded providers pass the physically detected tier; the registry's composed pre-load probe
/// passes the tier its [`LoadSpec`] states, because a bespoke composition is assembled from typed
/// path structs the registry never sees.
fn validate_bespoke_context_with_tier(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    tier: MemoryNumericTier,
    require_reference: bool,
    require_pid: bool,
) -> gen_core::Result<()> {
    if context.evidence_revision != REQUEST_EVIDENCE_REVISION {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: evidence revision {} does not match {}",
            contract.provider_id, context.evidence_revision, REQUEST_EVIDENCE_REVISION
        )));
    }
    if context.has_reference != require_reference || context.use_pid != require_pid {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: crossed bespoke reference/PiD receipt",
            contract.provider_id
        )));
    }
    if context.overlay != provider_overlay_identity(contract) {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: crossed exact overlay/adapter receipt",
            contract.provider_id
        )));
    }
    let route_matches = match contract.provider_id.as_str() {
        IP_PROVIDER_ID => {
            context.mode == MemoryMode::Other("character_image".to_owned())
                && context.geometry.reference_count == 1
        }
        // sc-20762 review: the strict-pose route consumes exactly one conditioning image — the
        // rendered OpenPose skeleton `KolorsControl::generate` takes by value and embeds once. The
        // memory key must state that image, so this route is admitted at `reference_count == 1`
        // (never 0, which claimed a conditioning-free render the provider cannot perform). The
        // control branch's own identity travels on `context.overlay`, checked above against the
        // sealed `kolors.control.sha256:` receipt component.
        CONTROL_PROVIDER_ID => {
            (context.mode == MemoryMode::TextToImage
                || matches!(&context.mode, MemoryMode::Other(mode)
                    if mode == "style_variations" || mode == "character_image"))
                && context.geometry.reference_count == 1
        }
        _ => false,
    };
    if !route_matches {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: crossed bespoke mode/reference receipt",
            contract.provider_id
        )));
    }
    candle_gen::request_scope::admit(gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(tier),
        None,
    ))
}

pub fn request_memory(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Option<GenerationMemory> {
    contract.generation_memory(&context.selection)
}

/// Open the shared Candle request lifecycle for one bespoke IP-Adapter / ControlNet run.
///
/// The bespoke routes are driven directly by the worker rather than through the registry, so they
/// previously ran with no [`MemoryRequestScope`] at all: no geometry bind between the admitted
/// memory key and the request actually rendered, no cancellation/error cleanup contract, and no
/// double-finish rejection. Routing them through
/// [`CandleRequestScopeCore`](candle_gen::request_scope::CandleRequestScopeCore) — the same core the
/// registered route and every SDXL bespoke route use — closes all three (sc-20762 review).
///
/// The caller binds the exact request axes here, then finishes the returned scope with the run's
/// [`MemoryRunOutcome`]; `finish` performs the device synchronization the contract's cleanup
/// semantics promise, and `Drop` performs it for an early return.
pub fn bespoke_prepare_execution(
    provider_id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    width: u32,
    height: u32,
    use_pid: bool,
) -> gen_core::Result<MemoryRunHandle<'static>> {
    if contract.provider_id != provider_id {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: admitted contract belongs to {}",
            contract.provider_id
        )));
    }
    if context.geometry.width != width
        || context.geometry.height != height
        || context.geometry.batch != 1
        || context.geometry.frames != 1
        || context.use_pid != use_pid
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: request {width}x{height} pid={use_pid} does not equal the admitted \
             {}x{}x{} frames={} pid={}",
            context.geometry.width,
            context.geometry.height,
            context.geometry.batch,
            context.geometry.frames,
            context.use_pid
        )));
    }
    prepare_route_execution(
        provider_id,
        device,
        contract,
        context,
        MemorySafetyDecision::Accept,
    )?
    .ok_or_else(|| gen_core::Error::Unsupported(format!("{provider_id}: missing execution handle")))
}

pub fn bespoke_request_scope(
    provider_id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    width: u32,
    height: u32,
    use_pid: bool,
) -> gen_core::Result<candle_gen::request_scope::CandleRequestScopeCore> {
    if contract.provider_id != provider_id {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: admitted contract belongs to {}",
            contract.provider_id
        )));
    }
    if context.geometry.width != width
        || context.geometry.height != height
        || context.geometry.batch != 1
        || context.geometry.frames != 1
        || context.use_pid != use_pid
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: request {width}x{height} pid={use_pid} does not equal the admitted \
             {}x{}x{} frames={} pid={}",
            context.geometry.width,
            context.geometry.height,
            context.geometry.batch,
            context.geometry.frames,
            context.use_pid
        )));
    }
    route_request_scope(provider_id, device, contract, context)
}

pub(crate) fn decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |_pid, edge, overlap| {
        Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: bounded decode is Missing; tile {edge}/{overlap} was never admitted"
        )))
    }
}

pub(crate) fn kolors_component_lifetimes() -> gen_core::ComponentLifetimes {
    gen_core::ComponentLifetimes::from_residency_surface(&crate::route_base().structure.residency)
}

fn route_request_scope(
    provider_id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<candle_gen::request_scope::CandleRequestScopeCore> {
    let config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        provider_id,
        device,
        context.geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        1,
        decode_validator(provider_id),
    )?;
    Ok(candle_gen::request_scope::CandleRequestScopeCore::new(
        config,
    ))
}

fn prepare_route_execution(
    provider_id: &'static str,
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    safety: MemorySafetyDecision,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let lifetimes = kolors_component_lifetimes();
    candle_gen::request_scope::prepare_candle_execution(
        safety,
        provider_id,
        device,
        contract,
        context,
        |plan| Ok(plan.with_component_lifetimes(Some(lifetimes))),
    )
}

// -------------------------------------------------------------------------------------------
// Registry seams (sc-20762 review).
//
// The crate previously registered no memory route at all, so a selector could not price Kolors
// before load: the contract existed only on an already-constructed `KolorsGenerator`. These
// functions are the weights-free, CUDA-free half of the same admission the loaded generator runs.
// -------------------------------------------------------------------------------------------

/// The numeric tier a weights-free probe can state without opening a single weight file.
///
/// A packed tier is auto-detected from disk at load (sc-10819), so `LoadSpec::quantize` is only
/// advisory on a real snapshot; with no snapshot present it is the sole tier evidence there is.
fn weights_free_tier(spec: &LoadSpec) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: spec.quantize,
        component_precision_floors: &[],
    }
}

/// The registered route's authoritative load seal, or `None` when the lazy root is absent.
///
/// This mirrors `crate::load` exactly: a present directory is sealed and priced from its real
/// bytes; a missing one is the registry-introspection case the loader also permits.
fn registered_seal(spec: &LoadSpec) -> gen_core::Result<Option<KolorsLoadSeal>> {
    match &spec.weights {
        WeightsSource::Dir(root) if root.exists() => Ok(Some(KolorsLoadSeal::capture_load(
            root,
            &spec.adapters,
            spec.pid.as_ref(),
            spec.load_shape,
        )?)),
        _ => Ok(None),
    }
}

/// Reproduce the loaded generator's contract from a [`LoadSpec`] alone.
pub fn registered_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    match registered_seal(spec)? {
        Some(seal) => Ok(seal.contract().clone()),
        None => crate::route_base().weights_free_memory_contract(spec),
    }
}

/// The exact admission `KolorsGenerator::memory_strategy_safety_check` runs, callable pre-load.
pub fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// The registry tier: the physical load seal's (re-checked unchanged), or the requested bf16 tier
/// for a weights-free contract surface with no snapshot on disk.
fn registered_tier(
    spec: &LoadSpec,
    _contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    match registered_seal(spec)? {
        Some(seal) => {
            seal.ensure_unchanged()?;
            Ok(seal.tier())
        }
        None => Ok(weights_free_tier(spec)),
    }
}

pub fn registered_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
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
        weights_free_tier(spec),
        gen_core::MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: provider_overlay_identity(contract),
        },
    )?;
    // The shared builder stamps its own revision string; Kolors admission is bound to the
    // provider's own, so state it rather than let the fixture be rejected for the wrong reason.
    context.evidence_revision = REQUEST_EVIDENCE_REVISION.to_owned();
    Ok(vec![gen_core::MemoryBehaviorFixture::new(context)])
}

pub fn registered_begin_request(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope>>> {
    gen_core::standard_begin_request(
        &MEMORY_PROFILE,
        crate::MODEL_ID,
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
) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope>>> {
    Ok(Some(Box::new(route_request_scope(
        provider_id,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
    )?)))
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    prepare_route_execution(
        crate::MODEL_ID,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
        registered_safety_check(spec, contract, context),
    )
}

pub(crate) const MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: crate::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        begin_request: registered_begin_request,
    };

pub(crate) const fn memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(spec, contract, context)
        },
    }
}

pub(crate) const fn memory_registration() -> gen_core::MemoryRegistration {
    gen_core::MemoryRegistration {
        provider_id: crate::MODEL_ID,
        contract: registered_contract,
        safety_check: registered_safety_check,
    }
}

/// The declaration-only contract catalog conformance uses when no snapshot is on disk. It carries
/// the same route/strategy declaration as the sealed contract and injects zero asset facts.
#[cfg(test)]
pub fn weights_free_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_base().weights_free_memory_contract(spec)
}

// -------------------------------------------------------------------------------------------
// Composed (generator-less) routes: IP-Adapter-Plus and strict-pose ControlNet.
//
// Both are assembled from typed path structs by the worker rather than resolved through
// `load(id, spec)`, so neither has — or should invent — a generator descriptor.
// `ProviderRegistryBuilder::register_composed_memory_strategy` is the seam gen-core provides for
// exactly that shape (the same one `z_image_control` uses); an ordinary
// `register_memory_strategy` would be rejected by `build` for having no matching generator.
// -------------------------------------------------------------------------------------------

/// The PiD identity the registry can read off a contract, matching `validate_context`'s rule.
fn contract_carries_pid(contract: &MemoryProviderContract) -> bool {
    contract
        .resident_components()
        .iter()
        .any(|component| component.id.starts_with(PID_RECEIPT_PREFIX))
}

fn composed_route_id(contract: &MemoryProviderContract) -> gen_core::Result<&'static str> {
    match contract.provider_id.as_str() {
        IP_PROVIDER_ID => Ok(IP_PROVIDER_ID),
        CONTROL_PROVIDER_ID => Ok(CONTROL_PROVIDER_ID),
        other => Err(gen_core::Error::Unsupported(format!(
            "kolors: {other} is not a bespoke Kolors composition"
        ))),
    }
}

/// The declaration-only pre-load contract for a bespoke composition.
///
/// The sealed contract with real asset facts is minted at load by [`provider_contract_for_ip`] /
/// [`provider_contract_for_control`] from the caller's typed paths — a `LoadSpec` cannot name them —
/// so the registry's answer is the route/strategy declaration with zero asset facts.
///
/// The **architecture** axes are a different matter, and are published here whenever the spec names
/// a materialized snapshot. Both compositions denoise through the same SDXL UNet and decode through
/// the same `AutoencoderKL` as the base route, built from this crate's own structs, so the overlay
/// the caller will hang off them changes no axis this crate's own `architecture_facts` derives.
/// Withholding them because the *asset* facts need typed paths would leave two registered routes
/// publishing a lifecycle-phase formula with no geometry behind it (epic SC-22657, E2).
pub fn ip_composed_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_ip_composed().memory_contract_for_route(spec)
}

pub fn control_composed_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_control_composed().memory_contract_for_route(spec)
}

/// The bespoke admission, callable before any weight file exists. Both routes consume exactly one
/// conditioning image, so `require_reference` is unconditionally true.
pub fn composed_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let result = composed_route_id(contract).and_then(|_| {
        validate_bespoke_context_with_tier(
            contract,
            context,
            weights_free_tier(spec),
            true,
            contract_carries_pid(contract),
        )
    });
    MemorySafetyDecision::from_validation(result)
}

pub fn composed_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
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
    let mode = match composed_route_id(contract)? {
        // The IP route is reached only through the worker's character-image stream; the pose route
        // conditions an otherwise text-to-image render.
        IP_PROVIDER_ID => MemoryMode::Other("character_image".to_owned()),
        _ => MemoryMode::TextToImage,
    };
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        weights_free_tier(spec),
        gen_core::MemoryBehaviorRoute {
            mode,
            // The IP reference image / the rendered pose skeleton.
            reference_count: 1,
            use_pid: contract_carries_pid(contract),
            has_phases: false,
            overlay: provider_overlay_identity(contract),
        },
    )?;
    context.evidence_revision = REQUEST_EVIDENCE_REVISION.to_owned();
    Ok(vec![gen_core::MemoryBehaviorFixture::new(context)])
}

pub fn composed_begin_request(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope>>> {
    let provider_id = composed_route_id(contract)?;
    validate_bespoke_context_with_tier(
        contract,
        context,
        weights_free_tier(spec),
        true,
        contract_carries_pid(contract),
    )?;
    Ok(Some(Box::new(route_request_scope(
        provider_id,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
    )?)))
}

pub(crate) const IP_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: IP_PROVIDER_ID,
        contract: ip_composed_contract,
        safety_check: composed_safety_check,
    };

pub(crate) const CONTROL_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: CONTROL_PROVIDER_ID,
        contract: control_composed_contract,
        safety_check: composed_safety_check,
    };

pub(crate) fn composed_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let provider_id = composed_route_id(contract)?;
    let decision = composed_safety_check(spec, contract, context);
    prepare_route_execution(
        provider_id,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
        decision,
    )
}

pub(crate) const IP_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: IP_PROVIDER_ID,
        valid_fixtures: composed_valid_fixtures,
        begin_request: composed_begin_request,
    };

pub(crate) const CONTROL_MEMORY_BEHAVIOR: gen_core::MemoryBehaviorRegistration =
    gen_core::MemoryBehaviorRegistration {
        provider_id: CONTROL_PROVIDER_ID,
        valid_fixtures: composed_valid_fixtures,
        begin_request: composed_begin_request,
    };

pub(crate) const fn ip_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: IP_PROVIDER_ID,
        valid_fixtures: composed_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            composed_prepare_execution(spec, contract, context)
        },
    }
}

pub(crate) const fn control_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: CONTROL_PROVIDER_ID,
        valid_fixtures: composed_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            composed_prepare_execution(spec, contract, context)
        },
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RequestBinding {
    address: usize,
    geometry: MemoryGeometry,
    memory: Option<GenerationMemory>,
    use_pid: bool,
    prompt: String,
    negative_prompt: Option<String>,
    seed: Option<u64>,
    steps: Option<u32>,
    guidance_bits: Option<u32>,
    sampler: Option<String>,
    scheduler: Option<String>,
    strength_bits: Option<u32>,
}

impl RequestBinding {
    fn from_request(request: &GenerationRequest) -> Self {
        Self {
            address: std::ptr::from_ref(request).addr(),
            geometry: MemoryGeometry {
                width: request.width,
                height: request.height,
                batch: request.count,
                frames: request.frames.unwrap_or(1),
                reference_count: request.memory_reference_count(),
            },
            memory: request.memory,
            use_pid: request.use_pid(),
            prompt: request.prompt.clone(),
            negative_prompt: request.negative_prompt.clone(),
            seed: request.seed,
            steps: request.steps,
            guidance_bits: request.guidance.map(f32::to_bits),
            sampler: request.sampler.as_deref().map(str::to_owned),
            scheduler: request.scheduler.as_deref().map(str::to_owned),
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
    next_token: u64,
    approved_context: Option<MemoryRunContext>,
    active: Option<ActiveAdmission>,
}

#[derive(Clone)]
pub(crate) struct AdmissionRegistry {
    inner: Arc<Mutex<AdmissionState>>,
}

fn same_ladder(lhs: Option<GenerationMemory>, rhs: Option<GenerationMemory>) -> bool {
    let normalize = |m: GenerationMemory| GenerationMemory {
        stage_residency: m.stage_residency,
        tile_vae_decode: m.tile_vae_decode,
        decode_tile_edge: m.decode_tile_edge,
        decode_overlap: m.decode_overlap,
        chunk_attention: m.chunk_attention,
        attention_chunk_size: m.attention_chunk_size,
        stream_transformer_blocks: m.stream_transformer_blocks,
        transformer_window_size: m.transformer_window_size,
        ..GenerationMemory::default()
    };
    lhs.map(normalize) == rhs.map(normalize)
}

impl AdmissionRegistry {
    pub(crate) fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(AdmissionState::default())),
        }
    }

    pub(crate) fn approve(&self, context: &MemoryRunContext) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(
                "kolors: another memory request is active".into(),
            ));
        }
        state.approved_context = Some(context.clone());
        Ok(())
    }

    pub(crate) fn clear_approval(&self) {
        candle_gen::lock_recover(&self.inner).approved_context = None;
    }

    fn begin_inner(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
        require_pre_approved: bool,
    ) -> gen_core::Result<u64> {
        let mut state = candle_gen::lock_recover(&self.inner);
        if state.active.is_some() {
            return Err(gen_core::Error::Unsupported(
                "kolors: another memory request scope is active".into(),
            ));
        }
        match state.approved_context.take() {
            Some(approved) if approved != *context => {
                return Err(gen_core::Error::Unsupported(
                    "kolors: memory context changed after safety approval".into(),
                ));
            }
            None if require_pre_approved => {
                return Err(gen_core::Error::Unsupported(
                    "kolors: memory request skipped safety approval".into(),
                ));
            }
            _ => {}
        }
        state.next_token = state.next_token.wrapping_add(1).max(1);
        let token = state.next_token;
        state.active = Some(ActiveAdmission {
            token,
            context: context.clone(),
            expected_memory: contract.generation_memory(&context.selection),
            binding: None,
            consumed: false,
        });
        Ok(token)
    }

    fn begin(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> gen_core::Result<u64> {
        self.begin_inner(contract, context, true)
    }

    fn begin_execution(
        &self,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> gen_core::Result<u64> {
        self.begin_inner(contract, context, false)
    }

    fn configure(&self, token: u64, request: &GenerationRequest) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        let active = state.active.as_mut().ok_or_else(|| {
            gen_core::Error::Unsupported("kolors: memory request scope is inactive".into())
        })?;
        let binding = RequestBinding::from_request(request);
        if active.token != token
            || active.binding.is_some()
            || active.consumed
            || binding.geometry != active.context.geometry
            || binding.memory != active.expected_memory
            || binding.use_pid != active.context.use_pid
        {
            return Err(gen_core::Error::Unsupported(
                "kolors: stale or changed memory request".into(),
            ));
        }
        active.binding = Some(binding);
        Ok(())
    }

    fn configure_execution(
        &self,
        token: u64,
        execution: &PreparedMemoryExecution,
        request: &GenerationRequest,
    ) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        let active = state.active.as_mut().ok_or_else(|| {
            gen_core::Error::Unsupported("kolors: memory execution guard is inactive".into())
        })?;
        let effective_memory = execution.effective_memory_for(request);
        let mut binding = RequestBinding::from_request(request);
        binding.memory = effective_memory;
        if active.token != token
            || active.consumed
            || binding.geometry != active.context.geometry
            || !same_ladder(effective_memory, active.expected_memory)
            || binding.use_pid != active.context.use_pid
        {
            return Err(gen_core::Error::Unsupported(
                "kolors: stale or changed memory request".into(),
            ));
        }
        active.binding = Some(binding);
        Ok(())
    }

    pub(crate) fn consume_for_generate(&self, request: &GenerationRequest) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        let constrained = request
            .memory
            .is_some_and(|memory| memory != GenerationMemory::default());
        let Some(active) = state.active.as_mut() else {
            return if constrained {
                Err(gen_core::Error::Unsupported(
                    "kolors: constrained request has no active admission".into(),
                ))
            } else {
                Ok(())
            };
        };
        if active.binding.as_ref() != Some(&RequestBinding::from_request(request))
            || active.consumed
        {
            return Err(gen_core::Error::Unsupported(
                "kolors: request changed or admission was already consumed".into(),
            ));
        }
        active.consumed = true;
        Ok(())
    }

    fn finish(&self, token: u64) -> gen_core::Result<()> {
        let mut state = candle_gen::lock_recover(&self.inner);
        if state
            .active
            .as_ref()
            .is_some_and(|active| active.token == token)
        {
            state.active = None;
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(
                "kolors: stale memory token cannot finish".into(),
            ))
        }
    }

    fn abandon(&self, token: u64) {
        let mut state = candle_gen::lock_recover(&self.inner);
        if state
            .active
            .as_ref()
            .is_some_and(|active| active.token == token)
        {
            state.active = None;
        }
    }
}

pub(crate) fn begin_bound_legacy_request(
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    admission: AdmissionRegistry,
) -> gen_core::Result<Box<dyn MemoryRequestScope>> {
    let token = admission.begin(contract, context)?;
    let mut config = candle_gen::request_scope::CandleRequestScopeConfig::new(
        crate::MODEL_ID,
        device.clone(),
        context.geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        1,
        decode_validator(crate::MODEL_ID),
    )?;
    let admission_for_config = admission.clone();
    config.set_post_configure_hook(move |request| admission_for_config.configure(token, request));
    let admission_for_cleanup = admission;
    let core = candle_gen::request_scope::CandleRequestScopeCore::with_outcome_cleanup(
        config,
        move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(device.clone()),
            )
            .map_err(candle_gen::gen_core::Error::from);
            let finish = admission_for_cleanup.finish(token);
            sync.and(finish)
        },
    );
    Ok(Box::new(core))
}

pub(crate) fn prepare_bound_execution(
    device: candle_gen::candle_core::Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    admission: AdmissionRegistry,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let token = admission.begin_execution(contract, context)?;
    let lifetimes = kolors_component_lifetimes();
    let admission_for_apply = admission.clone();
    let admission_for_cleanup = admission;
    let sync_device = device.clone();
    candle_gen::request_scope::prepare_candle_execution_with_cleanup(
        MemorySafetyDecision::Accept,
        crate::MODEL_ID,
        device,
        contract,
        context,
        move |_| {
            let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
            )
            .map_err(candle_gen::gen_core::Error::from);
            admission_for_cleanup.abandon(token);
            sync
        },
        move |plan| {
            Ok(plan
                .with_component_lifetimes(Some(lifetimes))
                .with_on_apply(move |execution, request| {
                    admission_for_apply.configure_execution(token, execution, request)
                }))
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        AdapterSpec, MemoryBudget, MemoryCacheState, MemoryGeometry, MemoryOptimizationAuthority,
        MemorySelection,
    };

    fn packed(bits: u8, group: u32) -> String {
        format!(r#"{{"quantization":{{"bits":{bits},"group_size":{group}}}}}"#)
    }

    #[test]
    fn only_resident_and_staged_are_advertised() {
        let contract = provider_contract();
        for capability in contract.strategies {
            assert_eq!(
                capability.support,
                if matches!(
                    capability.strategy,
                    MemoryStrategy::Resident | MemoryStrategy::StagedResidency
                ) {
                    MemoryStrategySupport::Implemented
                } else {
                    MemoryStrategySupport::Missing
                }
            );
        }
        assert!(contract.lifecycle.synchronized_phase_release);
        assert!(!contract.lifecycle.decode_tiling);
        assert!(!contract.lifecycle.attention_chunking);
        assert!(!contract.lifecycle.transformer_window_materialization);
    }

    #[test]
    fn physical_tier_requires_a_matching_packed_pair() {
        let temp = tempfile::tempdir().unwrap();
        for component in ["text_encoder", "unet"] {
            let dir = temp.path().join(component);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), packed(4, 64)).unwrap();
            write_packed_tensor(&dir.join("model.safetensors"), 4);
        }
        assert_eq!(physical_tier(temp.path()).unwrap().quant, Some(Quant::Q4));

        std::fs::write(temp.path().join("text_encoder/config.json"), packed(8, 64)).unwrap();
        assert!(physical_tier(temp.path()).is_err());
        std::fs::write(temp.path().join("text_encoder/config.json"), packed(4, 32)).unwrap();
        assert!(physical_tier(temp.path()).is_err());
    }

    #[test]
    fn dense_tier_is_not_relabelled_as_requested_quantization() {
        let temp = tempfile::tempdir().unwrap();
        for component in ["text_encoder", "unet"] {
            let dir = temp.path().join(component);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), "{}").unwrap();
            write_tensor(&dir.join("model.safetensors"), "BF16", &[2, 3]);
        }
        let tier = physical_tier(temp.path()).unwrap();
        assert_eq!(tier.precision, Precision::Bf16);
        assert_eq!(tier.quant, None);
    }

    /// The shipped `SceneWorks/kolors-mlx@aadbd49f` layout: the bf16 tier is the upstream Kwai
    /// `model.fp16-*` F16 shards (ChatGLM sharded, UNet single-file), and the packed q4/q8 tiers keep
    /// the word embeddings and norms un-packed in F16. Every tier must resolve (sc-22738).
    #[test]
    fn shipped_f16_storage_resolves_every_tier() {
        let temp = tempfile::tempdir().unwrap();
        let text = temp.path().join("text_encoder");
        let unet = temp.path().join("unet");
        std::fs::create_dir_all(&text).unwrap();
        std::fs::create_dir_all(&unet).unwrap();
        std::fs::write(text.join("config.json"), "{}").unwrap();
        std::fs::write(unet.join("config.json"), "{}").unwrap();
        for (shard, name) in [
            (1, "embedding.word_embeddings.weight"),
            (2, "encoder.layers.0.input_layernorm.weight"),
            (3, "encoder.final_layernorm.weight"),
        ] {
            write_named_tensors(
                &text.join(format!("model.fp16-0000{shard}-of-00003.safetensors")),
                &[(name, "F16", &[2, 3])],
            );
        }
        write_tensor(
            &unet.join("diffusion_pytorch_model.fp16.safetensors"),
            "F16",
            &[2, 3],
        );
        let tier = physical_tier(temp.path()).unwrap();
        assert_eq!(tier.precision, Precision::Bf16);
        assert_eq!(tier.quant, None);

        for (bits, quant) in [(4, Quant::Q4), (8, Quant::Q8)] {
            let temp = tempfile::tempdir().unwrap();
            for component in ["text_encoder", "unet"] {
                let dir = temp.path().join(component);
                std::fs::create_dir_all(&dir).unwrap();
                std::fs::write(dir.join("config.json"), packed(bits, 64)).unwrap();
                let packed_columns = usize::from(bits) * 2;
                write_named_tensors(
                    &dir.join("model.safetensors"),
                    &[
                        ("linear.weight", "U32", &[2, packed_columns as u64]),
                        ("linear.scales", "BF16", &[2, 1]),
                        ("linear.biases", "BF16", &[2, 1]),
                        ("embedding.word_embeddings.weight", "F16", &[4, 2]),
                        ("encoder.final_layernorm.weight", "F16", &[2]),
                    ],
                );
            }
            let tier = physical_tier(temp.path()).unwrap();
            assert_eq!(tier.precision, Precision::Bf16);
            assert_eq!(tier.quant, Some(quant));
        }
    }

    /// Storage the F32 loader would not read unchanged stays refused: an F32 dense component and a
    /// packed tier whose `.scales` are F16 rather than BF16.
    #[test]
    fn dense_f32_and_f16_scales_stay_refused() {
        let temp = tempfile::tempdir().unwrap();
        for component in ["text_encoder", "unet"] {
            let dir = temp.path().join(component);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), "{}").unwrap();
            write_tensor(&dir.join("model.safetensors"), "F32", &[2, 3]);
        }
        assert!(physical_tier(temp.path()).is_err());

        let temp = tempfile::tempdir().unwrap();
        for component in ["text_encoder", "unet"] {
            let dir = temp.path().join(component);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), packed(4, 64)).unwrap();
            write_named_tensors(
                &dir.join("model.safetensors"),
                &[
                    ("linear.weight", "U32", &[2, 8]),
                    ("linear.scales", "F16", &[2, 1]),
                    ("linear.biases", "BF16", &[2, 1]),
                ],
            );
        }
        assert!(physical_tier(temp.path()).is_err());
    }

    fn write_tensor(path: &Path, dtype: &str, shape: &[u64]) {
        write_named_tensors(path, &[("weight", dtype, shape)]);
    }

    fn write_named_tensors(path: &Path, tensors: &[(&str, &str, &[u64])]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut offset = 0_u64;
        let mut header = serde_json::Map::new();
        for (name, dtype, shape) in tensors {
            let width = match *dtype {
                "BF16" | "F16" => 2,
                "F8_E4M3" | "F8_E5M2" => 1,
                _ => 4,
            };
            let bytes = shape.iter().product::<u64>() * width;
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes]
                }),
            );
            offset += bytes;
        }
        let header = serde_json::Value::Object(header).to_string();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + offset as usize, 0);
        std::fs::write(path, bytes).unwrap();
    }

    fn write_packed_tensor(path: &Path, bits: u8) {
        let packed_columns = usize::from(bits) * 2;
        write_named_tensors(
            path,
            &[
                ("linear.weight", "U32", &[2, packed_columns as u64]),
                ("linear.scales", "BF16", &[2, 1]),
                ("linear.biases", "BF16", &[2, 1]),
            ],
        );
    }

    fn canonical_base(temp: &tempfile::TempDir) -> PathBuf {
        canonical_base_tier(temp, "q4")
    }

    /// One canonical Kolors snapshot at an advertised tier (sc-22732).
    ///
    /// The rehost source requires the leaf directory to be spelled exactly `q4`/`q8`/`bf16`,
    /// and `inspect_component_tier` cross-checks the `quantization` marker against the real tensor
    /// headers — so a packed tier writes the packed triple AND the matching marker, and `bf16`
    /// writes dense BF16 tensors under an empty config.
    fn canonical_base_tier(temp: &tempfile::TempDir, tier: &str) -> PathBuf {
        let bits = match tier {
            "bf16" => None,
            "q4" => Some(4_u8),
            "q8" => Some(8_u8),
            other => panic!("unhandled fixture tier {other}"),
        };
        let root = temp
            .path()
            .join("models--SceneWorks--kolors-mlx")
            .join("snapshots")
            .join(KOLORS_REVISION)
            .join(tier);
        write_base_inventory(&root, bits);
        root
    }

    #[test]
    fn sealed_encoded_component_prices_its_operator_and_withholds_rehost_calibration() {
        let temp = tempfile::tempdir().unwrap();
        let root = canonical_base_tier(&temp, "bf16");
        let file = root.join("unet/model.safetensors");
        write_named_tensors(
            &file,
            &[
                ("attention.to_q.weight", "F8_E5M2", &[2, 3]),
                ("attention.to_q.weight_scale", "F32", &[]),
            ],
        );
        let seal = KolorsLoadSeal::capture_load(
            &root,
            &[],
            None,
            gen_core::LoadShape::DeferredMaterialization,
        )
        .unwrap();
        // The unaligned matrix executes in F32. The decoded operand has consumed its source scale.
        assert_eq!(seal.contract().asset_facts.transformer_bytes, 2 * 3 * 4);
        assert!(seal.contract().calibration.is_none());
        write_named_tensors(&file, &[("attention.to_q.weight", "BF16", &[2, 3])]);
        assert!(seal.ensure_unchanged().is_err());
    }

    // Serialized safetensors metadata/zero payload only: these fixtures are never loaded as
    // tensors or passed to a learned module, optimizer, or generator.
    fn write_base_inventory(root: &Path, bits: Option<u8>) {
        for component in ["text_encoder", "unet", "vae"] {
            let path = root.join(component).join("model.safetensors");
            let heavy = component != "vae";
            match bits.filter(|_| heavy) {
                Some(bits) => write_packed_tensor(&path, bits),
                None => write_tensor(&path, "BF16", &[2, 3]),
            }
            let config = match bits.filter(|_| heavy) {
                Some(bits) => format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
                None => "{}".to_owned(),
            };
            std::fs::write(root.join(component).join("config.json"), config).unwrap();
        }
        std::fs::create_dir_all(root.join("tokenizer")).unwrap();
        std::fs::write(root.join("tokenizer/tokenizer.json"), "{}").unwrap();
    }

    fn upstream_base(temp: &tempfile::TempDir) -> PathBuf {
        let root = temp
            .path()
            .join("models--Kwai-Kolors--Kolors-diffusers")
            .join("snapshots")
            .join(KOLORS_DIFFUSERS_REVISION);
        write_base_inventory(&root, None);
        // The actual pinned upstream storage is F16, including its sharded ChatGLM inventory.
        for component in ["text_encoder", "unet", "vae"] {
            write_tensor(
                &root.join(component).join("model.safetensors"),
                "F16",
                &[2, 3],
            );
        }
        root
    }

    #[test]
    fn metadata_upstream_adapter_sample_seal_keeps_source_provenance() {
        let temp = tempfile::tempdir().unwrap();
        let upstream = upstream_base(&temp);
        let shape = gen_core::LoadShape::EagerMaterialization;
        let clean = KolorsLoadSeal::capture_load(&upstream, &[], None, shape).unwrap();
        assert_eq!(clean.tier().quant, None);
        assert!(clean.contract().calibration.is_none());

        let rehost = canonical_base_tier(&temp, "bf16");
        // Identical bytes still belong to distinct immutable source repositories/revisions.
        for component in ["text_encoder", "unet", "vae"] {
            write_tensor(
                &rehost.join(component).join("model.safetensors"),
                "F16",
                &[2, 3],
            );
        }
        let rehost = KolorsLoadSeal::capture_load(&rehost, &[], None, shape).unwrap();
        assert!(rehost.contract().calibration.is_some());
        let physical = |seal: &KolorsLoadSeal| {
            seal.contract()
                .resident_components()
                .iter()
                .find(|component| component.id.starts_with(PHYSICAL_RECEIPT_PREFIX))
                .unwrap()
                .id
                .clone()
        };
        assert_ne!(physical(&clean), physical(&rehost));

        let adapter = temp.path().join("adapter.safetensors");
        write_tensor(&adapter, "F32", &[2, 3]);
        let adapted = KolorsLoadSeal::capture_load(
            &upstream,
            &[AdapterSpec::new(adapter.clone(), 1.0, AdapterKind::Lora)],
            None,
            shape,
        )
        .unwrap();
        assert_eq!(physical(&clean), physical(&adapted));
        assert!(adapted.contract().calibration.is_none());
        assert!(adapted
            .contract()
            .resident_components()
            .iter()
            .any(|component| component.id.starts_with(ADAPTER_RECEIPT_PREFIX)));
        adapted.ensure_unchanged().unwrap();
        std::fs::write(&adapter, b"replaced adapter").unwrap();
        assert!(adapted.ensure_unchanged().is_err());
    }

    #[test]
    fn metadata_base_source_refuses_wrong_revision_or_physical_packing() {
        let temp = tempfile::tempdir().unwrap();
        let upstream = upstream_base(&temp);
        assert_eq!(
            validate_base_source(&upstream).unwrap(),
            BaseSource::Diffusers
        );
        for relative in [
            "models--Kwai-Kolors--Kolors-diffusers/snapshots/main".to_owned(),
            format!("models--Kwai-Kolors--Kolors-diffusers/snapshots/{KOLORS_REVISION}"),
            format!("models--Other--Kolors-diffusers/snapshots/{KOLORS_DIFFUSERS_REVISION}"),
            format!(
                "models--Kwai-Kolors--Kolors-diffusers/snapshots/{KOLORS_DIFFUSERS_REVISION}/bf16"
            ),
        ] {
            let wrong = temp.path().join(relative);
            std::fs::create_dir_all(&wrong).unwrap();
            assert!(validate_base_source(&wrong).is_err(), "{}", wrong.display());
        }
        // A path cannot confer a tier: both headers and config must prove the declared source.
        write_base_inventory(&upstream, Some(4));
        assert!(provider_contract_for_load(
            &upstream,
            &[],
            None,
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());
        let rehost = canonical_base_tier(&temp, "q4");
        write_base_inventory(&rehost, None);
        assert!(provider_contract_for_load(
            &rehost,
            &[],
            None,
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());
    }

    fn canonical_pid(temp: &tempfile::TempDir) -> (PidWeights, PathBuf, PathBuf) {
        let student = temp
            .path()
            .join("models--SceneWorks--pid-sdxl")
            .join("snapshots")
            .join(PID_SDXL_REVISION)
            .join("pid_sdxl_2kto4k.safetensors");
        write_tensor(&student, "BF16", &[2, 2]);
        let gemma = temp
            .path()
            .join("models--SceneWorks--gemma-2-2b-it")
            .join("snapshots")
            .join(PID_GEMMA_REVISION);
        write_tensor(&gemma.join("model.safetensors"), "BF16", &[2, 2]);
        (
            PidWeights {
                checkpoint: WeightsSource::File(student.clone()),
                gemma: WeightsSource::Dir(gemma.clone()),
            },
            student,
            gemma,
        )
    }

    fn context(provider: &str, strategy: MemoryStrategy) -> MemoryRunContext {
        MemoryRunContext {
            low_res_start: None,

            reference_resources: None,
            selection: MemorySelection {
                strategy,
                parameters: Default::default(),
                tier: MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(Quant::Q4),
                    component_precision_floors: &[],
                },
            },
            optimization_authority: if strategy == MemoryStrategy::Resident {
                MemoryOptimizationAuthority::Resident
            } else {
                MemoryOptimizationAuthority::Estimated
            },
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            // Every `context()` consumer below admits against a SEALED contract built from the q4
            // `canonical_base` fixture, so the handshake is that cell's production string.
            calibration_fingerprint: production_calibration_fingerprint(provider, Some(Quant::Q4))
                .unwrap(),
            mode: if provider == IP_PROVIDER_ID {
                MemoryMode::Other("character_image".into())
            } else {
                MemoryMode::TextToImage
            },
            load_shape: gen_core::LoadShape::EagerMaterialization,
            // Both bespoke routes consume exactly one conditioning image (the IP reference / the
            // rendered pose skeleton); only the registered base T2I route has none.
            has_reference: provider != crate::MODEL_ID,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 1024,
                height: 1024,
                batch: 1,
                frames: 1,
                reference_count: u32::from(provider != crate::MODEL_ID),
            },
            overlay: None,
            budget: MemoryBudget {
                total_bytes: u64::MAX,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: REQUEST_EVIDENCE_REVISION.to_owned(),
        }
    }

    /// AC (epic SC-22657, E2): a sealed Kolors load publishes the axes of the SDXL UNet + VAE
    /// configs its loader builds, declines the four a UNet denoiser structurally lacks, and the
    /// weights-free contract surface publishes none.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        // `canonical_base` gives the ChatGLM encoder and the UNet identical tensors, which the
        // shared conformance check reads as one component borrowing another's price. Give the
        // encoder a second shard so every component is priced from its own distinct bytes.
        write_named_tensors(
            &base.join("text_encoder/extra.safetensors"),
            &[
                ("extra.weight", "U32", &[2, 8]),
                ("extra.scales", "BF16", &[2, 1]),
                ("extra.biases", "BF16", &[2, 1]),
            ],
        );
        let spec = LoadSpec::new(WeightsSource::Dir(base));
        let contract = registered_contract(&spec).unwrap();
        let expected = gen_core::MemoryArchitectureFacts {
            // `UNetShape::sdxl()` heads are per stage (5/10/20): no uniform head count exists.
            attention_heads: None,
            // Every stage's `out_channels / attention_head_dim` is 64 (320/5, 640/10, 1280/20).
            head_dim: Some(64),
            // A UNet down/mid/up trunk is not a uniform transformer-block stack.
            transformer_blocks: None,
            // The UNet consumes the latent grid directly; nothing is patchified.
            patch_size: None,
            // `pipeline::sdxl_vae_config().latent_channels`.
            latent_channels: Some(4),
            // `block_out_channels` `[128,256,512,512]` = 4 stages => 3 halvings => x8.
            vae_spatial_scale: Some(8),
            // The SDXL `AutoencoderKL` is an image VAE: no temporal axis exists to declare.
            vae_temporal_scale: None,
            // Kolors runs f32 activations everywhere, so four bytes per element, not two.
            activation_dtype_width: Some(4),
        };
        assert_eq!(contract.architecture_facts, expected);
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The weights-free surface has resolved no snapshot, so no axis is knowable there.
        assert!(provider_contract().architecture_facts.is_empty());
        for id in [crate::MODEL_ID, IP_PROVIDER_ID, CONTROL_PROVIDER_ID] {
            assert!(provider_contract_for(
                id,
                gen_core::LoadShape::EagerMaterialization,
                Some(static_behavior_identity(
                    id,
                    gen_core::LoadShape::EagerMaterialization
                )),
            )
            .architecture_facts
            .is_empty());
        }
        let unresolved = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        assert!(registered_contract(&unresolved)
            .unwrap()
            .architecture_facts
            .is_empty());

        // ...but the two bespoke compositions publish the same axes as the base route once the spec
        // names a materialized snapshot. Both denoise through the same SDXL UNet and decode through
        // the same `AutoencoderKL`, so the overlay changes no axis; only the *asset* facts need the
        // typed paths a `LoadSpec` cannot carry (sc-22661).
        for composed in [ip_composed_contract, control_composed_contract] {
            let contract = composed(&spec).unwrap();
            assert_eq!(
                contract.architecture_facts, expected,
                "{} composed architecture facts",
                contract.provider_id
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            // ...and stay empty on the weights-free surface, where nothing has been resolved.
            assert!(composed(&unresolved).unwrap().architecture_facts.is_empty());
        }
    }

    #[test]
    fn bespoke_receipts_bind_runtime_bytes_route_and_ordered_adapters() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let ip = temp.path().join(IP_CACHE_NAMESPACE).join(IP_REVISION);
        write_tensor(
            &ip.join("ip_adapter_plus_general.safetensors"),
            "BF16",
            &[3, 5],
        );
        write_tensor(&ip.join("image_encoder/model.safetensors"), "BF16", &[7, 2]);
        let adapter_a = temp.path().join("a.safetensors");
        let adapter_b = temp.path().join("b.safetensors");
        write_tensor(&adapter_a, "BF16", &[2, 2]);
        write_tensor(&adapter_b, "BF16", &[3, 2]);
        let adapters = vec![
            AdapterSpec::new(adapter_a.clone(), 0.25, AdapterKind::Lora),
            AdapterSpec::new(adapter_b.clone(), 0.75, AdapterKind::Lokr),
        ];
        let paths = crate::IpAdapterKolorsPaths {
            kolors_base: base.clone(),
            ip_adapter: ip,
            adapters: adapters.clone(),
        };
        let contract = provider_contract_for_ip(&paths).unwrap();
        assert_eq!(contract.provider_id, "candle_kolors_ipadapter");
        assert_eq!(contract.asset_facts.conditioning_bytes, 80);
        assert_eq!(contract.asset_facts.transformer_bytes, 80);
        assert_eq!(contract.asset_facts.decoder_bytes, 24);
        assert!(contract
            .resident_components()
            .iter()
            .any(|component| component.id.starts_with(IP_RECEIPT_PREFIX)));
        let mut staged = context("candle_kolors_ipadapter", MemoryStrategy::StagedResidency);
        staged.overlay = provider_overlay_identity(&contract);
        validate_bespoke_context(&contract, &base, &staged, true, false).unwrap();

        let mut reversed = paths.clone();
        reversed.adapters.reverse();
        let reversed = provider_contract_for_ip(&reversed).unwrap();
        let adapter_id = |contract: &MemoryProviderContract| {
            contract
                .resident_components()
                .iter()
                .find(|component| component.id.starts_with(ADAPTER_RECEIPT_PREFIX))
                .unwrap()
                .id
                .clone()
        };
        assert_ne!(adapter_id(&contract), adapter_id(&reversed));
    }

    #[test]
    fn bespoke_context_refuses_crossed_provider_mode_reference_and_revision() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "BF16", &[4, 4]);
        let paths = crate::KolorsControlPaths {
            kolors_base: base.clone(),
            controlnet: control,
            adapters: vec![],
        };
        let contract = provider_contract_for_control(&paths, None).unwrap();
        let mut crossed = context(CONTROL_PROVIDER_ID, MemoryStrategy::StagedResidency);
        crossed.overlay = provider_overlay_identity(&contract);
        // The IP route's mode with the control route's contract is still crossed.
        crossed.mode = MemoryMode::Other("character_image".into());
        assert!(validate_bespoke_context(&contract, &base, &crossed, true, false).is_ok());
        crossed.mode = MemoryMode::Edit;
        assert!(validate_bespoke_context(&contract, &base, &crossed, true, false).is_err());
        crossed.mode = MemoryMode::TextToImage;
        crossed.evidence_revision = "crossed-family".into();
        assert!(validate_bespoke_context(&contract, &base, &crossed, true, false).is_err());
    }

    /// sc-20762 review (MAJOR 9): the strict-pose route consumes a rendered OpenPose skeleton on
    /// every render, so its memory key must state that conditioning image. It previously demanded
    /// `reference_count == 0` — a key that claimed a conditioning-free render.
    #[test]
    fn control_route_requires_the_pose_conditioning_reference_it_consumes() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "BF16", &[4, 4]);
        let paths = crate::KolorsControlPaths {
            kolors_base: base.clone(),
            controlnet: control,
            adapters: vec![],
        };
        let contract = provider_contract_for_control(&paths, None).unwrap();

        let mut admitted = context(CONTROL_PROVIDER_ID, MemoryStrategy::StagedResidency);
        admitted.overlay = provider_overlay_identity(&contract);
        assert!(admitted.has_reference);
        assert_eq!(admitted.geometry.reference_count, 1);
        validate_bespoke_context(&contract, &base, &admitted, true, false).unwrap();

        // The exact pre-fix shape: no typed reference at all.
        let mut unconditioned = admitted.clone();
        unconditioned.has_reference = false;
        unconditioned.geometry.reference_count = 0;
        assert!(validate_bespoke_context(&contract, &base, &unconditioned, false, false).is_err());

        // A count that does not match the single skeleton is refused in the other direction too.
        let mut doubled = admitted;
        doubled.geometry.reference_count = 2;
        assert!(validate_bespoke_context(&contract, &base, &doubled, true, false).is_err());
    }

    /// sc-20762 review (MINOR): the three Kolors contracts share one physical base but are
    /// independent evidence identities; one shared fingerprint let any of them satisfy another's
    /// calibration check.
    #[test]
    fn each_kolors_route_mints_its_own_calibration_fingerprint() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let ip = temp.path().join(IP_CACHE_NAMESPACE).join(IP_REVISION);
        write_tensor(
            &ip.join("ip_adapter_plus_general.safetensors"),
            "BF16",
            &[3, 5],
        );
        write_tensor(&ip.join("image_encoder/model.safetensors"), "BF16", &[7, 2]);
        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "BF16", &[4, 4]);

        let sealed = [
            provider_contract_for_load(&base, &[], None, gen_core::LoadShape::EagerMaterialization)
                .unwrap(),
            provider_contract_for_ip(&crate::IpAdapterKolorsPaths {
                kolors_base: base.clone(),
                ip_adapter: ip,
                adapters: vec![],
            })
            .unwrap(),
            provider_contract_for_control(
                &crate::KolorsControlPaths {
                    kolors_base: base,
                    controlnet: control,
                    adapters: vec![],
                },
                None,
            )
            .unwrap(),
        ];
        let fingerprints = sealed
            .iter()
            .map(|contract| {
                contract
                    .calibration
                    .as_ref()
                    .expect("every Kolors contract carries a calibration identity")
                    .fingerprint
                    .clone()
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(
            fingerprints.len(),
            3,
            "the three sealed Kolors contracts must not share a calibration fingerprint: {fingerprints:?}"
        );
    }

    /// Every advertised tier of every Kolors route.
    const ROUTE_TIERS: [&str; 3] = ["bf16", "q4", "q8"];

    fn route_ids() -> [&'static str; 3] {
        [crate::MODEL_ID, IP_PROVIDER_ID, CONTROL_PROVIDER_ID]
    }

    /// The IP-Adapter and ControlNet auxiliaries at their pinned immutable cache paths.
    fn composed_auxiliaries(temp: &tempfile::TempDir) -> (PathBuf, PathBuf) {
        let ip = temp.path().join(IP_CACHE_NAMESPACE).join(IP_REVISION);
        write_tensor(
            &ip.join("ip_adapter_plus_general.safetensors"),
            "BF16",
            &[3, 5],
        );
        write_tensor(&ip.join("image_encoder/model.safetensors"), "BF16", &[7, 2]);
        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "BF16", &[4, 4]);
        (ip, control)
    }

    /// The production seam for one route at one base snapshot: exactly what the worker's loader
    /// reaches (`registered_contract` for the registered base id, the typed-path builders for the
    /// two compositions).
    fn sealed_route_contract(
        provider_id: &str,
        base: &Path,
        ip: &Path,
        control: &Path,
        load_shape: gen_core::LoadShape,
    ) -> gen_core::Result<MemoryProviderContract> {
        match provider_id {
            IP_PROVIDER_ID => provider_contract_for_ip(&crate::IpAdapterKolorsPaths {
                kolors_base: base.to_path_buf(),
                ip_adapter: ip.to_path_buf(),
                adapters: vec![],
            }),
            CONTROL_PROVIDER_ID => provider_contract_for_control(
                &crate::KolorsControlPaths {
                    kolors_base: base.to_path_buf(),
                    controlnet: control.to_path_buf(),
                    adapters: vec![],
                },
                None,
            ),
            _ => registered_contract(
                &LoadSpec::new(WeightsSource::Dir(base.to_path_buf())).with_load_shape(load_shape),
            ),
        }
    }

    /// sc-22732 (epic sc-22723, E1 measurable / E4 production loader): every (route, advertised
    /// tier) cell publishes its OWN production calibration identity, so a memory anchor capture has
    /// a fingerprint that names the cell it measured. Before sc-22732 the key was route-only and the
    /// three tiers of a route were one string.
    ///
    /// *Mutations this kills:* dropping `{tier}` from the table (the nine strings collapse to three
    /// and `published.len()` fails); replaying one route's string on another; publishing the
    /// weights-free registry string in production; and restoring the hard-stamped
    /// `LoadShape::EagerMaterialization` in `provider_contract_for` (the base route is exercised
    /// under both shapes).
    #[test]
    fn every_route_and_tier_publishes_its_own_production_identity() {
        let temp = tempfile::tempdir().unwrap();
        let (ip, control) = composed_auxiliaries(&temp);
        let mut published = BTreeSet::new();
        for provider in route_ids() {
            let weights_free =
                static_behavior_identity(provider, gen_core::LoadShape::EagerMaterialization)
                    .fingerprint;
            for tier in ROUTE_TIERS {
                let quant = match tier {
                    "bf16" => None,
                    "q4" => Some(Quant::Q4),
                    _ => Some(Quant::Q8),
                };
                let expected = production_calibration_fingerprint(provider, quant).unwrap();
                assert!(expected.contains(tier), "{provider} {tier}: {expected}");
                assert_ne!(expected, weights_free);
                let base = canonical_base_tier(&temp, tier);
                assert_eq!(physical_tier(&base).unwrap().quant, quant, "{tier}");

                // Only the registered base route is reached through a `LoadSpec`; the two
                // compositions are assembled from typed path structs and materialize eagerly.
                let shapes: &[gen_core::LoadShape] = if provider == crate::MODEL_ID {
                    &[
                        gen_core::LoadShape::EagerMaterialization,
                        gen_core::LoadShape::DeferredMaterialization,
                    ]
                } else {
                    &[gen_core::LoadShape::EagerMaterialization]
                };
                for load_shape in shapes.iter().copied() {
                    let contract =
                        sealed_route_contract(provider, &base, &ip, &control, load_shape).unwrap();
                    let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                        panic!("{provider} {tier} {load_shape:?} publishes no identity")
                    });
                    assert_eq!(identity.fingerprint, expected, "{provider} {tier}");
                    // Kills the hard-stamped eager shape: the identity follows the SPEC.
                    assert_eq!(identity.load_shape, load_shape, "{provider} {tier}");
                    assert_eq!(contract.load_shape, load_shape, "{provider} {tier}");
                    assert!(
                        contract.conformance_errors().is_empty(),
                        "{provider} {tier}: {:?}",
                        contract.conformance_errors()
                    );
                }
                assert!(
                    published.insert(expected.clone()),
                    "{provider} {tier} repeats another cell's identity: {expected}"
                );
            }
        }
        // Nine distinct strings: three routes x three tiers. A route-only key collapses this to 3.
        assert_eq!(published.len(), route_ids().len() * ROUTE_TIERS.len());
    }

    /// sc-22732: the declaration-only surfaces publish the source-owned
    /// [`STATIC_BEHAVIOR_FINGERPRINT`] namespace, distinct from every one of the nine production
    /// strings. Until sc-22732 `provider_contract_for` stamped the production string on every
    /// caller, so a conformance context assembled with no snapshot on disk satisfied a real load's
    /// calibration handshake.
    ///
    /// *Mutation this kills:* handing `production_calibration_identity` to `weights_free_contract`
    /// or `composed_contract_for`.
    #[test]
    fn the_weights_free_surfaces_never_publish_a_production_string() {
        let production = route_ids()
            .into_iter()
            .flat_map(|provider| {
                [None, Some(Quant::Q4), Some(Quant::Q8)]
                    .into_iter()
                    .filter_map(move |quant| production_calibration_fingerprint(provider, quant))
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(production.len(), 9);

        for load_shape in [
            gen_core::LoadShape::EagerMaterialization,
            gen_core::LoadShape::DeferredMaterialization,
        ] {
            let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/kolors".into()))
                .with_load_shape(load_shape);
            let surfaces = [
                ("weights_free", weights_free_contract(&spec).unwrap()),
                ("registered", registered_contract(&spec).unwrap()),
                ("ip_composed", ip_composed_contract(&spec).unwrap()),
                (
                    "control_composed",
                    control_composed_contract(&spec).unwrap(),
                ),
            ];
            for (label, contract) in surfaces {
                let identity = contract
                    .calibration
                    .as_ref()
                    .expect("the declaration surface still carries an identity");
                assert!(
                    identity
                        .fingerprint
                        .starts_with(STATIC_BEHAVIOR_FINGERPRINT),
                    "{label}: {}",
                    identity.fingerprint
                );
                assert!(!production.contains(&identity.fingerprint), "{label}");
                assert_eq!(identity.load_shape, load_shape, "{label}");
                assert_eq!(contract.load_shape, load_shape, "{label}");
                assert!(contract.conformance_errors().is_empty(), "{label}");
            }
        }
        // The bare no-spec entry point is the eager declaration and is equally not production.
        let bare = provider_contract().calibration.unwrap();
        assert!(!production.contains(&bare.fingerprint));
    }

    /// sc-22732: a user LoRA stack or a PiD decode overlay is a resident set no clean anchor
    /// priced, so the sealed contract publishes NO production identity for it — on any route.
    /// (The IP-Adapter / ControlNet auxiliaries are what those routes ARE, and keep their cells.)
    ///
    /// *Mutation this kills:* dropping the `!adapters.is_empty() || pid.is_some()` guard from
    /// `production_calibration_identity` — each load below then borrows the clean q4 cell.
    #[test]
    fn an_adapter_or_pid_load_publishes_no_production_identity() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base_tier(&temp, "q4");
        let (pid, _student, _gemma) = canonical_pid(&temp);
        let adapter = temp
            .path()
            .join("models--SceneWorks--kolors-lora")
            .join("lora.safetensors");
        write_tensor(&adapter, "BF16", &[2, 2]);
        let adapters = [AdapterSpec::new(adapter, 0.75, AdapterKind::Lora)];

        assert!(
            provider_contract_for_load(&base, &[], None, gen_core::LoadShape::EagerMaterialization)
                .unwrap()
                .calibration
                .is_some(),
            "the clean base control must publish one"
        );
        for (label, adapters, pid) in [
            ("adapters", adapters.as_slice(), None),
            ("pid", [].as_slice(), Some(&pid)),
            ("adapters+pid", adapters.as_slice(), Some(&pid)),
        ] {
            let contract = provider_contract_for_load(
                &base,
                adapters,
                pid,
                gen_core::LoadShape::EagerMaterialization,
            )
            .unwrap();
            assert!(
                contract.calibration.is_none(),
                "{label} must publish no production identity"
            );
            assert!(contract.conformance_errors().is_empty(), "{label}");
        }
    }

    /// sc-20762 review (MAJOR 14): the bespoke routes ran with no request scope at all — nothing
    /// bound the admitted geometry to the request rendered, and nothing rejected a second finish.
    #[test]
    fn bespoke_request_scope_binds_geometry_and_owns_the_run_lifecycle() {
        use candle_gen::candle_core::Device;
        use gen_core::MemoryRequestScope as _;

        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "BF16", &[4, 4]);
        let contract = provider_contract_for_control(
            &crate::KolorsControlPaths {
                kolors_base: base,
                controlnet: control,
                adapters: vec![],
            },
            None,
        )
        .unwrap();
        let mut admitted = context(CONTROL_PROVIDER_ID, MemoryStrategy::StagedResidency);
        admitted.overlay = provider_overlay_identity(&contract);

        // A request that does not equal the admitted geometry never opens a scope.
        assert!(bespoke_request_scope(
            CONTROL_PROVIDER_ID,
            Device::Cpu,
            &contract,
            &admitted,
            512,
            1024,
            false
        )
        .is_err());
        // Nor does a crossed provider identity.
        assert!(bespoke_request_scope(
            IP_PROVIDER_ID,
            Device::Cpu,
            &contract,
            &admitted,
            1024,
            1024,
            false
        )
        .is_err());
        // Nor a PiD request against a non-PiD admission.
        assert!(bespoke_request_scope(
            CONTROL_PROVIDER_ID,
            Device::Cpu,
            &contract,
            &admitted,
            1024,
            1024,
            true
        )
        .is_err());

        let mut scope = bespoke_request_scope(
            CONTROL_PROVIDER_ID,
            Device::Cpu,
            &contract,
            &admitted,
            1024,
            1024,
            false,
        )
        .unwrap();
        // Bounded decode is Missing on this route; no tile was ever admitted.
        assert!(scope.configure_decode(512, 64, admitted.geometry).is_err());
        // A canceled run still gets the contract's cleanup, exactly once.
        scope.finish(MemoryRunOutcome::Canceled).unwrap();
        assert!(scope.finish(MemoryRunOutcome::Canceled).is_err());
        assert!(scope.enter_phase(MemoryPhase::Denoise).is_err());

        // The execution handle equivalent enforces the exact same geometry, route, and cleanup.
        assert!(bespoke_prepare_execution(
            CONTROL_PROVIDER_ID,
            Device::Cpu,
            &contract,
            &admitted,
            512,
            1024,
            false,
        )
        .is_err());
        let mut handle = bespoke_prepare_execution(
            CONTROL_PROVIDER_ID,
            Device::Cpu,
            &contract,
            &admitted,
            1024,
            1024,
            false,
        )
        .unwrap();
        {
            let mut observer = handle
                .execution
                .observer()
                .with_decode_validator(decode_validator(CONTROL_PROVIDER_ID));
            assert!(gen_core::PhaseObserver::on_configure_decode(
                &mut observer,
                512,
                64,
                admitted.geometry,
            )
            .is_err());
        }
        handle.finish(MemoryRunOutcome::Canceled).unwrap();
    }

    #[test]
    fn mutable_or_arbitrary_base_source_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let arbitrary = temp.path().join("kolors-main");
        for component in ["text_encoder", "unet", "vae"] {
            write_tensor(
                &arbitrary.join(component).join("model.safetensors"),
                "BF16",
                &[1],
            );
        }
        std::fs::create_dir_all(arbitrary.join("tokenizer")).unwrap();
        std::fs::write(arbitrary.join("tokenizer/tokenizer.json"), "{}").unwrap();
        assert!(provider_contract_for_load(
            &arbitrary,
            &[],
            None,
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());
    }

    #[test]
    fn arbitrary_or_crossed_bespoke_component_source_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let arbitrary = temp.path().join("control-main.safetensors");
        write_tensor(&arbitrary, "BF16", &[4, 4]);
        let arbitrary_paths = crate::KolorsControlPaths {
            kolors_base: base.clone(),
            controlnet: arbitrary,
            adapters: vec![],
        };
        assert!(provider_contract_for_control(&arbitrary_paths, None).is_err());

        let crossed = temp
            .path()
            .join(IP_CACHE_NAMESPACE)
            .join(IP_REVISION)
            .join("control.safetensors");
        write_tensor(&crossed, "BF16", &[4, 4]);
        let crossed_paths = crate::KolorsControlPaths {
            kolors_base: base,
            controlnet: crossed,
            adapters: vec![],
        };
        assert!(provider_contract_for_control(&crossed_paths, None).is_err());
    }

    #[test]
    fn retained_seals_reject_mutation_of_every_lazy_route_component() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let adapter = temp.path().join("adapter.safetensors");
        write_tensor(&adapter, "BF16", &[2, 2]);
        let (pid, student, gemma) = canonical_pid(&temp);
        let adapters = vec![AdapterSpec::new(adapter.clone(), 0.5, AdapterKind::Lora)];

        for path in [
            base.join("tokenizer/tokenizer.json"),
            base.join("text_encoder/model.safetensors"),
            base.join("unet/model.safetensors"),
            base.join("vae/model.safetensors"),
            adapter.clone(),
            student.clone(),
            gemma.join("model.safetensors"),
        ] {
            let seal = KolorsLoadSeal::capture_load(
                &base,
                &adapters,
                Some(&pid),
                gen_core::LoadShape::EagerMaterialization,
            )
            .unwrap();
            let original = std::fs::read(&path).unwrap();
            std::fs::write(&path, b"mutated-after-admission").unwrap();
            assert!(seal.ensure_unchanged().is_err(), "path={}", path.display());
            std::fs::write(path, original).unwrap();
        }

        let ip = temp.path().join(IP_CACHE_NAMESPACE).join(IP_REVISION);
        let ip_file = ip.join("ip_adapter_plus_general.safetensors");
        write_tensor(&ip_file, "BF16", &[3, 5]);
        let ip_encoder = ip.join("image_encoder/model.safetensors");
        write_tensor(&ip_encoder, "BF16", &[7, 2]);
        let ip_paths = crate::IpAdapterKolorsPaths {
            kolors_base: base.clone(),
            ip_adapter: ip,
            adapters: adapters.clone(),
        };
        for path in [ip_file, ip_encoder] {
            let seal = KolorsLoadSeal::capture_ip(&ip_paths).unwrap();
            let original = std::fs::read(&path).unwrap();
            std::fs::write(&path, b"mutated-ip").unwrap();
            assert!(seal.ensure_unchanged().is_err());
            std::fs::write(path, original).unwrap();
        }

        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "BF16", &[4, 4]);
        let control_paths = crate::KolorsControlPaths {
            kolors_base: base,
            controlnet: control.clone(),
            adapters,
        };
        let seal = KolorsLoadSeal::capture_control(&control_paths, Some(&pid)).unwrap();
        std::fs::write(&control, b"mutated-control").unwrap();
        assert!(seal.ensure_unchanged().is_err());
    }

    #[test]
    fn forged_config_and_tensor_headers_are_refused_for_all_compositions() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);

        write_tensor(
            &base.join("text_encoder/model.safetensors"),
            "BF16",
            &[2, 3],
        );
        assert!(physical_tier(&base).is_err());
        write_packed_tensor(&base.join("text_encoder/model.safetensors"), 4);
        write_named_tensors(
            &base.join("unet/model.safetensors"),
            &[
                ("linear.weight", "U32", &[2, 8]),
                ("linear.scales", "BF16", &[2, 1]),
            ],
        );
        assert!(physical_tier(&base).is_err());
        write_packed_tensor(&base.join("unet/model.safetensors"), 4);

        write_tensor(&base.join("vae/model.safetensors"), "U32", &[2, 3]);
        assert!(KolorsLoadSeal::capture_load(
            &base,
            &[],
            None,
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());
        write_tensor(&base.join("vae/model.safetensors"), "BF16", &[2, 3]);

        let adapter = temp.path().join("forged-adapter.safetensors");
        write_tensor(&adapter, "U32", &[2, 2]);
        let adapters = vec![AdapterSpec::new(adapter, 1.0, AdapterKind::Lora)];
        assert!(KolorsLoadSeal::capture_load(
            &base,
            &adapters,
            None,
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());

        let ip = temp.path().join(IP_CACHE_NAMESPACE).join(IP_REVISION);
        write_tensor(
            &ip.join("ip_adapter_plus_general.safetensors"),
            "U32",
            &[3, 5],
        );
        let ip_paths = crate::IpAdapterKolorsPaths {
            kolors_base: base.clone(),
            ip_adapter: ip,
            adapters: vec![],
        };
        assert!(KolorsLoadSeal::capture_ip(&ip_paths).is_err());

        let control = temp
            .path()
            .join(CONTROL_CACHE_NAMESPACE)
            .join(CONTROL_REVISION)
            .join("control.safetensors");
        write_tensor(&control, "U32", &[4, 4]);
        let control_paths = crate::KolorsControlPaths {
            kolors_base: base.clone(),
            controlnet: control,
            adapters: vec![],
        };
        assert!(KolorsLoadSeal::capture_control(&control_paths, None).is_err());

        let (pid, student, _) = canonical_pid(&temp);
        write_tensor(&student, "U32", &[2, 2]);
        assert!(KolorsLoadSeal::capture_load(
            &base,
            &[],
            Some(&pid),
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());

        let arbitrary_student = temp.path().join("pid_sdxl_2kto4k.safetensors");
        write_tensor(&arbitrary_student, "BF16", &[2, 2]);
        let arbitrary_gemma = temp.path().join("gemma-main");
        write_tensor(&arbitrary_gemma.join("model.safetensors"), "BF16", &[2, 2]);
        let arbitrary_pid = PidWeights {
            checkpoint: WeightsSource::File(arbitrary_student),
            gemma: WeightsSource::Dir(arbitrary_gemma),
        };
        assert!(KolorsLoadSeal::capture_load(
            &base,
            &[],
            Some(&arbitrary_pid),
            gen_core::LoadShape::EagerMaterialization
        )
        .is_err());
    }

    #[test]
    fn registered_context_binds_physical_tier_adapters_and_pid() {
        let temp = tempfile::tempdir().unwrap();
        let base = canonical_base(&temp);
        let adapter = temp.path().join("adapter.safetensors");
        write_tensor(&adapter, "BF16", &[2, 2]);
        let (pid, _, _) = canonical_pid(&temp);
        let seal = KolorsLoadSeal::capture_load(
            &base,
            &[AdapterSpec::new(adapter, 0.75, AdapterKind::Lora)],
            Some(&pid),
            gen_core::LoadShape::EagerMaterialization,
        )
        .unwrap();
        let mut admitted = context("kolors", MemoryStrategy::StagedResidency);
        admitted.use_pid = true;
        admitted.overlay = provider_overlay_identity(seal.contract());
        validate_context(seal.contract(), &admitted, seal.tier()).unwrap();

        let mut crossed = admitted.clone();
        crossed.overlay = None;
        assert!(validate_context(seal.contract(), &crossed, seal.tier()).is_err());
        crossed = admitted.clone();
        crossed.use_pid = false;
        assert!(validate_context(seal.contract(), &crossed, seal.tier()).is_err());
        crossed = admitted;
        crossed.selection.tier.quant = Some(Quant::Q8);
        assert!(validate_context(seal.contract(), &crossed, seal.tier()).is_err());
    }

    #[test]
    fn registered_admission_is_once_only_request_exact_and_cleans_up() {
        let contract = provider_contract();
        let mut run = context("kolors", MemoryStrategy::StagedResidency);
        run.selection.tier.quant = None;
        run.overlay = None;
        let admission = AdmissionRegistry::new();
        admission.approve(&run).unwrap();
        let token = admission.begin(&contract, &run).unwrap();
        assert!(admission.approve(&run).is_err());
        let mut request = GenerationRequest {
            prompt: "sealed prompt".into(),
            width: run.geometry.width,
            height: run.geometry.height,
            count: run.geometry.batch,
            memory: contract.generation_memory(&run.selection),
            ..Default::default()
        };
        admission.configure(token, &request).unwrap();
        request.prompt.push_str(" crossed");
        assert!(admission.consume_for_generate(&request).is_err());
        admission.abandon(token);

        admission.approve(&run).unwrap();
        let token = admission.begin(&contract, &run).unwrap();
        request.prompt = "sealed prompt".into();
        admission.configure(token, &request).unwrap();
        admission.consume_for_generate(&request).unwrap();
        assert!(admission.consume_for_generate(&request).is_err());
        admission.finish(token).unwrap();

        admission.approve(&run).unwrap();
        let token = admission.begin(&contract, &run).unwrap();
        admission.abandon(token);
        admission.approve(&run).unwrap();
    }
}

#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    /// sc-27307: every production calibration fingerprint this lane publishes, pinned byte for byte
    /// before the spelling moved into a `MemoryFingerprintTable`.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        for (provider_id, route) in [
            (crate::MODEL_ID, "kolors"),
            (IP_PROVIDER_ID, "ipadapter"),
            (CONTROL_PROVIDER_ID, "control"),
        ] {
            for (quant, tier) in [
                (None, "bf16"),
                (Some(Quant::Q4), "q4"),
                (Some(Quant::Q8), "q8"),
            ] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, quant).as_deref(),
                    Some(
                        format!("kolors-candle-{route}-{tier}-staged-chatglm-unet-f32-vae-v1")
                            .as_str()
                    )
                );
            }
            for quant in [Quant::Nvfp4, Quant::Fp8Rowwise] {
                assert_eq!(
                    production_calibration_fingerprint(provider_id, Some(quant)),
                    None
                );
            }
        }
        assert_eq!(
            production_calibration_fingerprint("kolors_unknown", None),
            None
        );
    }
}
