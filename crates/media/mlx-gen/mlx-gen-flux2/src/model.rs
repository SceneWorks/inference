//! FLUX.2 provider registration + the generation path, shared across the klein and **dev** variants.
//!
//! `load()` assembles the tokenizer, text encoder, MMDiT transformer, and 32-ch VAE from a snapshot
//! directory — klein uses the Qwen3 loaders, dev (sc-2365) the Mistral3 `*_dev` loaders (which load
//! a pre-quantized Q4 snapshot packed, sc-5917); `spec.quantize` (Q4/Q8, sc-2643) then quantizes the
//! dense parts in place (a no-op for already-packed dev weights). `generate()` runs the flow-match
//! denoise loop, then BN-denormalizes + 2×2-unpatchifies + VAE-decodes. Guidance is variant-typed:
//! distilled klein runs CFG-free (1.0 = single forward; a base variant would CFG dual-forward when
//! `guidance > 1`); guidance-distilled **dev** feeds its scale as an embedded scalar into the
//! transformer's guidance embedder (single forward, default ~4.0 over ~28 steps — NOT true-CFG).
//! txt2img (`flux2_klein_9b`, `flux2_dev`) and the single-/multi-reference edit variants share this
//! path.
//!
//! Activations run f32 (matmul(f32, bf16)→f32): dodges the dense 16-bit Metal GEMM bug and is the
//! quality target. Pixel-parity with the fork's bf16 render is therefore not the gate (see the
//! e2e test) — component f32 parity + visual correctness is.

use mlx_gen::array::scalar;
use mlx_gen::conditioning::{
    ReferenceConcatPlacement, ReferenceTokenConcatenator, ReferenceTokenInput,
};
use mlx_gen::exec_policy::{materialize, materialize_all};
use mlx_gen::image::decoded_to_image;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::{
    run_flow_sampler_with_phase_transition_spans, CancelFlag, Error, FlowMatchEuler,
    GenerationOutput, GenerationRequest, Generator, LoadSpec, ModelDescriptor, OffloadPolicy,
    Precision, Progress, Residency, Result, SamplerRun, TimestepConvention, WeightsSource,
};
use mlx_gen_pid::{flow_capture_for_request, resolve_pid_decoder_at_sigma, PidDecoder, PidEngine};
use mlx_rs::ops::{add, concatenate_axis, multiply, pad, subtract};
use mlx_rs::Array;
use std::path::Path;

use crate::caption_upsample;
use crate::chunk::MemoryConfig;
use crate::config::{Flux2Variant, SIZE_MULTIPLE};
use crate::kv_cache::{CfgBranch, Flux2KvCache, Flux2KvCfgCaches};
use crate::pipeline::{
    add_noise_by_interpolation, create_noise, init_time_step, pack_latents, patchify_latents,
    prepare_grid_ids, prepare_text_ids, preprocess_ref_image, schedule_with,
};
use crate::text_encoder::Qwen3TextEncoder;
use crate::transformer::{Flux2ForwardInputs, Flux2Transformer};
use crate::vae::Flux2Vae;
use crate::vision::{Mistral3Projector, PixtralVisionTower};
use crate::{loader, Flux2Config};

/// PiD latent-space tag for the FLUX.2 family (epic 7840, sc-7847): the FLUX.2 `AutoencoderKLFlux2`
/// 32-ch / 2×2-patchified / BatchNorm latent. `flux2`, `flux2-klein-4b`, and `flux2-klein-9b` all
/// resolve to the same student + checkpoint in [`mlx_gen_pid::registry`]; Lens and Ideogram 4 reuse
/// this same space.
pub const PID_BACKBONE: &str = "flux2";

/// Joint DiT sequence length (txt + target + reference tokens) above which the gated activation
/// levers (sc-6266) engage. Sits between a single-reference 1024² edit (~8.7K tokens, fits the 96 GB
/// budget) and a 2-reference one (~12.8K tokens, ~104 GB un-bounded, sc-6124) so only the over-budget
/// multi-reference / high-resolution edits take the bounded-memory path; every shipped path (T2I,
/// single-reference edit, strict pose, LoRA) stays on the byte-identical [`MemoryConfig::OFF`].
const LONG_SEQ_TOKEN_THRESHOLD: usize = 10_000;

/// Per-reference stride on the RoPE time axis (the fork's `prepare_reference_image_conditioning`):
/// reference `i` is tagged at `t = REFERENCE_TIME_STRIDE * (i + 1)` (10, 20, 30, …) so each edit
/// reference occupies its own time band, distinct from the target's `t = 0`. The stride must exceed a
/// single reference's t-extent (1, since each ref is one packed grid at a fixed t) to avoid two refs
/// colliding on the same time index; at the [`MAX_EDIT_REFERENCES`] cap (8) the band tops out at
/// `t = 80`, well inside the RoPE t-axis range. Named so the invariant is explicit rather than a bare
/// `10 + 10*i`.
const REFERENCE_TIME_STRIDE: i32 = 10;

/// F-027: hard cap on the number of edit references a single request may supply. Each reference adds
/// ~4096 joint-DiT tokens (sc-6124 measured ~104 GB peak with 2 UNBOUNDED refs at 1024² → quadratic
/// SDPA + OOM from request input), and the RoPE time band tops out at `REFERENCE_TIME_STRIDE * 8 = 80`
/// (the [`REFERENCE_TIME_STRIDE`] invariant). This constant is the ONLY enforcement of that invariant:
/// `Capabilities::max_count` bounds `req.count` (the output batch size), NOT the reference count, so
/// the shared capability floor never caps references — previously `collect_edit_references` flattened
/// every Reference/MultiReference with no bound. Checked both in `validate_request` (up-front worker
/// rejection) and `collect_edit_references` (the generate path). Request-input OOM is the repo's
/// historical highest-severity class.
const MAX_EDIT_REFERENCES: usize = 8;

/// Sanitize model-generated text for a single-line, machine-parsed log record (the worker consumes
/// the `ENHANCED_PROMPT:` / `ENHANCER_FALLBACK:` prefix): replace every control/whitespace char (incl.
/// embedded newlines that would split the record or forge a second prefix line) with a space, collapse
/// runs, and length-cap to 512 chars. Only the logged copy is touched — never the prompt itself.
fn sanitize_log_text(s: &str) -> String {
    const CAP: usize = 512;
    let collapsed: String = s
        .chars()
        .map(|c| {
            if c.is_control() || c.is_whitespace() {
                ' '
            } else {
                c
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if collapsed.chars().count() > CAP {
        let truncated: String = collapsed.chars().take(CAP).collect();
        format!("{truncated}…")
    } else {
        collapsed
    }
}

/// Walk the request conditioning for reference images (`Reference` + `MultiReference`), flattened in
/// conditioning order then image order (the fork's flat `image_paths`). Shared by the edit and
/// caption-upsample paths; the empty-check is the caller's (edit requires ≥1, upsample's T2I path
/// tolerates none) (F-013/L-dedup).
fn collect_reference_images(req: &GenerationRequest) -> Vec<&mlx_gen::media::Image> {
    let mut refs: Vec<&mlx_gen::media::Image> = Vec::new();
    for c in &req.conditioning {
        match c {
            mlx_gen::Conditioning::Reference { image, .. } => refs.push(image),
            mlx_gen::Conditioning::MultiReference { images } => refs.extend(images.iter()),
            _ => {}
        }
    }
    refs
}

pub fn descriptor_klein_9b() -> ModelDescriptor {
    Flux2Variant::Klein9b.descriptor()
}

pub fn descriptor_klein_9b_edit() -> ModelDescriptor {
    Flux2Variant::Klein9bEdit.descriptor()
}

pub fn descriptor_klein_9b_kv_edit() -> ModelDescriptor {
    Flux2Variant::Klein9bKvEdit.descriptor()
}

pub fn load_klein_9b(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::Klein9b, spec)
}

pub fn load_klein_9b_edit(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::Klein9bEdit, spec)
}

pub fn load_klein_9b_kv_edit(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::Klein9bKvEdit, spec)
}

pub fn descriptor_dev() -> ModelDescriptor {
    Flux2Variant::Dev.descriptor()
}

pub fn descriptor_dev_edit() -> ModelDescriptor {
    Flux2Variant::DevEdit.descriptor()
}

/// FLUX.2-dev txt2img (sc-2365): the guidance-distilled 32B flagship. Loads the dev snapshot
/// (Mistral3 TE + dev DiT, pre-quantized Q4 per sc-5917) and runs the embedded-guidance denoise
/// (single forward, default guidance ~4.0 over ~28 steps — NOT true-CFG).
pub fn load_dev(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::Dev, spec)
}

/// FLUX.2-dev image-conditioned edit (sc-5919): single + multi reference. Loads the same dev
/// snapshot as [`load_dev`] and runs the shared edit conditioning path — reference images are
/// VAE-encoded, packed, and concatenated to the DiT image stream (the klein edit mechanism, faithful
/// to the diffusers `Flux2Pipeline`; the prompt embeds stay text-only). Embedded-guidance denoise.
pub fn load_dev_edit(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    load_variant(Flux2Variant::DevEdit, spec)
}

fn load_variant(variant: Flux2Variant, spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    if matches!(
        variant,
        Flux2Variant::Klein9b | Flux2Variant::Klein9bEdit | Flux2Variant::Klein9bKvEdit
    ) {
        validate_klein_load_axes(spec, variant.id())?;
    }
    // Precision + snapshot-dir guard up front for BOTH policies (fail fast).
    let root = resolve_root(variant, spec)?;
    // Publish the tier the transformer actually realizes. A packed Dev turnkey selected without a
    // request is still Q4/Q8; a dense turnkey with a request is folded at load time.
    let memory_numeric_tier = effective_memory_numeric_tier(variant, spec, root, variant.id())?;
    // F-181: a `Sequential` + `spec.quantize` load over a dense snapshot re-quantizes the whole model
    // on every generate; `Resident` quantizes once. Warn for that combination only.
    if let Some(q) = spec.quantize {
        if matches!(spec.offload_policy, OffloadPolicy::Sequential) {
            mlx_gen::residency::warn_sequential_requantize(variant.id(), q.bits());
        }
    }
    // Verify the Klein artifact inventory ONCE for this load, before the encoder source is
    // selected, and thread it through the memory contract instead of re-walking every component
    // directory per consumer. A pinned turnkey that fails its inventory refuses here.
    let inventory = klein_inventory_for(variant, spec)?;
    // The dev checkpoint has a different tokenizer (Mistral3, not Qwen3) than klein.
    let text_encoder_source = variant.encoder_contract().source_for_load(spec, root)?;
    let tokenizer = if variant.is_dev() {
        loader::load_validated_tokenizer_dev(&text_encoder_source)?
    } else {
        loader::load_validated_tokenizer(&text_encoder_source)?
    };
    Ok(Box::new(Flux2 {
        descriptor: variant.descriptor(),
        variant,
        config: variant.config(),
        memory_strategy: crate::memory_strategy::contract_for_variant_with_inventory(
            variant,
            spec,
            inventory.as_ref(),
        )?,
        memory_numeric_tier: Some(memory_numeric_tier),
        loaded_spec: spec.clone(),
        tokenizer: Some(tokenizer),
        residency: build_residency_with_source(variant, spec, text_encoder_source)?,
    }))
}

/// Precision guard (only the default precision is wired) + snapshot-dir resolution (rejecting a
/// single-file source), shared by [`load_variant`] and [`build_residency`]'s per-phase loaders.
fn resolve_root(variant: Flux2Variant, spec: &LoadSpec) -> Result<&Path> {
    if spec.precision != Precision::Bf16 {
        // The dense path loads at the on-disk dtype and runs f32 activations; an explicit fp32
        // precision override isn't a separate wired mode. Q4/Q8 (sc-2643) go through `spec.quantize`.
        return Err(Error::Msg(format!(
            "{}: only the default precision is wired; drop the precision override (Q4/Q8 = spec.quantize)",
            variant.id()
        )));
    }
    match &spec.weights {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(Error::Msg(format!(
            "{} expects a FLUX.2 snapshot directory (tokenizer/ text_encoder/ \
             transformer/ vae/), not a single .safetensors file",
            variant.id()
        ))),
    }
}

/// The phase-A text components dropped first under `Sequential`: the text encoder (klein Qwen3 / dev
/// Mistral-3) plus — dev-only — the Pixtral vision tower + Mistral3 projector that caption upsampling
/// (sc-6030) runs in the SAME phase (it uses the text encoder's LM head + the vision tower). All parsed
/// from the shared `text_encoder/` shard set; klein has no vision tower / projector (`None`).
pub(crate) struct Flux2TextOwned {
    pub(crate) text_encoder: Qwen3TextEncoder,
    /// FLUX.2-dev caption upsampling (sc-6030): the Pixtral vision tower + Mistral3 projector that
    /// encode reference images for the image-conditioned prompt rewrite. `None` for klein — caption
    /// upsampling is dev-only and gated on `enhance_prompt` — and for the control variant (it does not
    /// caption-upsample).
    pub(crate) vision_tower: Option<PixtralVisionTower>,
    pub(crate) projector: Option<Mistral3Projector>,
}

/// The heavy render-phase components (the MMDiT transformer, the VAE, and the optional PiD decoder) —
/// everything but the text encoder / vision tower. Owned by the `Resident` components or by a
/// `Sequential` generate.
pub(crate) struct Flux2HeavyOwned {
    transformer: Flux2Transformer,
    vae: Flux2Vae,
    /// Optional PiD super-resolving decoder overlay (epic 7840, sc-7847): loaded when the request
    /// carries `LoadSpec::pid` AND this generate uses it (`req.use_pid`). `Some` → decode the packed
    /// BN-normalized latent through the `flux2` PiD student (4× SR) instead of the VAE.
    pid: Option<PidEngine>,
}

/// Load the text encoder (+ dev vision tower + projector) and quantize the encoder — the phase-A
/// components dropped first under `Sequential`. The dev checkpoint parses the ~45 GB `text_encoder/`
/// shard set ONCE (F-112) into the Mistral tower + Pixtral vision tower + projector; klein has neither.
/// Q4/Q8 quantizes the **text encoder** here (the transformer + VAE quant lives in [`load_flux2_heavy`]);
/// the vision tower + projector stay full precision, matching the pre-seam `load` (sc-2604). Factored so
/// the `Resident` and `Sequential` paths build byte-identical encoders.
fn load_flux2_text(
    variant: Flux2Variant,
    text_encoder_source: &mlx_gen::gen_core::ValidatedEncoderSource,
    multimodal_encoder_source: &mlx_gen::gen_core::ValidatedEncoderSource,
    text_encoder_load_time_quant_bits: Option<i32>,
) -> Result<Flux2TextOwned> {
    // Derived from the *validated* source, never from a second read of the on-disk `quantization`
    // block (sc-22727).
    let klein_quant = loader::validated_text_encoder_quant(text_encoder_source);
    text_encoder_source.read_unchanged(|source| {
        let (mut text_encoder, vision_tower, projector) = if variant.is_dev() {
            let (encoder, vision_tower, projector) =
                multimodal_encoder_source.read_unchanged(|multimodal| {
                    loader::load_dev_text_encoder_group_from_sources(source, multimodal)
                })?;
            (encoder, Some(vision_tower), Some(projector))
        } else {
            (
                loader::load_text_encoder_from_source(source, klein_quant)?,
                None,
                None,
            )
        };
        if let Some(bits) = text_encoder_load_time_quant_bits {
            text_encoder.quantize(bits)?;
        }
        Ok(Flux2TextOwned {
            text_encoder,
            vision_tower,
            projector,
        })
    })
}

/// Load the heavy render-phase components — the MMDiT transformer (+ Q4/Q8 + LoRA/LoKr residuals), the
/// VAE (+ Q4/Q8), and the optional PiD overlay — everything but the text encoder. Factored so the
/// `Sequential` path loads these AFTER the encoder is dropped (bounding peak to `max(TE, DiT+VAE)`).
/// Q4/Q8 quantizes the transformer + VAE here — the fork's whole-model `nn.quantize` (group_size 64):
/// the text encoder is quantized in [`load_flux2_text`], and the VAE's quantized surface is just its two
/// mid-block attentions. Quantize-then-adapters order matches the pre-seam `load`; the components are
/// independent of the text encoder (separate weight files, deterministic RNG-free quant), so the
/// `Resident` composition is byte-identical.
fn load_flux2_heavy(
    variant: Flux2Variant,
    spec: &LoadSpec,
    load_pid: bool,
    stream_transformer_blocks: bool,
) -> Result<Flux2HeavyOwned> {
    let root = resolve_root(variant, spec)?;
    let klein_streamable = matches!(
        variant,
        Flux2Variant::Klein9b | Flux2Variant::Klein9bEdit | Flux2Variant::Klein9bKvEdit
    ) && crate::memory_strategy::klein_streamable(spec);
    let dev_streamable = variant.is_dev() && crate::memory_strategy::dev_streamable(spec);
    let stream_blocks = (klein_streamable || dev_streamable) && stream_transformer_blocks;
    // Same predicate that arms the block stream below: a streamed load leaves the block bodies lazy.
    let mut transformer = loader::load_transformer_with(root, &variant.config(), stream_blocks)?;
    let mut vae = loader::load_vae(root)?;
    if dev_streamable && stream_transformer_blocks {
        // Arm and evict the lazy block stack BEFORE runtime quantization so `transformer.quantize`
        // only packs the small resident trunk and records `runtime_quant_bits` for streamed blocks
        // rather than materializing all 56 blocks at load time.
        let quant = crate::loader::read_component_quant(&root.join("transformer"))?;
        transformer = transformer.with_snapshot_block_stream(
            root.join("transformer"),
            variant.config(),
            quant,
        );
        transformer.finalize_block_stream()?;
    }
    if let Some(q) = spec.quantize {
        let bits = q.bits();
        transformer.quantize(bits)?;
        vae.quantize(bits)?;
    }
    // LoRA/LoKr (sc-2646): applied AFTER quantization, as forward-time residuals over the
    // (possibly quantized) transformer — fork-faithful, transformer-only. No-op when empty.
    if !spec.adapters.is_empty() {
        crate::adapters::apply_flux2_adapters(&mut transformer, &spec.adapters)?;
    }
    if klein_streamable {
        let inventory = crate::artifact_inventory::KleinArtifactInventory::verify_for_provider(
            variant.id(),
            spec,
        )?
        .ok_or_else(|| {
            Error::Unsupported(
                "flux2 Klein deferred materialization requires an exact admitted base, re-host, True-V2, or KV artifact inventory"
                    .to_owned(),
            )
        })?;
        // Deferred loading is an available execution shape, not a request to evict blocks.
        // Keep the exact inventory check for every lazy load, including shallow requests.
        if stream_transformer_blocks {
            let quant = crate::loader::read_component_quant(&root.join("transformer"))?;
            transformer = transformer.with_block_stream(inventory, variant.config(), quant);
            transformer.finalize_block_stream()?;
        }
    }
    // PiD decoder overlay (epic 7840, sc-7847): load the `flux2` student + Gemma caption encoder once
    // when the spec carries it AND this generate uses it (`load_pid`, F-177). The student is shared
    // across the whole FLUX.2 family (klein + dev).
    let pid = if load_pid {
        spec.pid
            .as_ref()
            .map(|p| PidEngine::from_spec(p, PID_BACKBONE))
            .transpose()?
    } else {
        None
    };
    Ok(Flux2HeavyOwned {
        transformer,
        vae,
        pid,
    })
}

/// The policy→[`Residency`] dispatch every FLUX.2 variant shares (sc-10840), routed through the single
/// [`Residency::from_policy`] seam. `Resident` eager-loads the text encoder + heavy bundle now (any PiD
/// overlay loaded once, reused); `Sequential` captures the two per-phase loaders and loads nothing now,
/// deferring each to [`Residency::run`]. Both use the same [`load_flux2_text`] / [`load_flux2_heavy`],
/// so the `Resident` composition is byte-identical to the pre-seam one.
#[cfg(test)]
fn build_residency(
    variant: Flux2Variant,
    spec: &LoadSpec,
    language_contract: mlx_gen::gen_core::EncoderContract,
    vision_contract: mlx_gen::gen_core::VisionEncoderContract,
) -> Result<Residency<Flux2TextOwned, Flux2HeavyOwned>> {
    let root = resolve_root(variant, spec)?;
    let text_encoder_source = language_contract.source_for_load(spec, root)?;
    build_residency_with_source_and_multimodal_contracts(
        variant,
        spec,
        text_encoder_source,
        language_contract,
        vision_contract,
    )
}

fn build_residency_with_source(
    variant: Flux2Variant,
    spec: &LoadSpec,
    text_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
) -> Result<Residency<Flux2TextOwned, Flux2HeavyOwned>> {
    build_residency_with_source_and_multimodal_contracts(
        variant,
        spec,
        text_encoder_source,
        crate::config::DEV_ENCODER_CONTRACT,
        crate::config::DEV_VISION_ENCODER_CONTRACT,
    )
}

fn build_residency_with_source_and_multimodal_contracts(
    variant: Flux2Variant,
    spec: &LoadSpec,
    text_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
    multimodal_language_contract: mlx_gen::gen_core::EncoderContract,
    vision_contract: mlx_gen::gen_core::VisionEncoderContract,
) -> Result<Residency<Flux2TextOwned, Flux2HeavyOwned>> {
    let root = resolve_root(variant, spec)?;
    let effective_quant_bits =
        expected_language_quant_bits(variant, spec, root, &text_encoder_source)?;
    let text_encoder_load_time_quant_bits =
        text_encoder_source.load_time_quant_bits(effective_quant_bits, variant.id())?;
    let multimodal_encoder_source = if variant.is_dev() {
        let source = multimodal_language_contract
            .validate_source_against_base(&WeightsSource::Dir(root.join("text_encoder")), root)?;
        source.validate_vision(&vision_contract, &multimodal_language_contract)?;
        source
    } else {
        text_encoder_source.clone()
    };
    build_residency_from_admitted_sources(
        variant,
        spec,
        text_encoder_source,
        multimodal_encoder_source,
        text_encoder_load_time_quant_bits,
    )
}

fn build_residency_from_admitted_sources(
    variant: Flux2Variant,
    spec: &LoadSpec,
    text_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
    multimodal_encoder_source: mlx_gen::gen_core::ValidatedEncoderSource,
    text_encoder_load_time_quant_bits: Option<i32>,
) -> Result<Residency<Flux2TextOwned, Flux2HeavyOwned>> {
    let spec_heavy = spec.clone();
    Residency::request_scoped_from_policy(
        spec.offload_policy,
        move |_streamable| {
            load_flux2_text(
                variant,
                &text_encoder_source,
                &multimodal_encoder_source,
                text_encoder_load_time_quant_bits,
            )
        },
        move |use_pid, streamable| load_flux2_heavy(variant, &spec_heavy, use_pid, streamable),
    )
}

/// Verify the Klein artifact inventory for one load or admission — `None` for Dev, for a
/// [`LoadSpec::text_encoder`] override (which skips artifact verification), and for a Klein
/// source that matches no pinned artifact. A pinned turnkey that fails its inventory is an error,
/// never a fallback to the ordinary path.
///
/// Callers hold the result and thread it through
/// [`crate::memory_strategy::contract_for_variant_with_inventory`] so one load/admission verifies
/// the inventory exactly once instead of re-walking three component directories and re-parsing
/// every shard header per consumer. The text encoder itself always takes
/// [`mlx_gen::gen_core::EncoderContract::source_for_load`]: the inventory admits no encoder the
/// shared contract would refuse (sc-22760).
pub(crate) fn klein_inventory_for(
    variant: Flux2Variant,
    spec: &LoadSpec,
) -> Result<Option<crate::artifact_inventory::KleinArtifactInventory>> {
    if variant.is_dev() || spec.text_encoder.is_some() {
        return Ok(None);
    }
    Ok(crate::artifact_inventory::KleinArtifactInventory::verify_for_provider(variant.id(), spec)?)
}

/// The packed tier the language tower is expected to run at, or `None` for dense.
///
/// Dev applies the effective transformer tier to its language tower, so a dense Mistral tower is
/// folded at load and a pre-packed one must already sit at that tier. Klein admits its Qwen3 tower
/// exactly as stored: a dense encoder stays dense (every pinned turnkey tier, sc-22727/sc-22760),
/// and a packed encoder must sit at the transformer's own tier — a tier is a whole-pipeline
/// contract, so a Q8 encoder on a Q4 transformer is refused rather than silently served above tier.
///
/// # Reachability
///
/// The Klein packed arm (`selected.packed_quant_bits().is_some()`) is **unreachable for every
/// pinned revision**: the SceneWorks re-hosts ship a dense Qwen3 tower at every tier and
/// `KleinArtifactInventory` refuses any text-encoder `quantization` marker (sc-22760), so only an
/// unpinned Klein snapshot or a [`LoadSpec::text_encoder`] override can reach it. Landing a packed
/// Klein tower is **not** a drop-in: SceneWorks `config/tier-integrity.jsonc` declares an
/// unconditional dense text-encoder exception for the klein rows with fixed `costBytesByTier`, so
/// such an artifact and a matching `tier-integrity.jsonc` update must land together or admission
/// will price the tower dense while the load runs it packed.
fn expected_language_quant_bits(
    variant: Flux2Variant,
    spec: &LoadSpec,
    root: &Path,
    selected: &mlx_gen::gen_core::ValidatedEncoderSource,
) -> Result<Option<i32>> {
    if variant.is_dev() || selected.packed_quant_bits().is_some() {
        Ok(effective_base_quant(spec, root, variant.id())?.map(mlx_gen::gen_core::Quant::bits))
    } else {
        Ok(None)
    }
}

pub(crate) fn effective_base_quant(
    spec: &LoadSpec,
    root: &Path,
    provider_id: &str,
) -> Result<Option<mlx_gen::gen_core::Quant>> {
    if let Some(requested) = spec.quantize {
        mlx_gen::quant::needs_load_time_quant(root, "transformer", requested.bits(), provider_id)?;
    }
    match mlx_gen::quant::packed_quant_bits(root, "transformer")? {
        Some(4) => Ok(Some(mlx_gen::gen_core::Quant::Q4)),
        Some(8) => Ok(Some(mlx_gen::gen_core::Quant::Q8)),
        Some(bits) => Err(Error::Unsupported(format!(
            "{provider_id}: transformer declares unsupported packed quantization width {bits}"
        ))),
        None => Ok(spec.quantize),
    }
}

/// Resolve the exact numeric tier a loaded FLUX.2 generator publishes for memory admission.
pub(crate) fn effective_memory_numeric_tier(
    _variant: Flux2Variant,
    spec: &LoadSpec,
    root: &Path,
    provider_id: &str,
) -> Result<mlx_gen::gen_core::MemoryNumericTier> {
    let quant = effective_base_quant(spec, root, provider_id)?;
    Ok(mlx_gen::gen_core::MemoryNumericTier {
        precision: spec.precision,
        quant,
        component_precision_floors: &[],
    })
}

/// Registry-side counterpart of [`effective_memory_numeric_tier`] for Dev-family routes.
pub(crate) fn effective_dev_memory_numeric_tier(
    spec: &LoadSpec,
    provider_id: &str,
) -> Result<mlx_gen::gen_core::MemoryNumericTier> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root.as_path(),
        WeightsSource::File(_) => {
            return Err(Error::Msg(format!(
                "{provider_id} expects a FLUX.2 snapshot directory, not a single .safetensors file"
            )))
        }
    };
    effective_memory_numeric_tier(Flux2Variant::Dev, spec, root, provider_id)
}

/// The FLUX.2 generator (klein + dev, ±edit/kv-edit).
pub struct Flux2 {
    descriptor: ModelDescriptor,
    variant: Flux2Variant,
    config: Flux2Config,
    memory_strategy: Option<mlx_gen::gen_core::MemoryProviderContract>,
    /// Exact load-time tier used by provider-owned route validation. Test-only instances have no
    /// load artifact, so their tier remains unknown.
    memory_numeric_tier: Option<mlx_gen::gen_core::MemoryNumericTier>,
    loaded_spec: LoadSpec,
    /// The (small, always-warm) tokenizer. `None` only for the weightless `new_for_tests` instances;
    /// the production load path always populates it.
    tokenizer: Option<TextTokenizer>,
    /// Component residency: Dev requests can override the [`LoadSpec::offload_policy`] default. `Resident`
    /// (default) holds the text encoder (+ dev vision tower/projector) + DiT + VAE warm; `Sequential`
    /// holds only the per-phase loader closures and re-loads per generation in phase order (encode →
    /// **drop the text encoder** → denoise/decode). Weightless test instances hold loader closures that
    /// error if invoked (the validation tests never `run` the residency). The [`Residency`] seam owns
    /// the eval/drop/clear discipline, the stage-boundary cancel checks, and the error-safe cache flush.
    residency: Residency<Flux2TextOwned, Flux2HeavyOwned>,
}

impl Flux2 {
    /// Construct a weightless instance for validation tests (no tokenizer, loader closures that error).
    /// In-crate tests only: unlike `Flux1::new_for_tests`, no other crate consumes this fixture.
    #[cfg(test)]
    pub fn new_for_tests(variant: Flux2Variant) -> Self {
        let loaded_spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        Self {
            descriptor: variant.descriptor(),
            variant,
            config: variant.config(),
            memory_strategy: match variant {
                Flux2Variant::Dev => {
                    Some(crate::memory_strategy::registered_dev_t2i_contract(&loaded_spec).unwrap())
                }
                Flux2Variant::DevEdit => {
                    Some(crate::memory_strategy::registered_dev_contract(&loaded_spec).unwrap())
                }
                _ => None,
            },
            memory_numeric_tier: None,
            loaded_spec,
            tokenizer: None,
            residency: Residency::sequential(
                || {
                    Err(Error::Msg(
                        "flux2: text encoder not loadable in a test-only instance".into(),
                    ))
                },
                |_use_pid| {
                    Err(Error::Msg(
                        "flux2: heavy bundle not loadable in a test-only instance".into(),
                    ))
                },
            ),
        }
    }

    #[cfg(test)]
    fn new_for_tests_with_spec(variant: Flux2Variant, spec: &LoadSpec) -> Result<Self> {
        let root = resolve_root(variant, spec)?;
        Ok(Self {
            descriptor: variant.descriptor(),
            variant,
            config: variant.config(),
            memory_strategy: crate::memory_strategy::contract_for_variant(variant, spec)?,
            memory_numeric_tier: Some(effective_memory_numeric_tier(
                variant,
                spec,
                root,
                variant.id(),
            )?),
            loaded_spec: spec.clone(),
            tokenizer: None,
            residency: Residency::sequential(
                || {
                    Err(Error::Msg(
                        "flux2: text encoder not loadable in a test-only instance".into(),
                    ))
                },
                |_use_pid| {
                    Err(Error::Msg(
                        "flux2: heavy bundle not loadable in a test-only instance".into(),
                    ))
                },
            ),
        })
    }

    /// Encode a prompt → `(prompt_embeds [1,512,joint], text_ids [1,512,4])`.
    fn encode(
        &self,
        tokenizer: &TextTokenizer,
        te: &Qwen3TextEncoder,
        prompt: &str,
    ) -> Result<(Array, Array)> {
        let tok = tokenizer.tokenize(prompt)?;
        let (input_ids, attention_mask) = mlx_gen::tokenizer::to_arrays(&tok);
        let embeds = te.prompt_embeds(&input_ids, &attention_mask)?;
        let ids = prepare_text_ids(embeds.shape()[1] as usize);
        Ok((embeds, ids))
    }

    /// Edit reference conditioning for **N** images (the fork's `prepare_reference_image_conditioning`):
    /// each image → resize → VAE-encode → crop-to-even → 2×2 patchify → BN-normalize → pack, tagged
    /// with grid ids at `t = 10 + 10·i` (the per-reference time offset), then all refs concatenated
    /// on the sequence axis. Returns `(image_latents [1, Σseq_ref, 128], image_latent_ids
    /// [1, Σseq_ref, 4])`. A single reference (N = 1) reduces to the original `t = 10` path. The
    /// FLUX.2 text encoder is a dense Qwen3 LLM with no vision input, so the prompt embeds are
    /// independent of the references — multi-image conditioning flows ONLY through these tokens.
    fn encode_references(
        &self,
        vae: &Flux2Vae,
        images: &[&mlx_gen::media::Image],
        width: u32,
        height: u32,
        cancel: &CancelFlag,
    ) -> Result<(Array, Array)> {
        let mut packed: Vec<Array> = Vec::with_capacity(images.len());
        let mut ids: Vec<Array> = Vec::with_capacity(images.len());
        for (i, image) in images.iter().enumerate() {
            // F-037: honor a cancel between the (up to 8) per-reference VAE encodes. `eval` on the
            // just-packed latent forces this reference's encode so the next iteration's check observes
            // real progress (no lazy-eval false green).
            if cancel.is_cancelled() {
                return Err(Error::Canceled);
            }
            let pre = preprocess_ref_image(image, width, height)?; // NHWC [1,H,W,3]
            let enc = vae.encode_mean(&pre)?; // NHWC [1,H/8,W/8,32]
            let enc = enc.transpose_axes(&[0, 3, 1, 2])?; // → NCHW for the pipeline helpers
            let enc = crop_to_even(&enc)?;
            let patchified = patchify_latents(&enc)?; // [1,128,h,w]
            let normed = vae.bn_normalize_nchw(&patchified)?;
            let sh = patchified.shape();
            let packed_ref = pack_latents(&normed)?; // [1, seq_ref, 128]
            materialize(&packed_ref)?;
            packed.push(packed_ref);
            ids.push(prepare_grid_ids(
                sh[2] as usize,
                sh[3] as usize,
                REFERENCE_TIME_STRIDE * (i as i32 + 1),
            ));
        }
        let packed_refs: Vec<&Array> = packed.iter().collect();
        let id_refs: Vec<&Array> = ids.iter().collect();
        Ok((
            concatenate_axis(&packed_refs, 1)?,
            concatenate_axis(&id_refs, 1)?,
        ))
    }

    /// Collect the ordered edit reference images from the request: a single `Reference`, a
    /// `MultiReference { images }` (N images, sc-2645), or several `Reference`s — flattened in
    /// conditioning order then image order (the fork passes a flat `image_paths` list). At least
    /// one reference is required (the empty-check is the edit caller's; the upsample T2I path uses the
    /// shared [`collect_reference_images`] walk directly and tolerates none).
    fn collect_edit_references<'a>(
        &self,
        req: &'a GenerationRequest,
    ) -> Result<Vec<&'a mlx_gen::media::Image>> {
        let refs = collect_reference_images(req);
        if refs.is_empty() {
            return Err(Error::Msg(format!(
                "{}: edit requires at least one reference image",
                self.descriptor.id
            )));
        }
        // F-027: cap the reference count — each ref adds ~4096 joint-DiT tokens (quadratic SDPA + a
        // request-input OOM class); see [`MAX_EDIT_REFERENCES`]. Also enforced in `validate_request`
        // so `validate()` rejects up front; this generate-path check covers direct callers.
        if refs.len() > MAX_EDIT_REFERENCES {
            return Err(Error::Msg(format!(
                "{}: edit supports at most {MAX_EDIT_REFERENCES} reference images (got {}); \
                 each adds ~4096 joint-DiT tokens",
                self.descriptor.id,
                refs.len()
            )));
        }
        Ok(refs)
    }

    /// FLUX.2-dev caption upsampling (sc-6030): rewrite the prompt with the Mistral3 multimodal LLM
    /// before encoding (the diffusers `upsample_prompt`), gated on `req.enhance_prompt` — the
    /// LTX-2.3 prompt-enhancement contract field (sc-2845), reused here for the image-aware analog.
    /// Returns the rewritten prompt, or the original `req.prompt` when the gate is off, the variant
    /// isn't dev, or on an ordinary upsampler failure / empty output (reference-faithful fallback,
    /// like `generate_av.py`'s try/except). Cancellation remains typed and never falls through to
    /// diffusion. Logs the LTX `ENHANCED_PROMPT:` / `ENHANCER_FALLBACK:` tokens.
    ///
    /// Runs in the residency seam's phase-A (with the text encoder + vision tower), so it takes them
    /// as arguments rather than reaching a resident field (sc-10840).
    fn maybe_upsample(
        &self,
        tokenizer: &TextTokenizer,
        text: &Flux2TextOwned,
        req: &GenerationRequest,
    ) -> Result<String> {
        if !req.enhance_prompt {
            observe_enhancement_outcome("absent", &req.prompt);
            mlx_gen::image_execution::without_capture(|| {
                req.prompt_enhancement
                    .emit(mlx_gen::gen_core::PromptEnhancementReport::absent(
                        &req.prompt,
                    ))
            });
            return Ok(req.prompt.clone());
        }
        if !self.variant.is_dev() {
            observe_enhancement_outcome("unsupported_variant", &req.prompt);
            mlx_gen::image_execution::without_capture(|| {
                req.prompt_enhancement
                    .emit(mlx_gen::gen_core::PromptEnhancementReport::fallback(
                        &req.prompt,
                        "unsupported_variant",
                    ))
            });
            return Ok(req.prompt.clone());
        }
        match self
            .run_upsample(tokenizer, text, req)
            .map(|output| classify_upsample_output(&req.prompt, output))
        {
            Ok(Ok(p)) => {
                observe_enhancement_outcome("enhanced", &p);
                // The log record is machine-parsed on the `ENHANCED_PROMPT:` prefix; sanitize the
                // model-generated text so an embedded newline can't split the record or forge a
                // second prefix line (the returned `p` itself is unchanged) (L-log-injection).
                eprintln!("ENHANCED_PROMPT:{}", sanitize_log_text(&p));
                mlx_gen::image_execution::without_capture(|| {
                    req.prompt_enhancement.emit(
                        mlx_gen::gen_core::PromptEnhancementReport::enhanced(&req.prompt, &p),
                    )
                });
                Ok(p)
            }
            Ok(Err(reason)) => {
                observe_enhancement_outcome(reason, &req.prompt);
                eprintln!("ENHANCER_FALLBACK:{reason}");
                mlx_gen::image_execution::without_capture(|| {
                    req.prompt_enhancement.emit(
                        mlx_gen::gen_core::PromptEnhancementReport::fallback(&req.prompt, reason),
                    )
                });
                Ok(req.prompt.clone())
            }
            Err(Error::Canceled) => Err(Error::Canceled),
            Err(e) => {
                if req.cancel.is_cancelled() {
                    return Err(Error::Canceled);
                }
                observe_enhancement_outcome("enhancer_error", &req.prompt);
                mlx_gen::image_execution::unavailable(
                    "flux2_prompt_enhancement_failed",
                    "The caption decoder failed and its completed token execution is unavailable",
                    "prompt_enhancement_execution",
                );
                eprintln!("ENHANCER_FALLBACK:{}", sanitize_log_text(&e.to_string()));
                mlx_gen::image_execution::without_capture(|| {
                    req.prompt_enhancement.emit(
                        mlx_gen::gen_core::PromptEnhancementReport::fallback(
                            &req.prompt,
                            "enhancer_error",
                        ),
                    )
                });
                Ok(req.prompt.clone())
            }
        }
    }

    /// Run the dev caption upsampler: the Mistral3 multimodal `generate()` over the prompt plus any
    /// reference images (through the Pixtral tower). Errors surface to
    /// [`maybe_upsample`](Self::maybe_upsample)'s fallback.
    fn run_upsample(
        &self,
        tokenizer: &TextTokenizer,
        text: &Flux2TextOwned,
        req: &GenerationRequest,
    ) -> Result<String> {
        let id = self.descriptor.id;
        let not_loaded = |what: &str| Error::Msg(format!("{id}: {what} is not loaded"));
        let vision = text
            .vision_tower
            .as_ref()
            .ok_or_else(|| not_loaded("vision tower"))?;
        let projector = text
            .projector
            .as_ref()
            .ok_or_else(|| not_loaded("projector"))?;
        let refs = collect_reference_images(req);
        let temperature = req
            .enhance_temperature
            .unwrap_or(caption_upsample::DEFAULT_TEMPERATURE);
        // Clamp the requested decode length to a hard ceiling (F-012): each step is a full ~32B forward
        // over a growing KV cache, so an unclamped `enhance_max_tokens` is an effectively unbounded job.
        let max_new_tokens = caption_upsample::clamp_max_new_tokens(req.enhance_max_tokens);
        let seed = req
            .seed
            .expect("caption enhancement request seed must be resolved");
        caption_upsample::upsample_prompt(
            tokenizer,
            &text.text_encoder,
            vision,
            projector,
            &req.prompt,
            &refs,
            temperature,
            max_new_tokens,
            seed,
            &req.cancel,
        )
    }

    /// Extract the single img2img init image + its strength from the txt2img request. The
    /// per-reference strength wins over `req.strength`. txt2img img2img conditions on exactly one
    /// init image, so more than one `Reference` is an error (multi-reference is the edit variant +
    /// `MultiReference`, sc-2645). Returns `None` for pure txt2img.
    fn resolve_reference<'a>(
        &self,
        req: &'a GenerationRequest,
    ) -> Result<Option<(&'a mlx_gen::media::Image, Option<f32>)>> {
        resolve_img2img_reference(self.descriptor.id, req)
    }

    /// img2img init conditioning: resize → VAE-encode → NCHW → crop-to-even → center-crop/pad to the
    /// target latent grid → 2×2 patchify → BN-normalize → pack. Returns the **clean** packed latents
    /// `[1, lat_h·lat_w, 128]` (seed-independent — blended with the per-seed noise in `generate`).
    /// Mirrors the fork's `_prepare_img2img_latents` (minus the noise blend); same encode chain as
    /// `encode_reference`, plus the `_match_latent_spatial_size` step and the txt2img grid ids.
    fn encode_init_latents(
        &self,
        vae: &Flux2Vae,
        image: &mlx_gen::media::Image,
        width: u32,
        height: u32,
    ) -> Result<Array> {
        let pre = preprocess_ref_image(image, width, height)?; // NHWC [1,H,W,3]
        let enc = vae.encode_mean(&pre)?; // NHWC [1,H/8,W/8,32]
        let enc = enc.transpose_axes(&[0, 3, 1, 2])?; // → NCHW for the pipeline helpers
        let enc = crop_to_even(&enc)?;
        // Target the denoise latent grid: `latent_h·2 × latent_w·2 = H/8 × W/8`. A no-op at the
        // standard multiple-of-16 sizes (encoded H/8 already equals the target).
        let enc = match_latent_spatial_size(&enc, (height / 8) as i32, (width / 8) as i32)?;
        let patchified = patchify_latents(&enc)?; // [1,128,h,w]
        let normed = vae.bn_normalize_nchw(&patchified)?;
        pack_latents(&normed) // [1, lat_h·lat_w, 128]
    }
}

/// Crop a NCHW latent's spatial dims down to even (the fork's `crop_to_even_spatial`), so the 2×2
/// patchify divides cleanly. A no-op at the standard multiple-of-16 sizes.
pub(crate) fn crop_to_even(x: &Array) -> Result<Array> {
    let sh = x.shape();
    let mut x = x.clone();
    if sh[2] % 2 != 0 {
        let idx = Array::from_slice(&(0..sh[2] - 1).collect::<Vec<i32>>(), &[sh[2] - 1]);
        x = x.take_axis(&idx, 2)?;
    }
    if sh[3] % 2 != 0 {
        let idx = Array::from_slice(&(0..sh[3] - 1).collect::<Vec<i32>>(), &[sh[3] - 1]);
        x = x.take_axis(&idx, 3)?;
    }
    Ok(x)
}

/// Center-crop or symmetric-pad a NCHW latent's spatial dims to `(target_h, target_w)` — the fork's
/// `_match_latent_spatial_size`. A no-op at the standard multiple-of-16 sizes (the VAE-encoded H/8
/// already equals the `latent_h·2` target); guards odd / mismatched user images.
pub(crate) fn match_latent_spatial_size(x: &Array, target_h: i32, target_w: i32) -> Result<Array> {
    let mut x = x.clone();
    let (h, w) = (x.shape()[2], x.shape()[3]);
    if h != target_h {
        if h > target_h {
            let off = (h - target_h) / 2;
            let idx = Array::from_slice(&(off..off + target_h).collect::<Vec<i32>>(), &[target_h]);
            x = x.take_axis(&idx, 2)?;
        } else {
            let before = (target_h - h) / 2;
            let after = (target_h - h) - before;
            x = pad(
                &x,
                &[(0, 0), (0, 0), (before, after), (0, 0)][..],
                None,
                None,
            )?;
        }
    }
    if w != target_w {
        if w > target_w {
            let off = (w - target_w) / 2;
            let idx = Array::from_slice(&(off..off + target_w).collect::<Vec<i32>>(), &[target_w]);
            x = x.take_axis(&idx, 3)?;
        } else {
            let before = (target_w - w) / 2;
            let after = (target_w - w) - before;
            x = pad(
                &x,
                &[(0, 0), (0, 0), (0, 0), (before, after)][..],
                None,
                None,
            )?;
        }
    }
    Ok(x)
}

pub(crate) fn resolve_img2img_reference<'a>(
    id: &str,
    req: &'a GenerationRequest,
) -> Result<Option<(&'a mlx_gen::media::Image, Option<f32>)>> {
    let mut reference = None;
    for c in &req.conditioning {
        if let mlx_gen::Conditioning::Reference { image, strength } = c {
            if reference.is_some() || req.source_image.is_some() {
                return Err(Error::Msg(format!(
                    "{id}: multiple reference images are not supported (single img2img init only)"
                )));
            }
            reference = Some((image, strength.or(req.strength)));
        }
    }
    if let Some(image) = &req.source_image {
        reference = Some((image, req.strength));
    }
    Ok(reference)
}

impl Generator for Flux2 {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        validate_request(
            &self.descriptor,
            self.variant.is_edit(),
            self.variant.is_kv(),
            req,
        )?;
        request_transformer_window(self.variant, &self.loaded_spec, req)
            .map(|_| ())
            .map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            self.generate_report_observed(req, on_progress)
        })
    }

    fn generate_planned_with_memory_execution(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&mlx_gen::gen_core::RenderLoadBinding::from_spec(
            &self.loaded_spec,
        ))?;
        let snapshot_root = match &self.loaded_spec.weights {
            WeightsSource::Dir(root) | WeightsSource::File(root) => root.as_path(),
        };
        let (report_res, step_cache) = mlx_gen::step_cache::with_step_cache(req.step_cache, || {
            mlx_gen::sc20686::observe_generation(
                snapshot_root,
                &req.cancel,
                self.descriptor.id,
                || mlx_gen::sc20686::RequestFacts::from_request(req),
                on_progress,
                |on_progress| {
                    self.generate_planned_with_observer(req, plan, execution, observer, on_progress)
                },
            )
        });
        let mut report = report_res?;
        report.step_cache = step_cache;
        Ok(report)
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        self.memory_strategy.as_ref()
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        self.memory_strategy.as_ref().map_or_else(
            || mlx_gen::gen_core::MemorySafetyDecision::Reject {
                reason: format!("{} has no memory-strategy contract", self.descriptor.id),
            },
            |contract| {
                let Some(expected_tier) = self.memory_numeric_tier else {
                    return mlx_gen::gen_core::MemorySafetyDecision::Reject {
                        reason: format!(
                            "{} has no loaded numeric tier for memory admission",
                            self.descriptor.id
                        ),
                    };
                };
                match self.variant {
                    Flux2Variant::Dev => crate::memory_strategy::dev_t2i_safety_check(
                        contract,
                        context,
                        expected_tier,
                    ),
                    Flux2Variant::DevEdit => {
                        crate::memory_strategy::safety_check(contract, context, expected_tier)
                    }
                    Flux2Variant::Klein9b
                    | Flux2Variant::Klein9bEdit
                    | Flux2Variant::Klein9bKvEdit => crate::memory_strategy::klein_safety_check(
                        &self.loaded_spec,
                        contract,
                        context,
                        expected_tier,
                    ),
                }
            },
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        let Some(contract) = self.memory_strategy.as_ref() else {
            return Ok(None);
        };
        if matches!(self.variant, Flux2Variant::Dev | Flux2Variant::DevEdit) {
            let expected_tier = self.memory_numeric_tier.ok_or_else(|| {
                mlx_gen::gen_core::Error::Unsupported(format!(
                    "{} has no loaded numeric tier for memory admission",
                    self.descriptor.id
                ))
            })?;
            return crate::memory_strategy::prepare_dev_execution(contract, context, expected_tier);
        }
        crate::memory_strategy::prepare_klein_execution(&self.loaded_spec, contract, context)
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_execution(req, &plan, None, None, on_progress)
    }

    fn generate_planned_with_execution(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        mlx_gen::image_execution::complete_planned_image_report_with_execution(
            self,
            req,
            plan,
            execution,
            observer,
            on_progress,
            || {
                mlx_gen::image_execution::policy_debug(
                    "Flux2.memory_numeric_tier",
                    &self.memory_numeric_tier,
                );
                mlx_gen::image_execution::policy_debug(
                    "Flux2.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                mlx_gen::image_execution::policy_debug(
                    "Flux2.load_precision_policy",
                    &self.loaded_spec.precision,
                );
                mlx_gen::image_execution::policy_debug(
                    "Flux2.load_quantization_policy",
                    &self.loaded_spec.quantize,
                );
                mlx_gen::image_execution::applied_adapter_controls(
                    "Flux2.applied_adapter_controls",
                    &self.loaded_spec.adapters,
                );
            },
        )
    }
}

impl Flux2 {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        let report = self.generate_report_observed(req, on_progress)?;
        report.output.ok_or_else(|| {
            mlx_gen::gen_core::Error::Msg(format!(
                "{}: generation completed without output",
                self.descriptor.id
            ))
        })
    }

    fn generate_report_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        self.validate(req)?;
        let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
        self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
    }
}

fn request_stages_residency(default: bool, req: &GenerationRequest) -> bool {
    mlx_gen::request_scope::requested_stage_residency(req.memory, default)
}

/// Bind the requested block execution to the admitted load shape before any component work.
fn request_transformer_window(
    variant: Flux2Variant,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> Result<Option<usize>> {
    let window = crate::memory_strategy::transformer_window(req)?;
    if let Some(size) = window {
        let streamable = if variant.is_dev() {
            crate::memory_strategy::dev_streamable(spec)
        } else {
            crate::memory_strategy::klein_streamable(spec)
        };
        if !streamable
            || !request_stages_residency(spec.offload_policy == OffloadPolicy::Sequential, req)
            || size != crate::memory_strategy::TRANSFORMER_WINDOW_SIZE as usize
        {
            return Err(Error::Unsupported(
                "flux2: transformer windows require a streamable load, staged residency, and the supported DiT block window".to_owned(),
            ));
        }
    }
    Ok(window)
}

/// Resolve the classifier-free negative branch for a request.
///
/// All Klein variants share this path (txt2img, edit, and KV edit): an explicit guidance scale above
/// one enables the second forward and must encode the caller's negative prompt verbatim. An unset
/// prompt preserves the historical single-space unconditional condition. Dev uses embedded guidance
/// and therefore never creates this branch.
fn cfg_negative_prompt(
    variant: Flux2Variant,
    guidance: f32,
    req: &GenerationRequest,
) -> Option<&str> {
    if !variant.uses_embedded_guidance() && guidance > 1.0 {
        Some(req.negative_prompt.as_deref().unwrap_or(" "))
    } else {
        None
    }
}

/// Apply [`cfg_negative_prompt`] to the text-encoding seam. This stays generic so the request-to-text
/// handoff (including exact empty/unset semantics) is testable without loading a tokenizer or weights.
fn encode_cfg_negative_with<T, E>(
    variant: Flux2Variant,
    guidance: f32,
    req: &GenerationRequest,
    mut encode: impl FnMut(&str) -> std::result::Result<T, E>,
) -> std::result::Result<Option<T>, E> {
    cfg_negative_prompt(variant, guidance, req)
        .map(&mut encode)
        .transpose()
}

/// Normalize a successful caption-upsample decode into the two honest report states. The model can
/// legally echo its input; that is a fallback, not an enhancement.
fn classify_upsample_output(
    original: &str,
    output: String,
) -> std::result::Result<String, &'static str> {
    if output.trim().is_empty() {
        Err("empty_output")
    } else if output == original {
        Err("unchanged_output")
    } else {
        Ok(output)
    }
}

impl Flux2 {
    /// The rich-`Result` body behind [`Generator::generate_planned_with_memory_execution`]. Kept on the crate's own
    /// [`mlx_gen::Error`] so the `?` operator lifts both `mlx_rs` device exceptions and the family
    /// helpers transparently; the trait wrapper bridges the tail into [`gen_core::Error`] (epic 3720).
    fn generate_planned_with_observer(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<mlx_gen::gen_core::GenerationReport> {
        self.validate(req)?;
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&mlx_gen::gen_core::RenderLoadBinding::from_spec(
            &self.loaded_spec,
        ))?;
        let transformer_window = request_transformer_window(self.variant, &self.loaded_spec, req)?;
        mlx_gen::image_execution::policy_debug("flux2.transformer_window", &transformer_window);
        // Resolve an omitted seed once in the compiled plan, then share it with both the
        // autoregressive caption sampler and diffusion. Calling `default_seed` independently in
        // those phases makes a request irreproducible and lets its provenance name only one of two
        // actual seeds.
        let base_seed = plan.base_seed();
        let mut resolved_req = req.clone();
        resolved_req.seed = Some(base_seed);
        let req = &resolved_req;
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| Error::Msg(format!("{}: model is not loaded", self.descriptor.id)))?;
        // F-037: bail before the pre-denoise conditioning stage (up to 8 reference VAE encodes at
        // 2048², the TE encode, and the img2img init encode — all ahead of the first denoise step).
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let steps = req.steps.unwrap_or(self.variant.default_steps()) as usize;
        let guidance = plan.guidance();
        mlx_gen::image_execution::scalar("flux2.guidance", guidance);
        let lifetimes = crate::memory_strategy::component_lifetimes(self.descriptor.id)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            request_stages_residency(self.residency.is_sequential(), req),
            transformer_window.is_some(),
        )?;
        let mut default_observer = match (observer.is_none(), execution) {
            (true, Some(exec)) => Some(exec.observer()),
            _ => None,
        };
        let active_observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver> = match observer {
            Some(obs) => Some(obs),
            None => default_observer
                .as_mut()
                .map(|obs| obs as &mut dyn mlx_gen::gen_core::PhaseObserver),
        };
        let run =
            mlx_gen::gen_core::RenderRun::with_phase_observer(plan, &req.cancel, active_observer);

        // Request-selected staging (or the Sequential load default) loads the text encoder
        // (+ dev vision tower/projector), runs any caption upsample + the prompt encode, materializes,
        // then DROPS them + `clear_cache()` before the DiT/VAE load below — the peak-bounding win. Under
        // `Resident` it borrows the warm encoder and runs the identical encode/denoise/decode with no
        // eval/clear. The edit reference conditioning that must PERSIST through denoise is VAE-encoded in
        // the heavy phase (after the TE drop), byte-identical to the resident order (a deterministic,
        // TE-independent VAE encode — same hoist argument as the img2img init latents).
        driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            // ── Phase A: (dev) caption upsample → prompt encode (+ base true-CFG negative).
            |text: &Flux2TextOwned| {
                run.begin_conditioning()?;
                self.encode_text_phase(tokenizer, text, req, guidance)
            },
            // Materialize the (TE-dependent) embeds while the encoder is still alive (Sequential only) —
            // MLX is lazy, so an un-evaluated embed keeps the encoder referenced and the drop would free
            // nothing. `text_ids` are host-derived position ids (TE-independent), so evaling the embeds
            // is sufficient.
            |encoded| {
                let Some((prompt_embeds, _text_ids, negative)) = encoded else {
                    return Ok(());
                };
                match negative {
                    Some((neg_embeds, _)) => materialize_all([prompt_embeds, neg_embeds])?,
                    None => materialize(prompt_embeds)?,
                }
                Ok(())
            },
            // ── Phase B: reference/img2img conditioning (VAE) + denoise + decode from the heavy bundle.
            |heavy, encoded, on_progress| {
                self.render_phase(
                    heavy,
                    encoded,
                    &run,
                    Flux2RenderRequest {
                        req,
                        base_seed,
                        steps,
                        guidance,
                        transformer_window,
                    },
                    on_progress,
                )
            },
        )
    }

    /// Phase A: (dev) caption upsample → prompt encode (+ base true-CFG negative).
    fn encode_text_phase(
        &self,
        tokenizer: &TextTokenizer,
        text: &Flux2TextOwned,
        req: &GenerationRequest,
        guidance: f32,
    ) -> Result<Flux2Encoded> {
        // FLUX.2-dev caption upsampling (sc-6030): optionally rewrite the prompt with the Mistral3
        // multimodal LLM (using any reference images) before encoding, gated on `enhance_prompt`. A
        // no-op (returns `req.prompt`) for klein, gate off, or any failure.
        let prompt = self.maybe_upsample(tokenizer, text, req)?;
        if req.cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let (prompt_embeds, text_ids) = self.encode(tokenizer, &text.text_encoder, &prompt)?;
        // Classifier-free dual-forward only for the non-embedded-guidance path at guidance >1; dev
        // routes its scale through the embedded guidance embedder instead, so it never takes a
        // negative pass, and distilled klein runs at guidance 1.0 (also no negative).
        // Active NAG (CFG off) encodes its negative caption in the CFG negative's place.
        let negative = match req.active_nag() {
            Some(nag) => Some(self.encode(tokenizer, &text.text_encoder, &nag.negative_prompt)?),
            None => encode_cfg_negative_with(self.variant, guidance, req, |negative| {
                self.encode(tokenizer, &text.text_encoder, negative)
            })?,
        };
        Ok((prompt_embeds, text_ids, negative))
    }

    /// Phase B: the reference / img2img conditioning (VAE), the per-request forward plan, then
    /// every image's denoise + decode from the heavy bundle.
    fn render_phase(
        &self,
        heavy: &Flux2HeavyOwned,
        (prompt_embeds, text_ids, negative): Flux2Encoded,
        run: &mlx_gen::gen_core::RenderRun<'_, '_>,
        request: Flux2RenderRequest<'_>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<mlx_gen::gen_core::GenerationReport> {
        let req = request.req;
        let vae = &heavy.vae;
        let pag = self
            .descriptor
            .capabilities
            .resolve_pag(self.descriptor.id, req)?;
        mlx_gen::image_execution::policy_debug("flux2.pag", &pag);
        // Active NAG reads the encoded negative caption inside the positive forward; CFG is off.
        let nag = self.descriptor.capabilities.resolve_nag(req)?;
        let (negative, nag_negative) = match (nag, negative) {
            (Some(config), Some(negative)) => (None, Some((negative, config))),
            // Never run an advertised NAG request unguided.
            (Some(_), None) => {
                return Err(Error::Msg(format!(
                    "{}: active NAG requires the encoded negative caption",
                    self.descriptor.id
                )))
            }
            (None, negative) => (negative, None),
        };
        let cond = self.prepare_conditioning(vae, req, run, request.steps)?;
        let mem = self.memory_config(&prompt_embeds, &cond, req);
        mlx_gen::image_execution::policy_debug("flux2.resolved_memory", &mem);
        let render = Flux2Render {
            model: self,
            transformer: &heavy.transformer,
            reference: cond.reference.as_ref(),
            latent_ids: &cond.latent_ids,
            phase0_latent_ids: cond.phase0_latent_ids.as_ref(),
            mem: &mem,
            // dev is guidance-DISTILLED: the scale is an embedded scalar fed into the transformer's
            // guidance embedder (single forward), NOT a true-CFG dual-forward over a negative prompt.
            embedded_guidance: self
                .variant
                .uses_embedded_guidance()
                .then_some(request.guidance),
            req,
            transformer_window: request.transformer_window,
            pag: pag.as_ref(),
            nag: nag_negative
                .as_ref()
                .map(|((embeds, ids), config)| (embeds, ids, *config)),
        };
        self.bind_kv_geometry(&cond);

        // sc-2963 (rollout of sc-2957): run the MMDiT's fusable elementwise glue (adaLN affine,
        // SwiGLU, gated residual, RoPE rotation) through `mx.compile`. Under MLX 0.32 bf16 is exact
        // to eager and f32 stays within the established ULP contract; compile_parity.rs gates the
        // composed forward. Scoped to this render by the RAII guard (F-007): the render thread's
        // prior setting is restored on drop.
        let _compile_glue = crate::transformer::CompileGlueGuard::enable();

        // PiD decode overlay (epic 7840, sc-7847) + `from_ldm` early-stop (sc-8048): when
        // `req.use_pid` is set and the model was loaded with `LoadSpec::pid`, mint a per-generation
        // decoder that super-resolves the packed latent 4× in place of the VAE. Errors if
        // requested-but-not-loaded; `None` (the default) → the byte-exact VAE path. One decoder serves
        // the whole count loop. When `pid_capture_sigma` asks for an early exit, stop the denoise at
        // the achieved-σ step and hand PiD the partially-denoised packed latent (FLUX.2 is
        // `vp_frame=false`, so the schedule σ *is* the degrade σ — flow-match identity); the
        // packed-128ch BN seam below is unchanged. `start_step` is the img2img noise-blend offset (0
        // for txt2img), matching the schedule slice fed to the solver.
        let (capture_sigma, keep) =
            flow_capture_for_request(req, &cond.sched.sigmas, cond.start_step);
        let pid_decoder = resolve_pid_decoder_at_sigma(
            heavy.pid.as_ref(),
            req,
            request.base_seed,
            self.descriptor.id,
            capture_sigma,
        )?;
        run.end_conditioning()?;
        let img_guidance = image_guidance(req, cond.reference.is_some());
        if nag.is_some() && img_guidance.is_some() {
            // The reference true-CFG is a classifier-free pass; NAG runs with CFG off.
            return Err(Error::Unsupported(format!(
                "{}: NAG cannot be combined with image_guidance (reference true-CFG)",
                self.descriptor.id
            )));
        }
        if let Some(scale) = img_guidance {
            mlx_gen::image_execution::scalar("flux2.image_guidance", scale);
        }

        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let denoise_sigmas = &cond.sched.sigmas[cond.start_step..keep];
        let images = run.images_with_denoise_phases(
            on_progress,
            |seed| {
                let noise = create_noise(seed, phase0_w, phase0_h, self.config.in_channels)?;
                // img2img: `(1-σ)·clean + σ·noise` at `σ = sigmas[start_step]`; txt2img: pure noise.
                match &cond.clean_init {
                    Some(clean) => add_noise_by_interpolation(
                        clean,
                        &noise,
                        cond.sched.sigmas[cond.start_step],
                    ),
                    None => Ok(noise),
                }
            },
            |seed, latents, on_progress| {
                // The KV caches live to the end of the image, through its decode, as the inline loop
                // held them.
                let (final_latents, _kv_caches) = render.denoise(
                    run,
                    latents,
                    seed,
                    denoise_sigmas,
                    Flux2Guidance {
                        prompt: (&prompt_embeds, &text_ids),
                        negative: negative.as_ref(),
                        guidance: request.guidance,
                        image_guidance: img_guidance,
                    },
                    (cond.lat_h, cond.lat_w),
                    vae,
                    on_progress,
                )?;
                Ok(final_latents)
            },
            |_seed, final_latents, on_progress| {
                self.decode_image(
                    vae,
                    &final_latents,
                    pid_decoder.as_ref(),
                    (cond.lat_h, cond.lat_w),
                    req,
                    on_progress,
                )
            },
        )?;
        let executed_steps = denoise_sigmas.len().saturating_sub(1) as u32;
        let mut report =
            mlx_gen::gen_core::GenerationReport::from_output(GenerationOutput::Images(images));
        report.pag = pag.map(|p| p.execution_report(executed_steps));
        report.nag = nag.map(|nag| nag.execution_report(executed_steps));
        let slot_config = if self.loaded_spec.adapters.is_empty() {
            "base_dit".to_owned()
        } else {
            format!("base_dit+adapters:{}", self.loaded_spec.adapters.len())
        };
        report.low_res_start = run
            .plan()
            .low_res_start_execution_report("f32", 4, &slot_config)?;
        Ok(report)
    }

    /// The seed-independent conditioning: the edit's reference tokens or the txt2img variant's
    /// img2img init, the schedule and the latent grid.
    fn prepare_conditioning(
        &self,
        vae: &Flux2Vae,
        req: &GenerationRequest,
        run: &mlx_gen::gen_core::RenderRun<'_, '_>,
        steps: usize,
    ) -> Result<Flux2Conditioning> {
        // Edit: build the reference-image conditioning from one `Reference` or one `MultiReference`
        // (sc-2645). The transformer sees the joint sequence `[txt, target, ref0, ref1, …]`; its
        // output keeps the leading `target_seq` image tokens.
        let reference = if self.variant.is_edit() {
            let images = self.collect_edit_references(req)?;
            Some(self.encode_references(vae, &images, req.width, req.height, &req.cancel)?)
        } else {
            None
        };

        // img2img (txt2img variant): a single `Reference` init image seeds the latents via the noise
        // blend at `sigmas[start_step]`, with the denoise loop starting at `start_step` (= the fork's
        // `_prepare_img2img_latents` + `Config.init_time_step`). The edit variant consumes its
        // `Reference` above (token concat), so img2img is txt2img-only.
        let img2img = if self.variant.is_edit() {
            None
        } else {
            self.resolve_reference(req)?
        };
        let start_step = match &img2img {
            Some((_, strength)) => init_time_step(steps, *strength),
            None => 0,
        };

        let sched = schedule_with(steps, req.width, req.height, req.scheduler.as_deref())?;
        let sched =
            mlx_gen::FlowMatchEuler::from_sigmas(mlx_gen::resolve_flow_schedule_with_shift(
                req.scheduler.as_deref(),
                req.scheduler_shift,
                mlx_gen::gen_core::sampling::compute_mu(
                    mlx_gen::gen_core::sampling::image_seq_len(req.width, req.height),
                    steps,
                ),
                steps,
                &sched.sigmas,
            )?)?;
        let lat_h = (req.height / 16) as usize;
        let lat_w = (req.width / 16) as usize;
        let latent_ids = prepare_grid_ids(lat_h, lat_w, 0);
        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let phase0_latent_ids = ((phase0_w, phase0_h) != (req.width, req.height))
            .then(|| prepare_grid_ids((phase0_h / 16) as usize, (phase0_w / 16) as usize, 0));

        // The img2img clean init latents are seed-independent — encode once at phase-0 output dims
        // (§6.13), blend with per-seed noise below. `None` for pure txt2img (or strength ≤ 0, where
        // `start_step == 0`).
        let clean_init = match &img2img {
            Some((image, _)) if start_step > 0 => {
                Some(self.encode_init_latents(vae, image, phase0_w, phase0_h)?)
            }
            _ => None,
        };
        Ok(Flux2Conditioning {
            reference,
            start_step,
            sched,
            lat_h,
            lat_w,
            latent_ids,
            phase0_latent_ids,
            clean_init,
        })
    }

    /// sc-6266: a multi-reference edit concatenates each reference's latent tokens onto the joint
    /// `[txt, target, ref…]` DiT sequence, making the denoise activation-bound — a 2-reference 1024²
    /// edit peaks ~104 GB, over the 96 GB budget (sc-6124). Above the single-reference ceiling,
    /// bound the per-step activation high-water with a per-block evaluation cadence (bit-exact, so
    /// the edit's pixels are unchanged). Shorter sequences (T2I, single-reference edit, pose) stay
    /// on `MemoryConfig::OFF` → the shipped forward is byte-identical. Env-overridable
    /// (`MemoryConfig::from_env`) so a deployment can tune chunking without a recompile.
    ///
    /// sc-18317: the request's typed execution selections are overlaid LAST, so epic 18304's
    /// planner outranks both the sequence-length gate and the environment for the two knobs it
    /// selects — while a request that selects neither leaves this route byte-for-byte as it was.
    /// The values are already domain-admitted by the shared request floor against
    /// `chunk::EXECUTION_SURFACE`, so nothing is re-derived here.
    fn memory_config(
        &self,
        prompt_embeds: &Array,
        cond: &Flux2Conditioning,
        req: &GenerationRequest,
    ) -> MemoryConfig {
        let total_seq = prompt_embeds.shape()[1] as usize
            + cond.lat_h * cond.lat_w
            + cond
                .reference
                .as_ref()
                .map(|(r, _)| r.shape()[1] as usize)
                .unwrap_or(0);
        MemoryConfig::with_request(
            MemoryConfig::from_env(if total_seq > LONG_SEQ_TOKEN_THRESHOLD {
                MemoryConfig::LONG_SEQ
            } else {
                MemoryConfig::OFF
            }),
            req.memory.as_ref(),
        )
    }

    /// SC-20686 Metal lane (no-op unless a campaign is armed): the kv edit caches the reference K/V
    /// of every double AND single layer; the non-kv edit's recomputed reference slice is observed
    /// at the double-stream boundary the Candle lane uses.
    fn bind_kv_geometry(&self, cond: &Flux2Conditioning) {
        let Some((reference, _)) = &cond.reference else {
            return;
        };
        if !mlx_gen::sc20686::active() {
            return;
        }
        mlx_gen::sc20686::bind_geometry(
            mlx_gen::sc20686::KvGeometry {
                layers: if self.variant.is_kv() {
                    (self.config.num_double_layers + self.config.num_single_layers) as u32
                } else {
                    self.config.num_double_layers as u32
                },
                heads: self.config.num_heads as u32,
                head_dimension: self.config.head_dim as u32,
                sq: (cond.lat_h * cond.lat_w) as u64,
                skv: reference.shape()[1] as u64,
            },
            None,
            "joint-unmasked",
            "flux2-4-axis",
        );
    }

    /// Decode one image's final packed latent (after returning the denoise's freed transients to
    /// the OS): through the PiD student when one was minted, else the native VAE (tiled when the
    /// request's decode rung asks).
    fn decode_image(
        &self,
        vae: &Flux2Vae,
        final_latents: &Array,
        pid_decoder: Option<&PidDecoder>,
        (lat_h, lat_w): (usize, usize),
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<mlx_gen::media::Image> {
        // SC-20686: return the denoise's freed transients (a KV edit's reference-K/V build is ~26
        // GiB at 768x512 with two references) to the OS before the VAE decode, so the decode's
        // working set does not stack on the pooled denoise (D run 37041026188: 58.1 GiB at decode,
        // 50.2 GiB during denoise).
        materialize(final_latents)?;
        mlx_gen::memory_probe::clear_cache();
        on_progress(Progress::Decoding);
        let packed = final_latents.reshape(&[
            1,
            lat_h as i32,
            lat_w as i32,
            self.config.in_channels as i32,
        ])?;
        let nchw = match pid_decoder {
            // PiD: `packed` (NHWC [1,h,w,128]) is already the BN-normalized packed latent the
            // student trained on — the exact tensor `decode_packed_latents` BN-de-normalizes
            // (sc-7847). Hand it over as NCHW [1,128,h,w]; the student returns [1,3,4H,4W].
            Some(d) => {
                mlx_gen::ensure_decoder_layout(self.descriptor.denoiser_output_latent_space, d)?;
                d.decode(&packed.transpose_axes(&[0, 3, 1, 2])?)?
            }
            // Native VAE: BN-de-normalize + 2×2-unpatchify + decode → NHWC [1,H,W,3] → NCHW.
            None => match crate::memory_strategy::decode_tiling(req)? {
                Some(tiling) => vae
                    .decode_packed_latents_tiled(&packed, &tiling, Some(&req.cancel))?
                    .transpose_axes(&[0, 3, 1, 2])?,
                None => vae
                    .decode_packed_latents(&packed)?
                    .transpose_axes(&[0, 3, 1, 2])?,
            },
        };
        decoded_to_image(&nchw)
    }
}

/// The text phase's output: the prompt embeds + ids and the true-CFG negative's.
type Flux2Encoded = (Array, Array, Option<(Array, Array)>);

/// The request knobs the render phase reads, resolved once before the residency lifecycle.
#[derive(Clone, Copy)]
struct Flux2RenderRequest<'r> {
    req: &'r GenerationRequest,
    base_seed: u64,
    steps: usize,
    guidance: f32,
    transformer_window: Option<usize>,
}

/// The render phase's seed-independent conditioning.
struct Flux2Conditioning {
    /// The edit's reference latent tokens + ids; `None` off the edit variants.
    reference: Option<(Array, Array)>,
    /// The img2img noise-blend offset into the schedule (0 for txt2img).
    start_step: usize,
    sched: FlowMatchEuler,
    lat_h: usize,
    lat_w: usize,
    latent_ids: Array,
    phase0_latent_ids: Option<Array>,
    /// The img2img clean init latents; `None` for txt2img (or strength ≤ 0).
    clean_init: Option<Array>,
}

/// One denoise's guidance inputs.
#[derive(Clone, Copy)]
struct Flux2Guidance<'a> {
    prompt: (&'a Array, &'a Array),
    negative: Option<&'a (Array, Array)>,
    guidance: f32,
    image_guidance: Option<f32>,
}

/// Image-guidance CFG on the reference condition (sc-8273/sc-8278): the identity-strength lever,
/// off by default so the shipped render is byte-identical. On the klein/dev EDIT path identity rides
/// ENTIRELY on the concatenated reference tokens; a strong prompt drowns them (sc-8234). With
/// `s > 1` the denoise extrapolates the with-reference velocity against the reference-dropped
/// (image-unconditional) velocity: `v = v_img0 + s·(v_ref − v_img0)`, reusing the
/// `include_ref=false` forward (non-kv path). `req.image_guidance` wins; `FLUX2_IMG_GUIDANCE` is a
/// debug fallback only (F-087). Scoped to the non-kv edit path; the kv variant rejects
/// `image_guidance` in `validate_impl`. The env debug override skips `validate_request`, so a
/// non-finite value is filtered here (F-036).
fn image_guidance(req: &GenerationRequest, has_reference: bool) -> Option<f32> {
    let img_guidance_debug = std::env::var("FLUX2_IMG_GUIDANCE")
        .ok()
        .and_then(|s| s.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite());
    let selected = req
        .image_guidance
        .or(img_guidance_debug)
        .filter(|s| *s > 1.0 && has_reference);
    if req.image_guidance.is_none() {
        if let Some(value) = selected {
            mlx_gen::gen_core::report_env_override("FLUX2_IMG_GUIDANCE", value);
        }
    }
    selected
}

/// The per-request transformer forward over the joint `[txt, target, ref…]` sequence.
struct Flux2Render<'a> {
    model: &'a Flux2,
    transformer: &'a Flux2Transformer,
    reference: Option<&'a (Array, Array)>,
    latent_ids: &'a Array,
    phase0_latent_ids: Option<&'a Array>,
    mem: &'a MemoryConfig,
    embedded_guidance: Option<f32>,
    req: &'a GenerationRequest,
    transformer_window: Option<usize>,
    pag: Option<&'a mlx_gen::gen_core::PagResolved>,
    /// Active NAG: the negative caption's embeds + ids and settings, read by every forward (NAG
    /// runs without CFG or PAG; on the KV-cache edit the cached reference keys are context of both
    /// branches).
    nag: Option<(&'a Array, &'a Array, &'a mlx_gen::gen_core::NagConfig)>,
}

impl Flux2Render<'_> {
    /// For an edit, the transformer's image input/ids are `[target, ref]` (or `[target]` only on a
    /// cached KV step); its output keeps the image stream, of which we take the leading
    /// `target_seq` tokens. txt2img has no ref, so the concat + slice are no-ops.
    /// `include_ref=false` drops the reference tokens (the 9b-kv cached step); `cache` threads the
    /// per-seed KV cache through the transformer.
    #[allow(clippy::too_many_arguments)]
    fn forward(
        &self,
        latents: &Array,
        embeds: &Array,
        ids: &Array,
        ts: f32,
        include_ref: bool,
        cache: Option<&Flux2KvCache>,
        pag_layers: Option<&[u32]>,
    ) -> Result<Array> {
        let target_seq = latents.shape()[1];
        let active_latent_ids = self
            .phase0_latent_ids
            .filter(|ids| ids.shape()[1] == target_seq)
            .unwrap_or(self.latent_ids);
        let _sc20686 = mlx_gen::sc20686::reference_forward(
            include_ref && cache.is_none() && self.reference.is_some(),
        );
        let (hidden, ref_plan, img_ids) = match (self.reference, include_ref) {
            (Some((ref_lat, ref_ids)), true) => {
                let (joint_hidden, plan) = ReferenceTokenConcatenator::concat_tokens(
                    latents,
                    &[ReferenceTokenInput::own_geometry(
                        "flux2_ref",
                        ref_lat,
                        [10, 0, 0, 0],
                    )],
                    ReferenceConcatPlacement::Suffix,
                )?;
                let joint_ids = concatenate_axis(&[active_latent_ids, ref_ids], 1)?;
                (joint_hidden, Some(plan), joint_ids)
            }
            _ => (latents.clone(), None, active_latent_ids.clone()),
        };
        let out = self.transformer.forward_with_mem_pag(
            &Flux2ForwardInputs {
                hidden_states: &hidden,
                encoder_hidden_states: embeds,
                img_ids: &img_ids,
                txt_ids: ids,
                timestep: ts,
                guidance: self.embedded_guidance,
            },
            cache,
            self.mem,
            crate::memory_strategy::attention_plan(self.req),
            self.transformer_window.map(|size| (size, &self.req.cancel)),
            pag_layers.map(|layers| (layers, target_seq)),
            self.nag.map(
                |(negative, negative_ids, config)| crate::transformer::Flux2Nag {
                    negative,
                    negative_ids,
                    target_rows: target_seq,
                    config,
                },
            ),
        )?;
        match ref_plan {
            Some(plan) => ReferenceTokenConcatenator::slice_target_tokens(&out, &plan),
            None => {
                let idx = Array::from_slice(&(0..target_seq).collect::<Vec<i32>>(), &[target_seq]);
                Ok(out.take_axis(&idx, 1)?)
            }
        }
    }

    /// One image's denoise over `denoise_sigmas` (the img2img slice from `start_step`, truncated
    /// at the PiD capture). 9b-kv edit: cache reference K/V on step 0, reuse on steps 1+ (the ~2.4×
    /// speedup).
    #[allow(clippy::too_many_arguments)]
    fn denoise(
        &self,
        run: &mlx_gen::gen_core::RenderRun<'_, '_>,
        latents: Array,
        seed: u64,
        denoise_sigmas: &[f32],
        g: Flux2Guidance<'_>,
        (lat_h, lat_w): (usize, usize),
        vae: &Flux2Vae,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<(Array, Option<Flux2KvCfgCaches>)> {
        let config = &self.model.config;
        let req = self.req;
        let total_steps = denoise_sigmas.len().saturating_sub(1);
        // The edit path always has a reference, so `num_ref > 0`.
        let kv_enabled = self.model.variant.is_kv() && self.reference.is_some();
        let num_ref = self
            .reference
            .map(|(r, _)| r.shape()[1] as usize)
            .unwrap_or(0);
        let (prompt_embeds, text_ids) = g.prompt;
        // Fresh caches per seed — the cached reference K/V depend on the step-0 target latents —
        // and one cache per CFG branch: the unmasked joint attention makes the reference K/V
        // prompt-dependent, so the negative pass must never overwrite the positive slots (see
        // `Flux2KvCfgCaches`).
        let mut kv_caches = kv_enabled.then(|| {
            Flux2KvCfgCaches::new(
                config.num_double_layers,
                config.num_single_layers,
                g.negative.is_some(),
                num_ref,
            )
        });
        // The curated unified-framework solver owns the loop (epic 7114 P3). KV step role: the
        // first executed forward extracts each branch's reference K/V (the full `[txt, target,
        // ref]` pass); later forwards run `[txt, target]` and splice that branch's cached ref K/V
        // back in. A multi-eval solver still extracts once. FLUX.2 feeds `sigma · 1000` as the
        // transformer timestep (Sigma convention).
        let canonical_solver =
            mlx_gen::gen_core::sampling::canonical_solver_or_euler(req.sampler.as_deref());
        let low_res_plan = run.plan().low_res_start().copied();
        let phase0_tokens = run.plan().phase_packed_tokens(0);
        let mut eval_idx = 0usize;
        let predict = |latents: &Array, sigma: f32| -> Result<Array> {
            let ts = sigma * 1000.0;
            let latent_tokens = latents.shape().get(1).copied().unwrap_or(0) as usize;
            let step_idx = flux2_pag_step_index_for_eval(
                canonical_solver,
                &mut eval_idx,
                total_steps,
                low_res_plan,
                phase0_tokens,
                latent_tokens,
            );
            let step_pag = self
                .pag
                .map_or(0.0, |p| p.step_scale(step_idx, total_steps));
            let pag_layers = self
                .pag
                .map_or(&[][..], |p| p.step_layers(step_idx, total_steps));
            if let Some(caches) = kv_caches.as_mut() {
                return caches.velocity_with_pag(
                    g.guidance,
                    step_pag,
                    pag_layers,
                    |branch, include_ref, cache, branch_pag| {
                        let (embeds, ids) = match (branch, g.negative) {
                            (CfgBranch::Negative, Some((neg_embeds, neg_ids))) => {
                                (neg_embeds, neg_ids)
                            }
                            _ => (prompt_embeds, text_ids),
                        };
                        self.forward(
                            latents,
                            embeds,
                            ids,
                            ts,
                            include_ref,
                            Some(cache),
                            branch_pag,
                        )
                    },
                );
            }
            let v_cond = self.forward(latents, prompt_embeds, text_ids, ts, true, None, None)?;
            // sc-8273 spike: image-guidance CFG (non-kv edit only — the ref-dropped forward must run
            // without a KV cache in play). Recompute this step with the reference tokens dropped,
            // then extrapolate toward the with-reference prediction.
            let v_guided = match g.image_guidance {
                Some(s) => {
                    if step_pag > 0.0 {
                        materialize(&v_cond)?;
                    }
                    let v_img0 =
                        self.forward(latents, prompt_embeds, text_ids, ts, false, None, None)?;
                    add(&v_img0, &multiply(&subtract(&v_cond, &v_img0)?, scalar(s))?)?
                }
                None => v_cond.clone(),
            };
            let base = match g.negative {
                Some((neg_embeds, neg_ids)) => {
                    if step_pag > 0.0 {
                        materialize_all([&v_guided, &v_cond])?;
                    }
                    let vn = self.forward(latents, neg_embeds, neg_ids, ts, true, None, None)?;
                    // noise = neg + guidance·(pos − neg)
                    add(
                        &vn,
                        &multiply(&subtract(&v_guided, &vn)?, scalar(g.guidance))?,
                    )?
                }
                None => v_guided,
            };
            if step_pag > 0.0 {
                materialize_all([&base, &v_cond])?;
                let v_pert = self.forward(
                    latents,
                    prompt_embeds,
                    text_ids,
                    ts,
                    true,
                    None,
                    Some(pag_layers),
                )?;
                Ok(add(
                    &base,
                    &multiply(&subtract(&v_cond, &v_pert)?, scalar(step_pag))?,
                )?)
            } else {
                Ok(base)
            }
        };
        // Cancellation, the per-step `eval` (sc-5522 / sc-5399), and progress live in
        // `run_flow_sampler_with_phase_transition_spans`. img2img slices the schedule from `start_step`.
        mlx_gen::sc20686::mark_denoise();
        let previews = mlx_gen::preview::PreviewCounter::new(denoise_sigmas);
        let final_latents = run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name: req.sampler.as_deref(),
                sigmas: denoise_sigmas,
                seed,
                cancel: &req.cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            &run.plan().denoise_spans(),
            Some(run),
            |latents, sigma| {
                let cur_seq = latents.shape()[1] as usize;
                let (cur_h, cur_w) = if cur_seq == lat_h * lat_w {
                    (lat_h as i32, lat_w as i32)
                } else {
                    let (p0_w, p0_h) = run.plan().phase_output_size(0);
                    ((p0_h / 16) as i32, (p0_w / 16) as i32)
                };
                crate::preview::emit_flux_preview(
                    &req.preview,
                    &previews,
                    denoise_sigmas,
                    sigma,
                    latents,
                    cur_h,
                    cur_w,
                    vae,
                );
            },
            predict,
            None,
        )?;
        Ok((final_latents, kv_caches))
    }
}

pub(crate) fn resolved_schedule_for_request(
    desc: &ModelDescriptor,
    default_steps: u32,
    is_edit: bool,
    supports_pid: bool,
    req: &GenerationRequest,
) -> Result<(Vec<f32>, usize, usize)> {
    let steps = req.steps.unwrap_or(default_steps) as usize;
    let img2img = if is_edit {
        None
    } else {
        resolve_img2img_reference(desc.id, req)?
    };
    let start_step = match &img2img {
        Some((_, strength)) => init_time_step(steps, *strength),
        None => 0,
    };
    let sched = schedule_with(steps, req.width, req.height, req.scheduler.as_deref())?;
    let sigmas = mlx_gen::resolve_flow_schedule_with_shift(
        req.scheduler.as_deref(),
        req.scheduler_shift,
        mlx_gen::gen_core::sampling::compute_mu(
            mlx_gen::gen_core::sampling::image_seq_len(req.width, req.height),
            steps,
        ),
        steps,
        &sched.sigmas,
    )?;
    let keep = if supports_pid {
        flow_capture_for_request(req, &sigmas, start_step).1
    } else {
        sigmas.len()
    };
    Ok((sigmas, start_step, keep))
}

pub(crate) fn validate_request(
    desc: &ModelDescriptor,
    is_edit: bool,
    is_kv: bool,
    req: &GenerationRequest,
) -> Result<()> {
    // Empty-prompt first so it wins over the shared floor for a bare default request.
    if req.prompt.trim().is_empty() {
        return Err(Error::Msg(format!("{}: prompt is required", desc.id)));
    }
    // The shared capability floor (count, size range, negative/guidance/true_cfg, sampler, scheduler,
    // conditioning) — the same check chroma delegates to (F-100; this dedups flux2's near-verbatim
    // copy and adds the previously-missing scheduler validation).
    desc.capabilities.validate_request(desc.id, req)?;
    // FLUX.2-specific: latent dims must be a multiple of 16 (VAE 8× × patch 2).
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(Error::Msg(format!(
            "{}: width and height must be multiples of {SIZE_MULTIPLE}, got {}x{}",
            desc.id, req.width, req.height
        )));
    }
    // F-088: the edit variants consume at least one reference image (single `Reference`,
    // `MultiReference`, or several `Reference`s). Previously this was enforced only inside
    // `generate` (`collect_edit_references`); surface it at validate time — mirroring
    // `Flux2DevControl`'s `require_control_present` — so an editor rejects a reference-less request up
    // front instead of after loading and starting the run.
    if is_edit {
        if req.source_image.is_some() {
            return Err(Error::Unsupported(format!(
                "{}: source_image is not supported on edit routes",
                desc.id
            )));
        }
        let n_refs = collect_reference_images(req).len();
        if n_refs == 0 {
            return Err(Error::Msg(format!(
                "{}: edit requires at least one reference image",
                desc.id
            )));
        }
        // F-027: mirror `collect_edit_references`' reference cap at validate time (same F-088
        // rationale) so a worker's `validate()` rejects an over-cap request — e.g. 50 refs, a
        // quadratic-SDPA OOM — up front instead of after loading and starting the run.
        if n_refs > MAX_EDIT_REFERENCES {
            return Err(Error::Msg(format!(
                "{}: edit supports at most {MAX_EDIT_REFERENCES} reference images (got {n_refs}); \
                 each adds ~4096 joint-DiT tokens",
                desc.id
            )));
        }
        let reference_strength = req.conditioning.iter().any(|c| {
            matches!(
                c,
                mlx_gen::Conditioning::Reference {
                    strength: Some(_),
                    ..
                }
            )
        });
        if req.strength.is_some() || reference_strength {
            let img2img_id = if desc.id == crate::config::FLUX2_DEV_EDIT_ID {
                crate::config::FLUX2_DEV_ID
            } else {
                crate::config::FLUX2_KLEIN_9B_ID
            };
            return Err(Error::Msg(format!(
                "{}: strength is not supported for edit conditioning; use {img2img_id} for img2img strength",
                desc.id
            )));
        }
    } else if desc.id == crate::config::FLUX2_DEV_CONTROL_ID {
        if req.source_image.is_some() {
            return Err(Error::Unsupported(format!(
                "{}: source_image is not supported on control routes",
                desc.id
            )));
        }
        resolve_img2img_reference(desc.id, req)?;
    } else {
        resolve_img2img_reference(desc.id, req)?;
    }
    // image_guidance (reference true-CFG) is honored ONLY on the non-kv EDIT path — it needs the
    // uncached `include_ref=false` forward against a present reference. Everywhere else a set value is
    // silently ignored, so reject it up front instead of letting the request appear to succeed while
    // doing nothing (F-036 extends the F-087 kv-only rejection to txt2img and the control variant,
    // which both call this with `is_edit = false`). Non-finite `image_guidance` is already rejected by
    // the shared floor's central finiteness guard above (F-001).
    if req.image_guidance.is_some() && (!is_edit || is_kv) {
        let why = if is_kv {
            "the kv-edit variant's cached reference path can't run the dropped-ref CFG"
        } else {
            "image_guidance applies only to the non-kv edit path (a reference true-CFG lever)"
        };
        return Err(Error::Msg(format!(
            "{}: image_guidance is not supported here — {why}; it would be silently ignored",
            desc.id
        )));
    }
    // The reference true-CFG is a classifier-free pass and NAG runs with CFG off: refuse the pair
    // before any encode (the render re-checks the debug override).
    if req.image_guidance.is_some_and(|scale| scale > 1.0) && req.active_nag().is_some() {
        return Err(Error::Unsupported(format!(
            "{}: NAG cannot be combined with image_guidance (reference true-CFG)",
            desc.id
        )));
    }
    if let Some(low_res) = &req.features.low_res_start {
        let default_steps = if desc.id == crate::config::FLUX2_DEV_ID
            || desc.id == crate::config::FLUX2_DEV_EDIT_ID
            || desc.id == crate::config::FLUX2_DEV_CONTROL_ID
        {
            crate::config::DEFAULT_STEPS_DEV
        } else {
            crate::config::DEFAULT_STEPS
        };
        let supports_pid = desc.id != crate::config::FLUX2_DEV_CONTROL_ID;
        let (sigmas, start_step, keep) =
            resolved_schedule_for_request(desc, default_steps, is_edit, supports_pid, req)?;
        let executed_steps = sigmas[start_step..keep].len().saturating_sub(1);
        low_res.resolve_for_descriptor(desc, req, executed_steps, SIZE_MULTIPLE)?;
    }
    Ok(())
}

/// Compile the weights-free FLUX.2 trajectory for `variant` and `req`.
pub fn compile_trajectory_for(
    variant: Flux2Variant,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::RenderPlan> {
    let desc = variant.descriptor();
    validate_request(&desc, variant.is_edit(), variant.is_kv(), req)?;
    let (sigmas, start_step, keep) = resolved_schedule_for_request(
        &desc,
        variant.default_steps(),
        variant.is_edit(),
        true,
        req,
    )?;
    let sliced = sigmas[start_step..].to_vec();
    let executed_steps = keep.saturating_sub(start_step).saturating_sub(1);
    let capture_sigma = *sliced.get(executed_steps).unwrap_or(&0.0);
    let guidance = req.guidance.unwrap_or(variant.default_guidance());
    let sampler = req.sampler.as_deref().unwrap_or("flow_match_euler");
    mlx_gen::gen_core::RenderPlan::packed_image_trajectory(
        &desc,
        req,
        mlx_gen::gen_core::render::PackedImagePass {
            pixel_stride: SIZE_MULTIPLE,
            token_width: 128,
            sampler,
            guidance,
            sigmas: sliced,
            executed_steps,
            capture_sigma,
        },
    )
}

pub(crate) fn compile_base(
    variant: Flux2Variant,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::RenderPlan>> {
    if matches!(
        variant,
        Flux2Variant::Klein9b | Flux2Variant::Klein9bEdit | Flux2Variant::Klein9bKvEdit
    ) {
        validate_klein_load_axes(spec, variant.id())?;
    }
    resolve_root(variant, spec)?;
    request_transformer_window(variant, spec, req)?;
    if req.use_pid() && spec.pid.is_none() {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{}: use_pid was requested but no PiD decoder is loaded (load with LoadSpec::pid)",
            variant.id()
        )));
    }
    compile_trajectory_for(variant, req)
        .map(|plan| plan.bind_load(spec))
        .map(Some)
}

// The registration constants bridge the crate's rich `Result` into backend-neutral
// `gen_core::Result`.
/// Project already validated FLUX.2 conditioning header facts through the loader's exact residency
/// policy. Source resolution and artifact sealing stay outside this pure arithmetic seam.
fn projected_conditioning_bytes(
    language_contract: mlx_gen::gen_core::EncoderContract,
    language_headers: &[mlx_gen::gen_core::SafetensorsTensorHeader],
    language_load_time_quant_bits: Option<i32>,
    multimodal_headers: Option<&[mlx_gen::gen_core::SafetensorsTensorHeader]>,
    provider_id: &str,
) -> mlx_gen::gen_core::Result<u64> {
    let group_size = match language_load_time_quant_bits {
        Some(_) => Some(
            language_contract
                .packing
                .ok_or_else(|| {
                    mlx_gen::gen_core::Error::Unsupported(format!(
                        "{provider_id}: selected language projection requests quantization without a packing contract"
                    ))
                })?
                .group_size,
        ),
        None => None,
    };
    let language_bytes =
        mlx_gen::asset_facts::projected_tensor_headers_bytes(language_headers, |tensor| {
            if let (Some(bits), Some(group_size)) = (language_load_time_quant_bits, group_size) {
                if tensor
                    .name
                    .strip_suffix(".weight")
                    .is_some_and(crate::convert::is_te_quant_target)
                {
                    return mlx_gen::asset_facts::ResidentProjection::GroupQuantized {
                        bits,
                        group_size,
                    };
                }
            }
            mlx_gen::asset_facts::ResidentProjection::Stored
        })?;
    let multimodal_bytes = multimodal_headers.map_or(Ok(0), |headers| {
        mlx_gen::asset_facts::projected_tensor_headers_bytes(headers, |_| {
            mlx_gen::asset_facts::ResidentProjection::Stored
        })
    })?;
    language_bytes.checked_add(multimodal_bytes).ok_or_else(|| {
        mlx_gen::gen_core::Error::Msg(format!(
            "{provider_id}: selected language plus builtin multimodal resident byte overflow"
        ))
    })
}

/// Load-exact conditioning footprint for the staged-residency split. The selected source contributes
/// only its materialized language tower. Dev and DevEdit additionally retain the builtin Pixtral +
/// projector surface for caption upsampling; Klein and dev-control do not.
pub(crate) fn component_footprint_for(
    variant: Flux2Variant,
    provider_id: &str,
    include_builtin_multimodal: bool,
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    // A pinned Klein turnkey that fails its artifact inventory refuses the footprint outright
    // rather than pricing the ordinary encoder path over the same directory.
    klein_inventory_for(variant, spec)?;
    component_footprint_for_with_contracts(
        variant,
        provider_id,
        include_builtin_multimodal,
        spec,
        variant.encoder_contract(),
        crate::config::DEV_ENCODER_CONTRACT,
        crate::config::DEV_VISION_ENCODER_CONTRACT,
    )
}

/// [`component_footprint_for`] for a Klein provider whose inventory the caller has already
/// verified — the admission path (`memory_strategy::klein_contract_with_inventory`) holds one and
/// must not re-verify it, and the footprint itself prices from the shared encoder contract alone.
pub(crate) fn klein_component_footprint(
    provider_id: &str,
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    let variant = match provider_id {
        crate::config::FLUX2_KLEIN_9B_ID => Flux2Variant::Klein9b,
        crate::config::FLUX2_KLEIN_9B_EDIT_ID => Flux2Variant::Klein9bEdit,
        crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID => Flux2Variant::Klein9bKvEdit,
        _ => {
            return Err(mlx_gen::gen_core::Error::Unsupported(format!(
                "unknown FLUX.2 Klein memory provider {provider_id}"
            )))
        }
    };
    component_footprint_for_with_contracts(
        variant,
        provider_id,
        false,
        spec,
        variant.encoder_contract(),
        crate::config::DEV_ENCODER_CONTRACT,
        crate::config::DEV_VISION_ENCODER_CONTRACT,
    )
}

fn component_footprint_for_with_contracts(
    variant: Flux2Variant,
    provider_id: &str,
    include_builtin_multimodal: bool,
    spec: &mlx_gen::LoadSpec,
    language_contract: mlx_gen::gen_core::EncoderContract,
    dev_language_contract: mlx_gen::gen_core::EncoderContract,
    dev_vision_contract: mlx_gen::gen_core::VisionEncoderContract,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    if matches!(
        variant,
        Flux2Variant::Klein9b | Flux2Variant::Klein9bEdit | Flux2Variant::Klein9bKvEdit
    ) {
        validate_klein_load_axes(spec, provider_id)
            .map_err(|error| mlx_gen::gen_core::Error::Unsupported(error.to_string()))?;
    }
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root.as_path(),
        WeightsSource::File(_) => {
            return Err(mlx_gen::gen_core::Error::Msg(
                "FLUX.2 component footprint requires a snapshot directory".into(),
            ))
        }
    };
    let selected = language_contract.source_for_load(spec, root)?;
    // Resolve and validate the language-tier policy here, at the registry footprint consumed by
    // the estimated fit fallback, so admission cannot underprice a dense alternate or accept a
    // packed mismatch the loader rejects: see `expected_language_quant_bits`.
    let expected_language_bits = expected_language_quant_bits(variant, spec, root, &selected)?;
    let language_load_time_quant_bits =
        selected.load_time_quant_bits(expected_language_bits, provider_id)?;
    let language = selected.materialized_language_tensor_headers(&language_contract)?;
    let multimodal = if include_builtin_multimodal {
        let builtin = dev_language_contract
            .validate_source_against_base(&WeightsSource::Dir(root.join("text_encoder")), root)?;
        Some(
            builtin
                .materialized_vision_tensor_headers(&dev_vision_contract, &dev_language_contract)?,
        )
    } else {
        None
    };
    let conditioning_bytes = projected_conditioning_bytes(
        language_contract,
        &language,
        language_load_time_quant_bits,
        multimodal.as_deref(),
        provider_id,
    )?;
    let mut footprint = mlx_gen::PerComponentBytes::from_spec_subdirs(
        spec,
        &["text_encoder"],
        &["transformer"],
        &["vae"],
    )?;
    footprint.text_encoder = conditioning_bytes;
    Ok(footprint)
}

pub(crate) fn validate_klein_load_axes(spec: &LoadSpec, provider_id: &str) -> Result<()> {
    if !matches!(
        provider_id,
        crate::config::FLUX2_KLEIN_9B_ID
            | crate::config::FLUX2_KLEIN_9B_EDIT_ID
            | crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID
    ) {
        return Err(Error::Unsupported(format!(
            "unknown FLUX.2 Klein memory provider {provider_id}"
        )));
    }
    if spec.precision != Precision::Bf16 {
        return Err(Error::Unsupported(format!(
            "{provider_id}: FLUX.2 Klein supports only BF16 execution precision"
        )));
    }
    if !matches!(spec.weights, WeightsSource::Dir(_)) {
        return Err(Error::Unsupported(format!(
            "{provider_id}: FLUX.2 Klein requires a snapshot directory"
        )));
    }
    mlx_gen::gen_core::reject_unknown_components(spec, &[], provider_id)?;
    if spec.control.is_some() || !spec.extra_controls.is_empty() || spec.ip_adapter.is_some() {
        return Err(Error::Unsupported(format!(
            "{provider_id}: FLUX.2 Klein does not accept control or IP-adapter overlays"
        )));
    }
    if spec.identity.is_some() {
        return Err(Error::Unsupported(format!(
            "{provider_id}: FLUX.2 Klein does not accept identity overlays"
        )));
    }
    Ok(())
}

pub(crate) fn component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(
        Flux2Variant::Klein9b,
        crate::config::FLUX2_KLEIN_9B_ID,
        false,
        spec,
    )
}

pub(crate) fn klein_edit_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(
        Flux2Variant::Klein9bEdit,
        crate::config::FLUX2_KLEIN_9B_EDIT_ID,
        false,
        spec,
    )
}

pub(crate) fn klein_kv_edit_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(
        Flux2Variant::Klein9bKvEdit,
        crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
        false,
        spec,
    )
}

pub(crate) fn dev_component_footprint_for(
    provider_id: &str,
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(Flux2Variant::Dev, provider_id, true, spec)
}

pub(crate) fn dev_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    dev_component_footprint_for(crate::config::FLUX2_DEV_ID, spec)
}

pub(crate) fn dev_edit_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    dev_component_footprint_for(crate::config::FLUX2_DEV_EDIT_ID, spec)
}

pub(crate) fn dev_control_component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    component_footprint_for(
        Flux2Variant::Dev,
        crate::config::FLUX2_DEV_CONTROL_ID,
        false,
        spec,
    )
}

pub fn route_klein() -> mlx_gen::gen_core::RouteRecord {
    let mut route = Flux2Variant::Klein9b.route_record();
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor_klein_9b, |spec| {
        load_klein_9b(spec).map_err(Into::into)
    })
    .with_footprint(component_footprint)
    .with_render_plan(|spec, req| compile_base(Flux2Variant::Klein9b, spec, req))
    .with_activation_memory(crate::KLEIN_ACTIVATION_MEMORY_REGISTRATION.anchor)
    .with_memory_registration(KLEIN_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::klein_runtime_facts)
    .with_memory_load_validation(crate::memory_strategy::validate_klein_load)
    .with_memory_execution_registration(KLEIN_MEMORY_EXECUTION);
    route
}

pub fn route_klein_edit() -> mlx_gen::gen_core::RouteRecord {
    let mut route = Flux2Variant::Klein9bEdit.route_record();
    route.bindings =
        mlx_gen::gen_core::RouteBindings::generator(descriptor_klein_9b_edit, |spec| {
            load_klein_9b_edit(spec).map_err(Into::into)
        })
        .with_footprint(klein_edit_component_footprint)
        .with_render_plan(|spec, req| compile_base(Flux2Variant::Klein9bEdit, spec, req))
        .with_memory_registration(KLEIN_EDIT_MEMORY_REGISTRATION)
        .with_memory_runtime_facts(crate::memory_strategy::klein_runtime_facts)
        .with_memory_load_validation(crate::memory_strategy::validate_klein_load)
        .with_memory_execution_registration(KLEIN_EDIT_MEMORY_EXECUTION);
    route
}

pub fn route_klein_kv_edit() -> mlx_gen::gen_core::RouteRecord {
    let mut route = Flux2Variant::Klein9bKvEdit.route_record();
    route.bindings =
        mlx_gen::gen_core::RouteBindings::generator(descriptor_klein_9b_kv_edit, |spec| {
            load_klein_9b_kv_edit(spec).map_err(Into::into)
        })
        .with_footprint(klein_kv_edit_component_footprint)
        .with_render_plan(|spec, req| compile_base(Flux2Variant::Klein9bKvEdit, spec, req))
        .with_memory_registration(KLEIN_KV_EDIT_MEMORY_REGISTRATION)
        .with_memory_runtime_facts(crate::memory_strategy::klein_runtime_facts)
        .with_memory_load_validation(crate::memory_strategy::validate_klein_load)
        .with_memory_execution_registration(KLEIN_KV_EDIT_MEMORY_EXECUTION);
    route
}

pub fn route_dev() -> mlx_gen::gen_core::RouteRecord {
    let mut route = Flux2Variant::Dev.route_record();
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor_dev, |spec| {
        load_dev(spec).map_err(Into::into)
    })
    .with_footprint(dev_component_footprint)
    .with_render_plan(|spec, req| compile_base(Flux2Variant::Dev, spec, req))
    .with_memory_registration(DEV_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::dev_runtime_facts)
    .with_memory_execution_registration(DEV_MEMORY_EXECUTION);
    route
}

pub fn route_dev_edit() -> mlx_gen::gen_core::RouteRecord {
    let mut route = Flux2Variant::DevEdit.route_record();
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor_dev_edit, |spec| {
        load_dev_edit(spec).map_err(Into::into)
    })
    .with_footprint(dev_edit_component_footprint)
    .with_render_plan(|spec, req| compile_base(Flux2Variant::DevEdit, spec, req))
    .with_memory_registration(DEV_EDIT_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::dev_runtime_facts)
    .with_memory_execution_registration(DEV_EDIT_MEMORY_EXECUTION);
    route
}

pub(crate) const DEV_EDIT_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: crate::config::FLUX2_DEV_EDIT_ID,
        contract: crate::memory_strategy::registered_dev_contract,
        safety_check: crate::memory_strategy::registered_dev_safety_check,
    };

pub(crate) const DEV_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: crate::config::FLUX2_DEV_ID,
        contract: crate::memory_strategy::registered_dev_t2i_contract,
        safety_check: crate::memory_strategy::registered_dev_t2i_safety_check,
    };

pub(crate) const KLEIN_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: crate::config::FLUX2_KLEIN_9B_ID,
        contract: crate::memory_strategy::klein_contract,
        safety_check: crate::memory_strategy::registered_klein_safety_check,
    };

pub(crate) const KLEIN_EDIT_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: crate::config::FLUX2_KLEIN_9B_EDIT_ID,
        contract: |spec| {
            crate::memory_strategy::klein_contract_for(crate::config::FLUX2_KLEIN_9B_EDIT_ID, spec)
        },
        safety_check: crate::memory_strategy::registered_klein_safety_check,
    };

pub(crate) const KLEIN_KV_EDIT_MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
        contract: |spec| {
            crate::memory_strategy::klein_contract_for(
                crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
                spec,
            )
        },
        safety_check: crate::memory_strategy::registered_klein_safety_check,
    };

pub(crate) const KLEIN_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: crate::config::FLUX2_KLEIN_9B_ID,
        valid_fixtures: crate::memory_strategy::registered_klein_fixture,
        prepare_execution: crate::memory_strategy::registered_klein_prepare_execution,
    };

pub(crate) const KLEIN_EDIT_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: crate::config::FLUX2_KLEIN_9B_EDIT_ID,
        valid_fixtures: crate::memory_strategy::registered_klein_fixture,
        prepare_execution: crate::memory_strategy::registered_klein_prepare_execution,
    };

pub(crate) const KLEIN_KV_EDIT_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
        valid_fixtures: crate::memory_strategy::registered_klein_fixture,
        prepare_execution: crate::memory_strategy::registered_klein_prepare_execution,
    };

pub(crate) const DEV_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: crate::config::FLUX2_DEV_ID,
        valid_fixtures: crate::memory_strategy::registered_dev_fixture,
        prepare_execution: crate::memory_strategy::registered_dev_prepare_execution,
    };

pub(crate) const DEV_EDIT_MEMORY_EXECUTION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: crate::config::FLUX2_DEV_EDIT_ID,
        valid_fixtures: crate::memory_strategy::registered_dev_fixture,
        prepare_execution: crate::memory_strategy::registered_dev_prepare_execution,
    };

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caption_output_classification_never_calls_an_echo_enhanced() {
        assert_eq!(
            classify_upsample_output("a fox", "a fox".into()),
            Err("unchanged_output")
        );
        assert_eq!(
            classify_upsample_output("a fox", " \n\t".into()),
            Err("empty_output")
        );
        assert_eq!(
            classify_upsample_output("a fox", "a detailed red fox".into()),
            Ok("a detailed red fox".into())
        );
    }
    use crate::config::{
        DEFAULT_GUIDANCE_DEV, DEFAULT_STEPS_DEV, FLUX2_DEV_EDIT_ID, FLUX2_DEV_ID,
        FLUX2_KLEIN_9B_EDIT_ID, FLUX2_KLEIN_9B_ID, FLUX2_KLEIN_9B_KV_EDIT_ID,
    };
    use mlx_gen::gen_core::{
        MemoryBudget, MemoryCacheState, MemoryGeometry, MemoryMode, MemoryNumericTier,
        MemoryRunContext, MemorySafetyDecision, MemorySelection, MemoryStrategy,
    };
    use mlx_gen::media::Image;
    use mlx_gen::{Conditioning, Precision, Quant};

    /// L-log-injection: sanitize collapses embedded newlines/control chars (no second prefix line) and
    /// length-caps, so a model-generated rewrite can't break the machine-parsed `ENHANCED_PROMPT:` record.
    #[test]
    fn sanitize_log_text_collapses_and_caps() {
        let dirty = "a\nb\tc\r\nENHANCED_PROMPT:forged";
        let clean = sanitize_log_text(dirty);
        assert!(!clean.contains('\n') && !clean.contains('\t') && !clean.contains('\r'));
        assert_eq!(clean, "a b c ENHANCED_PROMPT:forged"); // newlines → spaces, but on ONE line
        let long = "x".repeat(1000);
        let capped = sanitize_log_text(&long);
        assert!(
            capped.chars().count() <= 513,
            "capped to ~512 chars + ellipsis"
        );
        assert!(capped.ends_with('…'));
        assert_eq!(sanitize_log_text("   "), "");
    }

    #[test]
    fn validates_basic_txt2img_request() {
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "a hummingbird".into(),
            ..Default::default()
        };
        model.validate(&req).unwrap();
    }

    #[test]
    fn klein_variants_advertise_the_negative_branch_they_render() {
        for variant in [
            Flux2Variant::Klein9b,
            Flux2Variant::Klein9bEdit,
            Flux2Variant::Klein9bKvEdit,
        ] {
            let descriptor = variant.descriptor();
            assert!(
                descriptor.capabilities.supports_negative_prompt,
                "{} runs a negative forward at guidance > 1",
                variant.id()
            );
            assert!(descriptor.capabilities.supports_guidance);
            assert!(
                !descriptor.capabilities.supports_true_cfg,
                "{} does not consume the separate request.true_cfg knob",
                variant.id()
            );
            descriptor
                .capabilities
                .validate_request(
                    variant.id(),
                    &GenerationRequest {
                        prompt: "a portrait".into(),
                        guidance: Some(2.5),
                        negative_prompt: Some("watermark, blur".into()),
                        ..Default::default()
                    },
                )
                .unwrap();
        }
    }

    #[test]
    fn klein_cfg_branch_encodes_the_supplied_negative_verbatim() {
        let supplied = GenerationRequest {
            negative_prompt: Some("watermark, blur".into()),
            ..Default::default()
        };
        let empty = GenerationRequest {
            negative_prompt: Some(String::new()),
            ..Default::default()
        };
        let unset = GenerationRequest::default();

        for variant in [
            Flux2Variant::Klein9b,
            Flux2Variant::Klein9bEdit,
            Flux2Variant::Klein9bKvEdit,
        ] {
            assert_eq!(
                cfg_negative_prompt(variant, 2.0, &supplied),
                Some("watermark, blur"),
                "{} must not replace the user's negative prompt with a hardcoded blank",
                variant.id()
            );
            assert_eq!(
                cfg_negative_prompt(variant, 2.0, &empty),
                Some(""),
                "{} must preserve an explicitly empty negative prompt",
                variant.id()
            );
            assert_eq!(
                cfg_negative_prompt(variant, 2.0, &unset),
                Some(" "),
                "{} preserves the historical unconditional prompt when unset",
                variant.id()
            );
            assert_eq!(cfg_negative_prompt(variant, 1.0, &supplied), None);

            let mut encoded = Vec::new();
            let branch = encode_cfg_negative_with(variant, 2.0, &supplied, |prompt| {
                encoded.push(prompt.to_owned());
                Ok::<_, ()>(prompt.len())
            })
            .unwrap();
            assert_eq!(encoded, ["watermark, blur"]);
            assert_eq!(
                branch,
                Some("watermark, blur".len()),
                "{} must create a conditional branch from the supplied text",
                variant.id()
            );
        }

        for variant in [Flux2Variant::Dev, Flux2Variant::DevEdit] {
            assert_eq!(
                cfg_negative_prompt(variant, 4.0, &supplied),
                None,
                "{} uses embedded guidance and must remain single-forward",
                variant.id()
            );
            let mut called = false;
            let branch = encode_cfg_negative_with(variant, 4.0, &supplied, |_| {
                called = true;
                Ok::<_, ()>(())
            })
            .unwrap();
            assert_eq!(branch, None);
            assert!(
                !called,
                "{} must not invoke the negative encoder",
                variant.id()
            );
        }
    }

    // ---- sc-2365 FLUX.2-dev T2I wiring ---------------------------------------------------------

    #[test]
    fn dev_descriptor_registered_with_t2i_caps() {
        // The dev variant is registered (loadable by id) with the dev id + txt2img/img2img caps.
        assert_eq!(descriptor_dev().id, FLUX2_DEV_ID);
        let d = descriptor_dev();
        assert!(d.capabilities.supports_guidance, "dev consumes guidance");
        assert!(
            !d.capabilities.supports_negative_prompt && !d.capabilities.supports_true_cfg,
            "dev is guidance-distilled, not true-CFG"
        );
        assert!(d.capabilities.mac_only);
        // A single Reference (img2img init), like klein txt2img — no edit conditioning.
        assert_eq!(
            d.capabilities.conditioning,
            vec![mlx_gen::ConditioningKind::Reference]
        );
    }

    #[test]
    fn dev_uses_embedded_guidance_with_dev_defaults() {
        assert!(Flux2Variant::Dev.uses_embedded_guidance());
        assert!(!Flux2Variant::Klein9b.uses_embedded_guidance());
        assert_eq!(Flux2Variant::Dev.default_steps(), DEFAULT_STEPS_DEV);
        assert_eq!(Flux2Variant::Dev.default_guidance(), DEFAULT_GUIDANCE_DEV);
    }

    #[test]
    fn dev_validates_basic_txt2img_request() {
        let model = Flux2::new_for_tests(Flux2Variant::Dev);
        let req = GenerationRequest {
            prompt: "a red fox in fresh snow".into(),
            ..Default::default()
        };
        model.validate(&req).unwrap();
    }

    fn dev_memory_context(
        model: &Flux2,
        mode: MemoryMode,
        reference_count: u32,
    ) -> MemoryRunContext {
        let contract = model
            .memory_strategy_contract()
            .expect("test model memory contract");
        let calibration = contract.calibration.as_ref().expect("calibration identity");
        let tier = model.memory_numeric_tier.expect("loaded numeric tier");
        MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            optimization_authority: mlx_gen::gen_core::MemoryOptimizationAuthority::Calibrated,
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier,
            },
            calibration_abi: calibration.abi,
            calibration_fingerprint: calibration.fingerprint.clone(),
            load_shape: calibration.load_shape,
            mode,
            has_reference: reference_count > 0,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 768,
                height: 768,
                batch: 1,
                frames: 1,
                reference_count,
            },
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 96 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 80 * 1024 * 1024 * 1024,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "sc-18218-loaded-generator-test".to_owned(),
        }
    }

    #[test]
    fn dev_loaded_generator_uses_the_t2i_contract_not_the_edit_contract() {
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        let mut t2i = Flux2::new_for_tests(Flux2Variant::Dev);
        t2i.memory_numeric_tier = Some(tier);
        assert_eq!(
            t2i.memory_strategy_contract().unwrap().provider_id,
            FLUX2_DEV_ID
        );
        let t2i_context = dev_memory_context(&t2i, MemoryMode::TextToImage, 0);
        assert_eq!(
            t2i.memory_strategy_safety_check(&t2i_context),
            MemorySafetyDecision::Accept
        );

        let edit_shaped = dev_memory_context(&t2i, MemoryMode::Edit, 2);
        let MemorySafetyDecision::Reject { reason } =
            t2i.memory_strategy_safety_check(&edit_shaped)
        else {
            panic!("T2I generator must reject the edit route");
        };
        assert!(reason.contains("reference-free text-to-image"), "{reason}");

        let mut edit = Flux2::new_for_tests(Flux2Variant::DevEdit);
        edit.memory_numeric_tier = Some(tier);
        assert_eq!(
            edit.memory_strategy_contract().unwrap().provider_id,
            FLUX2_DEV_EDIT_ID
        );
        let edit_context = dev_memory_context(&edit, MemoryMode::Edit, 2);
        assert_eq!(
            edit.memory_strategy_safety_check(&edit_context),
            MemorySafetyDecision::Accept,
            "the existing edit route must retain its own safety path"
        );
    }

    #[test]
    fn dev_loaded_generator_rejects_stale_evidence_and_a_wrong_tier() {
        let q4 = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        };
        let mut model = Flux2::new_for_tests(Flux2Variant::Dev);
        model.memory_numeric_tier = Some(q4);
        let exact = dev_memory_context(&model, MemoryMode::TextToImage, 0);

        let mut stale = exact.clone();
        stale.calibration_fingerprint = "stale".to_owned();
        let MemorySafetyDecision::Reject { reason } = model.memory_strategy_safety_check(&stale)
        else {
            panic!("loaded T2I generator must reject stale evidence");
        };
        assert!(
            reason.contains("calibration handshake mismatch"),
            "{reason}"
        );

        let mut wrong_tier = exact;
        wrong_tier.selection.tier.quant = Some(Quant::Q8);
        let MemorySafetyDecision::Reject { reason } =
            model.memory_strategy_safety_check(&wrong_tier)
        else {
            panic!("loaded T2I generator must reject a tier mismatch");
        };
        assert!(reason.contains("does not match loaded tier"), "{reason}");
    }

    #[test]
    fn request_staging_overrides_the_load_default_only_when_selected() {
        for default in [false, true] {
            let mut req = GenerationRequest::default();
            assert_eq!(request_stages_residency(default, &req), default);
            for stage in [true, false, true] {
                req.memory = Some(mlx_gen::gen_core::GenerationMemory {
                    stage_residency: stage,
                    ..Default::default()
                });
                assert_eq!(request_stages_residency(default, &req), stage);
            }
        }
    }

    fn deferred_klein_spec() -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_offload_policy(OffloadPolicy::Sequential);
        spec.load_shape = mlx_gen::gen_core::LoadShape::DeferredMaterialization;
        spec
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn klein_request_residency_preserves_warm_and_staged_materialization() {
        use std::sync::{Arc, Mutex};

        struct Runtime;
        impl mlx_gen::gen_core::ResidencyRuntime for Runtime {
            type Error = mlx_gen::Error;
            fn after_component_drop() {}
        }
        struct Component {
            name: &'static str,
            streamable: bool,
            events: Arc<Mutex<Vec<(&'static str, bool)>>>,
        }
        impl Drop for Component {
            fn drop(&mut self) {
                self.events
                    .lock()
                    .unwrap()
                    .push((self.name, self.streamable));
            }
        }

        for variant in [
            Flux2Variant::Klein9b,
            Flux2Variant::Klein9bEdit,
            Flux2Variant::Klein9bKvEdit,
        ] {
            let spec = deferred_klein_spec();
            let events = Arc::new(Mutex::new(Vec::new()));
            let text_events = Arc::clone(&events);
            let heavy_events = Arc::clone(&events);
            let residency =
                mlx_gen::gen_core::Residency::<_, _, Runtime>::request_scoped_from_policy(
                    spec.offload_policy,
                    move |streamable| {
                        text_events.lock().unwrap().push(("load-text", streamable));
                        Ok(Component {
                            name: "drop-text",
                            streamable,
                            events: Arc::clone(&text_events),
                        })
                    },
                    move |_, streamable| {
                        heavy_events
                            .lock()
                            .unwrap()
                            .push(("load-heavy", streamable));
                        Ok(Component {
                            name: "drop-heavy",
                            streamable,
                            events: Arc::clone(&heavy_events),
                        })
                    },
                )
                .unwrap();
            assert!(
                events.lock().unwrap().is_empty(),
                "Sequential load must stay lazy"
            );
            let lifetimes = crate::memory_strategy::component_lifetimes(variant.id()).unwrap();
            let run = |req: &GenerationRequest| {
                let window = request_transformer_window(variant, &spec, req)?;
                residency
                    .stage_driver(
                        None,
                        lifetimes.clone(),
                        request_stages_residency(residency.is_sequential(), req),
                        window.is_some(),
                    )?
                    .run_two_phase(
                        &req.cancel,
                        false,
                        &mut |_| {},
                        |text| Ok(text.streamable),
                        |_| {
                            events
                                .lock()
                                .unwrap()
                                .push(("materialize", window.is_some()));
                            Ok(())
                        },
                        |heavy, encoded, _| {
                            assert_eq!(encoded, window.is_some());
                            assert_eq!(heavy.streamable, window.is_some());
                            Ok(())
                        },
                    )
            };
            let mut req = GenerationRequest {
                memory: Some(mlx_gen::gen_core::GenerationMemory::default()),
                ..Default::default()
            };
            run(&req).unwrap();
            run(&req).unwrap();
            // Other shallow optimizations preserve the same complete warm components.
            req.memory.as_mut().unwrap().tile_vae_decode = true;
            req.memory.as_mut().unwrap().chunk_attention = true;
            run(&req).unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                [("load-text", false), ("load-heavy", false)]
            );
            events.lock().unwrap().clear();

            req.memory.as_mut().unwrap().stage_residency = true;
            run(&req).unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                [
                    ("drop-text", false),
                    ("drop-heavy", false),
                    ("load-text", false),
                    ("materialize", false),
                    ("drop-text", false),
                    ("load-heavy", false),
                    ("drop-heavy", false),
                ]
            );
            events.lock().unwrap().clear();

            req.memory.as_mut().unwrap().stream_transformer_blocks = true;
            run(&req).unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                [
                    ("load-text", true),
                    ("materialize", true),
                    ("drop-text", true),
                    ("load-heavy", true),
                    ("drop-heavy", true),
                ]
            );
            events.lock().unwrap().clear();

            req.memory = Some(mlx_gen::gen_core::GenerationMemory::default());
            run(&req).unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                [("load-text", false), ("load-heavy", false)]
            );
            events.lock().unwrap().clear();
            req.memory.as_mut().unwrap().stage_residency = true;
            req.memory.as_mut().unwrap().stream_transformer_blocks = true;
            req.cancel.cancel();
            assert!(matches!(run(&req), Err(Error::Canceled)));
            assert!(
                events.lock().unwrap().is_empty(),
                "cancellation must preserve the warm pair"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::klein_request_residency_preserves_warm_and_staged_materialization");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn klein_request_windows_reject_incompatible_loads_before_component_work() {
        let spec = deferred_klein_spec();
        let req = GenerationRequest {
            prompt: "a fox".into(),
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                stage_residency: true,
                stream_transformer_blocks: true,
                ..Default::default()
            }),
            ..Default::default()
        };
        for variant in [
            Flux2Variant::Klein9b,
            Flux2Variant::Klein9bEdit,
            Flux2Variant::Klein9bKvEdit,
            Flux2Variant::Dev,
            Flux2Variant::DevEdit,
        ] {
            assert_eq!(
                request_transformer_window(variant, &spec, &req).unwrap(),
                Some(1)
            );
        }
        let eager_dev = spec
            .clone()
            .with_load_shape(mlx_gen::gen_core::LoadShape::EagerMaterialization);
        let resident_dev = spec.clone().with_offload_policy(OffloadPolicy::Resident);
        let overlaid_dev = spec.clone().with_adapters(vec![mlx_gen::AdapterSpec::new(
            "/nonexistent/lora.safetensors".into(),
            1.0,
            mlx_gen::AdapterKind::Lora,
        )]);
        for variant in [Flux2Variant::Dev, Flux2Variant::DevEdit] {
            for incompatible in [&eager_dev, &resident_dev, &overlaid_dev] {
                assert!(request_transformer_window(variant, incompatible, &req).is_err());
            }
        }
        let mut model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        for axis in [
            "resident",
            "eager",
            "quantized",
            "unstaged",
            "zero-window",
            "large-window",
        ] {
            model.loaded_spec = spec.clone();
            let mut invalid = req.clone();
            match axis {
                "resident" => model.loaded_spec.offload_policy = OffloadPolicy::Resident,
                "eager" => {
                    model.loaded_spec.load_shape =
                        mlx_gen::gen_core::LoadShape::EagerMaterialization
                }
                "quantized" => model.loaded_spec.quantize = Some(Quant::Q4),
                "unstaged" => invalid.memory.as_mut().unwrap().stage_residency = false,
                "zero-window" => invalid.memory.as_mut().unwrap().transformer_window_size = Some(0),
                "large-window" => {
                    invalid.memory.as_mut().unwrap().transformer_window_size = Some(2)
                }
                _ => unreachable!(),
            }
            let error = model
                .generate(&invalid, &mut |_| {
                    panic!("invalid window must not start loading")
                })
                .unwrap_err();
            assert!(
                error.to_string().contains("transformer windows require"),
                "{axis}: {error}"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::klein_request_windows_reject_incompatible_loads_before_component_work");
    }

    fn dev_tier_spec(root: &Path, packed_bits: Option<i32>, requested: Option<Quant>) -> LoadSpec {
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        std::fs::write(
            root.join("transformer/config.json"),
            packed_bits.map_or_else(
                || "{}".to_owned(),
                |bits| format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
            ),
        )
        .unwrap();
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
            .with_offload_policy(OffloadPolicy::Sequential);
        spec.quantize = requested;
        spec
    }

    fn public_dev_context(
        generator: &dyn Generator,
        mode: MemoryMode,
        reference_count: u32,
        tier: MemoryNumericTier,
    ) -> MemoryRunContext {
        let contract = generator
            .memory_strategy_contract()
            .expect("loaded Dev generator memory contract");
        let calibration = contract.calibration.as_ref().expect("Dev calibration");
        MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            optimization_authority: mlx_gen::gen_core::MemoryOptimizationAuthority::Calibrated,
            selection: MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier,
            },
            calibration_abi: calibration.abi,
            calibration_fingerprint: calibration.fingerprint.clone(),
            load_shape: calibration.load_shape,
            mode,
            has_reference: reference_count > 0,
            use_pid: false,
            has_phases: false,
            geometry: MemoryGeometry {
                width: 768,
                height: 768,
                batch: 1,
                frames: 1,
                reference_count,
            },
            overlay: None,
            budget: MemoryBudget {
                total_bytes: 96 * 1024 * 1024 * 1024,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 1,
            cache_state: MemoryCacheState::Cold,
            evidence_revision: "effective-dev-tier-public-context".to_owned(),
        }
    }

    #[test]
    fn dev_numeric_tier_and_registered_safety_use_the_effective_transformer_tier() {
        let registry = crate::provider_registry().unwrap();
        for (quant, bits) in [(Quant::Q4, 4), (Quant::Q8, 8)] {
            for prepacked in [false, true] {
                for (variant, provider_id, mode, references) in [
                    (Flux2Variant::Dev, FLUX2_DEV_ID, MemoryMode::TextToImage, 0),
                    (
                        Flux2Variant::DevEdit,
                        FLUX2_DEV_EDIT_ID,
                        MemoryMode::Edit,
                        2,
                    ),
                ] {
                    let fixture = tempfile::tempdir().unwrap();
                    let spec = dev_tier_spec(
                        fixture.path(),
                        prepacked.then_some(bits),
                        (!prepacked).then_some(quant),
                    );
                    let generator =
                        Flux2::new_for_tests_with_spec(variant, &spec).unwrap_or_else(|error| {
                            panic!("Q{bits} prepacked={prepacked} {provider_id}: {error}")
                        });
                    assert_eq!(
                        generator.memory_strategy_contract().unwrap().provider_id,
                        provider_id
                    );
                    let tier = MemoryNumericTier {
                        precision: Precision::Bf16,
                        quant: Some(quant),
                        component_precision_floors: &[],
                    };
                    let context = public_dev_context(&generator, mode, references, tier);
                    assert_eq!(
                        generator.memory_strategy_safety_check(&context),
                        MemorySafetyDecision::Accept,
                        "test generator Q{bits} prepacked={prepacked} {provider_id}"
                    );

                    let registration = registry
                        .memory_strategy_registrations()
                        .find(|registration| registration.provider_id == provider_id)
                        .unwrap();
                    let contract = (registration.contract)(&spec).unwrap();
                    assert_eq!(
                        (registration.safety_check)(&spec, &contract, &context),
                        MemorySafetyDecision::Accept,
                        "registered Q{bits} prepacked={prepacked} {provider_id}"
                    );

                    let mut wrong_tier = context;
                    wrong_tier.selection.tier.quant = Some(if quant == Quant::Q4 {
                        Quant::Q8
                    } else {
                        Quant::Q4
                    });
                    for decision in [
                        generator.memory_strategy_safety_check(&wrong_tier),
                        (registration.safety_check)(&spec, &contract, &wrong_tier),
                    ] {
                        let MemorySafetyDecision::Reject { reason } = decision else {
                            panic!("wrong Q{bits} public tier must reject for {provider_id}")
                        };
                        assert!(reason.contains("does not match loaded tier"), "{reason}");
                    }
                }
            }
        }
    }

    #[test]
    fn dev_numeric_tier_and_registered_safety_reject_requested_vs_packed_mismatches() {
        let registry = crate::provider_registry().unwrap();
        for (stored_bits, requested) in [(4, Quant::Q8), (8, Quant::Q4)] {
            for (variant, provider_id, mode, references) in [
                (Flux2Variant::Dev, FLUX2_DEV_ID, MemoryMode::TextToImage, 0),
                (
                    Flux2Variant::DevEdit,
                    FLUX2_DEV_EDIT_ID,
                    MemoryMode::Edit,
                    2,
                ),
            ] {
                let fixture = tempfile::tempdir().unwrap();
                let spec = dev_tier_spec(fixture.path(), Some(stored_bits), Some(requested));
                let tier_error =
                    effective_memory_numeric_tier(variant, &spec, fixture.path(), provider_id)
                        .expect_err("packed/requested mismatch must reject the effective load tier")
                        .to_string();
                assert!(
                    tier_error.contains(provider_id) && tier_error.contains("pre-quantized"),
                    "{tier_error}"
                );

                let registration = registry
                    .memory_strategy_registrations()
                    .find(|registration| registration.provider_id == provider_id)
                    .unwrap();
                let contract = (registration.contract)(&spec).unwrap();
                let requested_tier = MemoryNumericTier {
                    precision: Precision::Bf16,
                    quant: Some(requested),
                    component_precision_floors: &[],
                };
                let test = Flux2::new_for_tests(variant);
                let context = public_dev_context(&test, mode, references, requested_tier);
                let MemorySafetyDecision::Reject { reason } =
                    (registration.safety_check)(&spec, &contract, &context)
                else {
                    panic!("registered mismatch must reject")
                };
                assert!(
                    reason.contains(provider_id) && reason.contains("pre-quantized"),
                    "{reason}"
                );
            }
        }
    }

    #[test]
    fn rejects_empty_prompt() {
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest::default();
        let err = model.validate(&req).unwrap_err().to_string();
        assert!(err.contains("prompt is required"));
    }

    #[test]
    fn rejects_unsupported_scheduler() {
        // F-100: flux2 delegated to the shared floor now validates the scheduler (was silently
        // accepted). epic 7114 scheduler axis: the curated names (e.g. "karras") + the "flow_match_euler"
        // native alias now pass; a genuinely unknown name is still rejected.
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let err = model
            .validate(&GenerationRequest {
                prompt: "x".into(),
                scheduler: Some("not_a_real_scheduler".into()),
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported scheduler"), "got: {err}");
        for ok in ["flow_match_euler", "karras", "sgm_uniform"] {
            model
                .validate(&GenerationRequest {
                    prompt: "x".into(),
                    scheduler: Some(ok.into()),
                    ..Default::default()
                })
                .unwrap_or_else(|e| panic!("{ok} should validate: {e}"));
        }
    }

    #[test]
    fn rejects_non_multiple_of_16() {
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "x".into(),
            width: 1023,
            ..Default::default()
        };
        let err = model.validate(&req).unwrap_err().to_string();
        assert!(err.contains("multiples of 16"));

        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised FLUX.2 bucket
        // to. Pin the value and mutation-check that a size which is a multiple of 8 (the VAE scale) but
        // not SIZE_MULTIPLE (16) is still rejected with the stride error, and an on-stride size passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let off_stride = model
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        model
            .validate(&GenerationRequest {
                prompt: "x".into(),
                width: 1024, // 64×16 — on-stride
                ..Default::default()
            })
            .unwrap();
    }

    #[test]
    fn txt2img_accepts_reference_conditioning() {
        // A `Reference` on the txt2img variant is an img2img init image (sc-2644).
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "x".into(),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: Some(0.6),
            }],
            ..Default::default()
        };
        model.validate(&req).unwrap();
    }

    #[test]
    fn txt2img_rejects_multiple_references() {
        // img2img conditions on exactly one init image; the resolver rejects more than one.
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "x".into(),
            conditioning: vec![
                Conditioning::Reference {
                    image: Image::default(),
                    strength: Some(0.6),
                },
                Conditioning::Reference {
                    image: Image::default(),
                    strength: Some(0.6),
                },
            ],
            ..Default::default()
        };
        let err = model.resolve_reference(&req).unwrap_err().to_string();
        assert!(err.contains("multiple reference images"));
    }

    #[test]
    fn edit_accepts_single_reference() {
        let model = Flux2::new_for_tests(Flux2Variant::Klein9bEdit);
        let req = GenerationRequest {
            prompt: "make it night".into(),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: None,
            }],
            ..Default::default()
        };
        model.validate(&req).unwrap();
        assert_eq!(model.collect_edit_references(&req).unwrap().len(), 1);
    }

    #[test]
    fn all_edit_variants_reject_reference_and_request_strength() {
        for (variant, img2img_id) in [
            (Flux2Variant::Klein9bEdit, FLUX2_KLEIN_9B_ID),
            (Flux2Variant::Klein9bKvEdit, FLUX2_KLEIN_9B_ID),
            (Flux2Variant::DevEdit, FLUX2_DEV_ID),
        ] {
            let model = Flux2::new_for_tests(variant);
            let reference_strength = GenerationRequest {
                prompt: "edit it".into(),
                conditioning: vec![Conditioning::Reference {
                    image: Image::default(),
                    strength: Some(0.5),
                }],
                ..Default::default()
            };
            let reference_err = model.validate(&reference_strength).unwrap_err().to_string();
            assert!(reference_err.contains(img2img_id), "got: {reference_err}");

            let request_strength = GenerationRequest {
                strength: Some(0.5),
                conditioning: vec![Conditioning::Reference {
                    image: Image::default(),
                    strength: None,
                }],
                ..reference_strength
            };
            let request_err = model.validate(&request_strength).unwrap_err().to_string();
            assert!(request_err.contains(img2img_id), "got: {request_err}");
        }
    }

    #[test]
    fn edit_accepts_multi_reference() {
        // sc-2645: N reference images via `MultiReference`, flattened in order.
        let model = Flux2::new_for_tests(Flux2Variant::Klein9bEdit);
        let req = GenerationRequest {
            prompt: "combine these".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![Image::default(), Image::default(), Image::default()],
            }],
            ..Default::default()
        };
        model.validate(&req).unwrap();
        assert_eq!(model.collect_edit_references(&req).unwrap().len(), 3);
    }

    #[test]
    fn edit_without_reference_errors() {
        let model = Flux2::new_for_tests(Flux2Variant::Klein9bEdit);
        let req = GenerationRequest {
            prompt: "make it night".into(),
            ..Default::default()
        };
        let err = model.collect_edit_references(&req).unwrap_err().to_string();
        assert!(err.contains("at least one reference image"));
    }

    #[test]
    fn edit_without_reference_rejected_at_validate() {
        // F-088: the edit variants require a reference — enforce it at `validate` (not only inside
        // `generate` via `collect_edit_references`), mirroring `Flux2DevControl::require_control_present`.
        // A non-edit variant (Klein9b txt2img) must still validate a reference-less request.
        let edit = Flux2::new_for_tests(Flux2Variant::Klein9bEdit);
        let req = GenerationRequest {
            prompt: "make it night".into(),
            ..Default::default()
        };
        let err = edit.validate(&req).unwrap_err().to_string();
        assert!(
            err.contains("at least one reference image"),
            "edit validate should reject a reference-less request, got: {err}"
        );
        // The txt2img variant tolerates no reference.
        let t2i = Flux2::new_for_tests(Flux2Variant::Klein9b);
        assert!(t2i.validate(&req).is_ok());
    }

    #[test]
    fn edit_over_cap_references_rejected() {
        // F-027: more than `MAX_EDIT_REFERENCES` refs is rejected at BOTH `validate` (up-front worker
        // rejection) and the generate-path collector; exactly the cap is accepted.
        let model = Flux2::new_for_tests(Flux2Variant::Klein9bEdit);
        let over = GenerationRequest {
            prompt: "combine these".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![Image::default(); MAX_EDIT_REFERENCES + 1],
            }],
            ..Default::default()
        };
        let err = model.validate(&over).unwrap_err().to_string();
        assert!(
            err.contains("at most 8 reference images (got 9)"),
            "validate should reject an over-cap request, got: {err}"
        );
        let err = model
            .collect_edit_references(&over)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("at most 8 reference images (got 9)"),
            "generate-path collector should reject an over-cap request, got: {err}"
        );
        // At the cap: both paths accept.
        let at_cap = GenerationRequest {
            prompt: "combine these".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![Image::default(); MAX_EDIT_REFERENCES],
            }],
            ..Default::default()
        };
        model.validate(&at_cap).unwrap();
        assert_eq!(
            model.collect_edit_references(&at_cap).unwrap().len(),
            MAX_EDIT_REFERENCES
        );
    }

    #[test]
    fn image_guidance_rejected_where_not_honored() {
        // F-036: `image_guidance` is honored ONLY on the non-kv EDIT path. A set value on txt2img or
        // the kv-edit variant is silently ignored, so validate rejects it up front; the non-kv edit
        // path accepts it (with a reference present).
        let t2i = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let t2i_req = GenerationRequest {
            prompt: "a fox".into(),
            image_guidance: Some(2.0),
            ..Default::default()
        };
        let err = t2i.validate(&t2i_req).unwrap_err().to_string();
        assert!(
            err.contains("image_guidance is not supported here"),
            "txt2img must reject image_guidance, got: {err}"
        );

        // Non-kv edit with a reference + image_guidance validates.
        let edit = Flux2::new_for_tests(Flux2Variant::Klein9bEdit);
        let edit_req = GenerationRequest {
            prompt: "make it night".into(),
            image_guidance: Some(2.5),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: None,
            }],
            ..Default::default()
        };
        assert!(
            edit.validate(&edit_req).is_ok(),
            "non-kv edit should honor image_guidance"
        );
        // The reference true-CFG with active NAG is refused before any encode.
        let nag_req = GenerationRequest {
            features: mlx_gen::gen_core::FeatureParams {
                nag: Some(mlx_gen::gen_core::NagConfig {
                    negative_prompt: "blurry".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..edit_req.clone()
        };
        assert!(matches!(
            edit.validate(&nag_req),
            Err(mlx_gen::gen_core::Error::Unsupported(message)) if message.contains("image_guidance")
        ));
        let nag_without_image_guidance = GenerationRequest {
            image_guidance: None,
            ..nag_req
        };
        assert!(edit.validate(&nag_without_image_guidance).is_ok());

        let kv_edit = Flux2::new_for_tests(Flux2Variant::Klein9bKvEdit);
        let err = kv_edit.validate(&edit_req).unwrap_err().to_string();
        assert!(
            err.contains("kv-edit variant") && err.contains("image_guidance"),
            "kv edit must reject image_guidance, got: {err}"
        );

        // A non-finite image_guidance is rejected by the shared floor's central finiteness guard
        // (F-001), even on the honoring edit path.
        let nan_req = GenerationRequest {
            image_guidance: Some(f32::NAN),
            ..edit_req
        };
        let err = edit.validate(&nan_req).unwrap_err().to_string();
        assert!(
            err.contains("image_guidance") && err.contains("finite"),
            "non-finite image_guidance must be rejected, got: {err}"
        );
    }

    #[test]
    fn klein_load_axes_preserve_supported_compositions_and_reject_ignored_fields() {
        let base = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        for provider_id in [
            FLUX2_KLEIN_9B_ID,
            FLUX2_KLEIN_9B_EDIT_ID,
            FLUX2_KLEIN_9B_KV_EDIT_ID,
        ] {
            for kind in [mlx_gen::AdapterKind::Lora, mlx_gen::AdapterKind::Lokr] {
                let spec = base
                    .clone()
                    .with_adapters(vec![mlx_gen::AdapterSpec::new(
                        "/adapter.safetensors".into(),
                        1.0,
                        kind,
                    )])
                    .with_pid(
                        WeightsSource::File("/pid.safetensors".into()),
                        WeightsSource::Dir("/gemma".into()),
                    )
                    .with_text_encoder(WeightsSource::Dir("/external-te".into()));
                validate_klein_load_axes(&spec, provider_id)
                    .unwrap_or_else(|error| panic!("{provider_id} {kind:?}: {error}"));
            }

            let mut refused = Vec::new();
            refused.push(
                base.clone()
                    .with_control(WeightsSource::File("/control.safetensors".into())),
            );
            let mut extra_control = base.clone();
            extra_control
                .extra_controls
                .push(WeightsSource::File("/extra-control.safetensors".into()));
            refused.push(extra_control);
            let mut ip = base.clone();
            ip.ip_adapter = Some(WeightsSource::File("/ip.safetensors".into()));
            refused.push(ip);
            let mut identity = base.clone();
            identity.identity = Some(mlx_gen::IdentityWeights {
                encoder: Some(WeightsSource::File("/identity.safetensors".into())),
                eva: Some(WeightsSource::File("/vision.safetensors".into())),
                face_dir: Some(WeightsSource::Dir("/face".into())),
            });
            refused.push(identity);
            refused.push(
                base.clone()
                    .with_component("unknown", WeightsSource::Dir("/component".into())),
            );
            refused.push(LoadSpec::new(WeightsSource::File(
                "/model.safetensors".into(),
            )));
            let mut precision = base.clone();
            precision.precision = Precision::Fp32;
            refused.push(precision);
            for spec in refused {
                assert!(
                    validate_klein_load_axes(&spec, provider_id).is_err(),
                    "{provider_id}"
                );
            }
        }
        assert!(validate_klein_load_axes(&base, "flux2_klein_alias").is_err());
    }

    // ---- sc-5919 FLUX.2-dev edit (DiT-concat reference conditioning) ---------------------------

    #[test]
    fn dev_edit_registered_with_edit_caps() {
        // Registered (loadable by id) with the dev-edit id + the klein edit conditioning surface.
        assert_eq!(descriptor_dev_edit().id, FLUX2_DEV_EDIT_ID);
        let caps = descriptor_dev_edit().capabilities;
        assert_eq!(
            caps.conditioning,
            vec![
                mlx_gen::ConditioningKind::Reference,
                mlx_gen::ConditioningKind::MultiReference,
            ]
        );
        // Embedded guidance (no negative/true-CFG), no KV cache, mac-only.
        assert!(
            caps.supports_guidance && !caps.supports_negative_prompt && !caps.supports_true_cfg
        );
        assert!(!caps.supports_kv_cache && caps.mac_only);
    }

    #[test]
    fn dev_edit_accepts_single_and_multi_reference() {
        let model = Flux2::new_for_tests(Flux2Variant::DevEdit);
        // Single `Reference`.
        let single = GenerationRequest {
            prompt: "make it a watercolor".into(),
            conditioning: vec![Conditioning::Reference {
                image: Image::default(),
                strength: None,
            }],
            ..Default::default()
        };
        model.validate(&single).unwrap();
        assert_eq!(model.collect_edit_references(&single).unwrap().len(), 1);
        // `MultiReference` (N images).
        let multi = GenerationRequest {
            prompt: "combine these".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![Image::default(), Image::default()],
            }],
            ..Default::default()
        };
        model.validate(&multi).unwrap();
        assert_eq!(model.collect_edit_references(&multi).unwrap().len(), 2);
    }

    #[test]
    fn dev_edit_without_reference_errors() {
        let model = Flux2::new_for_tests(Flux2Variant::DevEdit);
        let req = GenerationRequest {
            prompt: "make it night".into(),
            ..Default::default()
        };
        let err = model.collect_edit_references(&req).unwrap_err().to_string();
        assert!(err.contains("at least one reference image"));
    }

    #[test]
    fn txt2img_rejects_multi_reference() {
        // Multi-image editing belongs to the edit variant, not txt2img.
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "x".into(),
            conditioning: vec![Conditioning::MultiReference {
                images: vec![Image::default(), Image::default()],
            }],
            ..Default::default()
        };
        let err = model.validate(&req).unwrap_err().to_string();
        assert!(err.contains("conditioning"));
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn generate_without_weights_errors_not_loaded() {
        let model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        let req = GenerationRequest {
            prompt: "x".into(),
            ..Default::default()
        };
        let mut progress = |_p: Progress| {};
        let err = model.generate(&req, &mut progress).unwrap_err().to_string();
        assert!(err.contains("not loaded"));
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED model::tests::generate_without_weights_errors_not_loaded");
    }

    #[test]
    fn ids_match_expected() {
        assert_eq!(descriptor_klein_9b().id, FLUX2_KLEIN_9B_ID);
        assert_eq!(descriptor_klein_9b_edit().id, FLUX2_KLEIN_9B_EDIT_ID);
    }

    // ── sc-10840: weight-free proof that FLUX.2's dispatch retains the sealed encoder receipt in
    // both residency policies. Structural production header coverage is asserted separately; these
    // bounded fixtures keep the real seal, tokenizer binding, multimodal validation, and unchanged
    // checks without hashing logical multi-gigabyte sparse payloads.
    fn bounded_admitted_sources(
        root: &Path,
        variant: Flux2Variant,
        policy: OffloadPolicy,
    ) -> (
        LoadSpec,
        mlx_gen::gen_core::ValidatedEncoderSource,
        mlx_gen::gen_core::ValidatedEncoderSource,
    ) {
        let contract = if variant.is_dev() {
            crate::config::bounded_dev_encoder_contract()
        } else {
            crate::config::bounded_klein_encoder_contract()
        };
        if variant.is_dev() {
            gen_core_testkit::write_multimodal_encoder_contract_fixture(
                &root.join("text_encoder"),
                contract,
                crate::config::bounded_dev_vision_encoder_contract(),
            )
            .unwrap();
        } else {
            gen_core_testkit::write_encoder_contract_fixture(&root.join("text_encoder"), contract)
                .unwrap();
        }
        let spec =
            LoadSpec::new(WeightsSource::Dir(root.to_path_buf())).with_offload_policy(policy);
        let text = contract
            .source_for_load(&spec, root)
            .expect("bounded source must exercise real sealed-source admission");
        let multimodal = if variant.is_dev() {
            text.validate_vision(
                &crate::config::bounded_dev_vision_encoder_contract(),
                &contract,
            )
            .unwrap();
            text.clone()
        } else {
            text.clone()
        };
        (spec, text, multimodal)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        for variant in [Flux2Variant::Klein9b, Flux2Variant::Dev] {
            for shape in [
                mlx_gen::LoadShape::EagerMaterialization,
                mlx_gen::LoadShape::DeferredMaterialization,
            ] {
                let fixture = tempfile::tempdir().unwrap();
                let (mut spec, text, multimodal) =
                    bounded_admitted_sources(fixture.path(), variant, OffloadPolicy::Sequential);
                spec.load_shape = shape;
                let res = build_residency_from_admitted_sources(
                    variant, &spec, text, multimodal, None,
                )
                .expect(
                    "Sequential must retain every admitted source while deferring payload loads",
                );
                assert!(
                    res.is_sequential(),
                    "{} {shape:?}: Sequential policy must build a deferred residency",
                    variant.id()
                );
            }
        }
    }

    fn rewrite_tensor_shape(root: &Path, tensor: &str, first_dimension: usize) {
        use std::io::{Read as _, Seek as _, SeekFrom, Write as _};

        let path = root.join("text_encoder/model.safetensors");
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        let mut encoded_len = [0_u8; 8];
        file.read_exact(&mut encoded_len).unwrap();
        let header_len = u64::from_le_bytes(encoded_len) as usize;
        let mut encoded = vec![0_u8; header_len];
        file.read_exact(&mut encoded).unwrap();
        let mut header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&encoded).unwrap();
        let entry = header.get_mut(tensor).unwrap();
        let old_first = entry["shape"][0].as_u64().unwrap();
        let row_elements = entry["shape"].as_array().unwrap()[1..]
            .iter()
            .map(|dimension| dimension.as_u64().unwrap())
            .product::<u64>();
        let old_end = entry["data_offsets"][1].as_u64().unwrap();
        let added_bytes = (first_dimension as u64 - old_first) * row_elements * 2;
        entry["shape"][0] = serde_json::json!(first_dimension);
        entry["data_offsets"][1] = serde_json::json!(old_end + added_bytes);
        let payload_len = header
            .values()
            .filter_map(|entry| entry["data_offsets"][1].as_u64())
            .max()
            .unwrap();
        let encoded = serde_json::to_vec(&header).unwrap();
        file.set_len(0).unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&(encoded.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&encoded).unwrap();
        file.set_len(8 + encoded.len() as u64 + payload_len)
            .unwrap();
    }

    fn append_sparse_f16_tensor_to(path: &Path, name: &str, shape: &[usize]) {
        use std::io::{Read as _, Seek as _, SeekFrom, Write as _};

        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .unwrap();
        let mut encoded_len = [0_u8; 8];
        file.read_exact(&mut encoded_len).unwrap();
        let mut encoded = vec![0_u8; u64::from_le_bytes(encoded_len) as usize];
        file.read_exact(&mut encoded).unwrap();
        let mut header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&encoded).unwrap();
        let start = header
            .values()
            .filter_map(|entry| entry["data_offsets"][1].as_u64())
            .max()
            .unwrap();
        let bytes = shape
            .iter()
            .try_fold(2_u64, |bytes, dimension| {
                bytes.checked_mul(*dimension as u64)
            })
            .unwrap();
        let end = start.checked_add(bytes).unwrap();
        assert!(header
            .insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": "F16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            )
            .is_none());
        let encoded = serde_json::to_vec(&header).unwrap();
        file.seek(SeekFrom::Start(0)).unwrap();
        file.write_all(&(encoded.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&encoded).unwrap();
        file.set_len(8 + encoded.len() as u64 + end).unwrap();
    }

    #[test]
    fn dev_multimodal_contract_fails_closed_for_deferred_routes_and_public_loaders() {
        let fixture = tempfile::tempdir().unwrap();
        let language = crate::config::bounded_dev_encoder_contract();
        let vision = crate::config::bounded_dev_vision_encoder_contract();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &fixture.path().join("text_encoder"),
            language,
            vision,
        )
        .unwrap();
        let base_spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()))
            .with_offload_policy(OffloadPolicy::Sequential);
        let config_path = fixture.path().join("text_encoder/config.json");
        let valid_config = std::fs::read(&config_path).unwrap();
        let mut invalid_config: serde_json::Value = serde_json::from_slice(&valid_config).unwrap();
        invalid_config["vision_config"]["num_hidden_layers"] =
            serde_json::json!(vision.num_hidden_layers + 1);
        std::fs::write(&config_path, serde_json::to_vec(&invalid_config).unwrap()).unwrap();

        for variant in [Flux2Variant::Dev, Flux2Variant::DevEdit] {
            for shape in [
                mlx_gen::LoadShape::EagerMaterialization,
                mlx_gen::LoadShape::DeferredMaterialization,
            ] {
                let mut spec = base_spec.clone();
                spec.load_shape = shape;
                let error = build_residency(variant, &spec, language, vision)
                    .err()
                    .expect("deferred construction must still load-admit Pixtral config")
                    .to_string();
                assert!(error.contains("vision_config.num_hidden_layers"), "{error}");
            }
        }

        std::fs::write(&config_path, valid_config).unwrap();
        rewrite_tensor_shape(
            fixture.path(),
            "multi_modal_projector.linear_2.weight",
            vision.output_width + 1,
        );
        for error in [
            crate::loader::load_vision_tower_dev_with_contracts(fixture.path(), language, vision)
                .err()
                .expect("vision loader must validate the paired projector")
                .to_string(),
            crate::loader::load_multimodal_projector_dev_with_contracts(
                fixture.path(),
                language,
                vision,
            )
            .err()
            .expect("projector loader must validate its exact header")
            .to_string(),
            crate::loader::load_dev_text_encoder_group_with_contracts(
                fixture.path(),
                language,
                vision,
            )
            .err()
            .expect("group loader must validate the whole multimodal source")
            .to_string(),
        ] {
            assert!(error.contains("vision_tensor_shape"), "{error}");
            assert!(
                error.contains("multi_modal_projector.linear_2.weight"),
                "{error}"
            );
        }
    }

    #[test]
    fn dev_projection_footprints_dedup_builtin_multimodal_and_ignore_override_visuals() {
        let language = exact_encoder_header_facts(crate::config::DEV_ENCODER_CONTRACT, None);
        let multimodal = exact_dev_multimodal_header_facts();
        let projected = |id: &str, language: &[mlx_gen::gen_core::SafetensorsTensorHeader]| {
            projected_conditioning_bytes(
                crate::config::DEV_ENCODER_CONTRACT,
                language,
                None,
                (id != crate::config::FLUX2_DEV_CONTROL_ID).then_some(multimodal.as_slice()),
                id,
            )
            .unwrap()
        };
        let dev = projected(crate::config::FLUX2_DEV_ID, &language);
        let edit = projected(crate::config::FLUX2_DEV_EDIT_ID, &language);
        let control = projected(crate::config::FLUX2_DEV_CONTROL_ID, &language);
        assert_eq!(dev, edit);
        assert!(dev > control, "Dev routes add Pixtral + projector once");

        let mut complete_override = language.clone();
        complete_override.extend(multimodal.iter().cloned());
        let selected_language = crate::config::DEV_ENCODER_CONTRACT
            .materialized_dense_language_tensor_headers(&complete_override)
            .unwrap();
        assert_eq!(
            selected_language, language,
            "a complete override must project only its language constructor surface"
        );
        for id in [
            crate::config::FLUX2_DEV_ID,
            crate::config::FLUX2_DEV_EDIT_ID,
            crate::config::FLUX2_DEV_CONTROL_ID,
        ] {
            assert_eq!(
                projected(id, &language),
                projected(id, &selected_language),
                "{id}: alternate visual/projector tensors are not consumed"
            );
        }
        assert_eq!(
            dev - control,
            expected_stored_header_bytes(&multimodal),
            "builtin Pixtral + projector must be counted exactly once"
        );
        // Real registry/source selection and generic transformer/VAE accounting remain bounded in
        // `dev_estimated_fallback_projects_each_effective_language_tier_for_every_route`.
    }

    #[derive(Clone, Copy, Debug)]
    enum DevFootprintSelection {
        ComponentDir,
        ComponentFile,
        CompleteSnapshot,
    }

    fn write_tiny_component(path: &Path) {
        std::fs::create_dir_all(path).unwrap();
        let header = br#"{"probe":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend([0_u8; 2]);
        std::fs::write(path.join("model.safetensors"), bytes).unwrap();
    }

    fn dev_footprint_spec(
        fixture: &Path,
        selection: DevFootprintSelection,
        base_quant: Option<i32>,
        requested_quant: Option<Quant>,
        selected_quant: Option<i32>,
    ) -> LoadSpec {
        let language_contract = crate::config::bounded_dev_encoder_contract();
        let vision_contract = crate::config::bounded_dev_vision_encoder_contract();
        let base = fixture.join("base");
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &base.join("text_encoder"),
            language_contract,
            vision_contract,
        )
        .unwrap();
        write_tiny_component(&base.join("transformer"));
        write_tiny_component(&base.join("vae"));
        std::fs::write(
            base.join("transformer/config.json"),
            base_quant.map_or_else(
                || "{}".to_owned(),
                |bits| format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
            ),
        )
        .unwrap();

        let selected = fixture.join(format!("selected-{selection:?}"));
        let mut spec = LoadSpec::new(WeightsSource::Dir(base));
        spec.quantize = requested_quant;
        spec.text_encoder = match selection {
            DevFootprintSelection::ComponentDir => {
                gen_core_testkit::write_encoder_contract_fixture_with_quant(
                    &selected,
                    language_contract,
                    selected_quant,
                )
                .unwrap();
                Some(WeightsSource::Dir(selected))
            }
            DevFootprintSelection::ComponentFile => {
                gen_core_testkit::write_encoder_contract_fixture_with_quant(
                    &selected,
                    language_contract,
                    selected_quant,
                )
                .unwrap();
                Some(WeightsSource::File(selected.join("model.safetensors")))
            }
            DevFootprintSelection::CompleteSnapshot => {
                gen_core_testkit::write_encoder_contract_fixture_with_quant(
                    &selected.join("text_encoder"),
                    language_contract,
                    selected_quant,
                )
                .unwrap();
                Some(WeightsSource::Dir(selected))
            }
        };
        spec
    }

    fn klein_footprint_spec(
        fixture: &Path,
        selection: DevFootprintSelection,
        base_quant: Option<i32>,
        requested_quant: Option<Quant>,
        selected_quant: Option<i32>,
    ) -> LoadSpec {
        let contract = crate::config::bounded_klein_encoder_contract();
        let base = fixture.join("base");
        gen_core_testkit::write_encoder_contract_fixture_with_quant(
            &base.join("text_encoder"),
            contract,
            None,
        )
        .unwrap();
        write_tiny_component(&base.join("transformer"));
        write_tiny_component(&base.join("vae"));
        std::fs::write(
            base.join("transformer/config.json"),
            base_quant.map_or_else(
                || "{}".to_owned(),
                |bits| format!(r#"{{"quantization":{{"bits":{bits},"group_size":64}}}}"#),
            ),
        )
        .unwrap();

        let selected = fixture.join(format!("selected-{selection:?}"));
        let mut spec = LoadSpec::new(WeightsSource::Dir(base));
        spec.quantize = requested_quant;
        spec.text_encoder = match selection {
            DevFootprintSelection::ComponentDir => {
                gen_core_testkit::write_encoder_contract_fixture_with_quant(
                    &selected,
                    contract,
                    selected_quant,
                )
                .unwrap();
                Some(WeightsSource::Dir(selected))
            }
            DevFootprintSelection::ComponentFile => {
                gen_core_testkit::write_encoder_contract_fixture_with_quant(
                    &selected,
                    contract,
                    selected_quant,
                )
                .unwrap();
                Some(WeightsSource::File(selected.join("model.safetensors")))
            }
            DevFootprintSelection::CompleteSnapshot => {
                gen_core_testkit::write_encoder_contract_fixture_with_quant(
                    &selected.join("text_encoder"),
                    contract,
                    selected_quant,
                )
                .unwrap();
                Some(WeightsSource::Dir(selected))
            }
        };
        spec
    }

    fn exact_encoder_header_facts(
        contract: mlx_gen::gen_core::EncoderContract,
        packed_bits: Option<i32>,
    ) -> Vec<mlx_gen::gen_core::SafetensorsTensorHeader> {
        gen_core_testkit::encoder_contract_fixture_tensor_headers(contract, packed_bits).unwrap()
    }

    fn exact_dev_multimodal_header_facts() -> Vec<mlx_gen::gen_core::SafetensorsTensorHeader> {
        crate::config::DEV_VISION_ENCODER_CONTRACT
            .expected_headers()
            .unwrap()
            .into_iter()
            .map(|(name, shape)| {
                let data_bytes = shape
                    .iter()
                    .try_fold(2_u64, |bytes, &dimension| {
                        bytes.checked_mul(dimension as u64)
                    })
                    .unwrap();
                mlx_gen::gen_core::SafetensorsTensorHeader {
                    name,
                    dtype: mlx_gen::gen_core::weightsmeta::Dtype::F16,
                    shape,
                    data_bytes,
                }
            })
            .collect()
    }

    fn expected_stored_header_bytes(headers: &[mlx_gen::gen_core::SafetensorsTensorHeader]) -> u64 {
        mlx_gen::asset_facts::projected_tensor_headers_bytes(headers, |_| {
            mlx_gen::asset_facts::ResidentProjection::Stored
        })
        .unwrap()
    }

    fn expected_dev_language_bytes(
        headers: &[mlx_gen::gen_core::SafetensorsTensorHeader],
        bits: Option<i32>,
    ) -> u64 {
        mlx_gen::asset_facts::projected_tensor_headers_bytes(headers, |tensor| {
            if let Some(bits) = bits.filter(|_| {
                tensor
                    .name
                    .strip_suffix(".weight")
                    .is_some_and(crate::convert::is_te_quant_target)
            }) {
                mlx_gen::asset_facts::ResidentProjection::GroupQuantized {
                    bits,
                    group_size: 64,
                }
            } else {
                mlx_gen::asset_facts::ResidentProjection::Stored
            }
        })
        .unwrap()
    }

    fn projected_conditioning_from_exact_facts(
        contract: mlx_gen::gen_core::EncoderContract,
        headers: &[mlx_gen::gen_core::SafetensorsTensorHeader],
        packed_bits: Option<i32>,
        expected_bits: Option<i32>,
        multimodal: Option<&[mlx_gen::gen_core::SafetensorsTensorHeader]>,
        provider_id: &str,
    ) -> mlx_gen::gen_core::Result<u64> {
        let action = mlx_gen::gen_core::resolve_encoder_load_time_quant_bits(
            packed_bits,
            expected_bits,
            provider_id,
        )?;
        projected_conditioning_bytes(contract, headers, action, multimodal, provider_id)
    }

    fn bounded_component_footprint_for(
        variant: Flux2Variant,
        provider_id: &str,
        include_builtin_multimodal: bool,
        spec: &LoadSpec,
    ) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
        let language_contract = if variant.is_dev() {
            crate::config::bounded_dev_encoder_contract()
        } else {
            crate::config::bounded_klein_encoder_contract()
        };
        klein_inventory_for(variant, spec)?;
        component_footprint_for_with_contracts(
            variant,
            provider_id,
            include_builtin_multimodal,
            spec,
            language_contract,
            crate::config::bounded_dev_encoder_contract(),
            crate::config::bounded_dev_vision_encoder_contract(),
        )
    }

    fn bounded_dev_control_registry_footprint(
        spec: &LoadSpec,
    ) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
        bounded_component_footprint_for(
            Flux2Variant::Dev,
            crate::config::FLUX2_DEV_CONTROL_ID,
            false,
            spec,
        )
    }

    fn bounded_dev_control_registry() -> mlx_gen::gen_core::ProviderRegistry {
        let mut registration = crate::model_control::DEV_CONTROL_REGISTRATION;
        registration.footprint = Some(bounded_dev_control_registry_footprint);
        mlx_gen::gen_core::ProviderRegistryBuilder::new()
            .register_generator(registration)
            .build()
            .unwrap()
    }

    #[test]
    fn production_registry_keeps_every_flux2_footprint_callback_mapping() {
        type FootprintCallback =
            fn(&LoadSpec) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes>;

        let registry = crate::provider_registry().unwrap();
        let mappings: [(&str, FootprintCallback); 6] = [
            (FLUX2_KLEIN_9B_ID, component_footprint),
            (FLUX2_KLEIN_9B_EDIT_ID, klein_edit_component_footprint),
            (
                crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
                klein_kv_edit_component_footprint,
            ),
            (FLUX2_DEV_ID, dev_component_footprint),
            (FLUX2_DEV_EDIT_ID, dev_edit_component_footprint),
            (
                crate::config::FLUX2_DEV_CONTROL_ID,
                dev_control_component_footprint,
            ),
        ];

        for (provider_id, expected) in mappings {
            let registration = registry
                .generators()
                .find(|registration| (registration.descriptor)().id == provider_id)
                .unwrap_or_else(|| panic!("missing production registration for {provider_id}"));
            let actual = registration
                .footprint
                .unwrap_or_else(|| panic!("{provider_id} must declare a footprint callback"));
            assert!(
                std::ptr::fn_addr_eq(actual, expected),
                "{provider_id} is wired to the wrong production footprint callback"
            );
        }
    }

    #[test]
    fn dev_estimated_fallback_projects_each_effective_language_tier_for_every_route() {
        let language_headers =
            exact_encoder_header_facts(crate::config::DEV_ENCODER_CONTRACT, None);
        let multimodal_headers = exact_dev_multimodal_header_facts();
        for (quant, bits) in [(Quant::Q4, 4), (Quant::Q8, 8)] {
            let language = expected_dev_language_bytes(&language_headers, Some(bits));
            let multimodal = expected_stored_header_bytes(&multimodal_headers);
            for id in [
                FLUX2_DEV_ID,
                FLUX2_DEV_EDIT_ID,
                crate::config::FLUX2_DEV_CONTROL_ID,
            ] {
                let include_multimodal = id != crate::config::FLUX2_DEV_CONTROL_ID;
                let footprint = projected_conditioning_from_exact_facts(
                    crate::config::DEV_ENCODER_CONTRACT,
                    &language_headers,
                    None,
                    Some(bits),
                    include_multimodal.then_some(multimodal_headers.as_slice()),
                    id,
                )
                .unwrap();
                let expected = if id == crate::config::FLUX2_DEV_CONTROL_ID {
                    language
                } else {
                    language + multimodal
                };
                assert_eq!(footprint, expected, "{quant:?}/Q{bits} {id}");
            }
            assert!(
                expected_stored_header_bytes(&language_headers) > language,
                "the registry estimate must replace raw shards with the effective language projection"
            );
        }

        // This bounded ComponentFile smoke retains real selected-source admission and generic
        // transformer/VAE accounting. Requested-vs-prepacked base-tier resolution is independently
        // covered by
        // `dev_loaded_and_registered_safety_use_the_effective_transformer_tier` and the control
        // module's corresponding registration test. Keep only distinct projection facts above.
        let tmp = tempfile::tempdir().unwrap();
        let spec = dev_footprint_spec(
            tmp.path(),
            DevFootprintSelection::ComponentFile,
            None,
            Some(Quant::Q4),
            None,
        );
        let generic_stored = mlx_gen::PerComponentBytes::from_spec_subdirs(
            &spec,
            &["text_encoder"],
            &["transformer"],
            &["vae"],
        )
        .unwrap();
        let bounded_language_contract = crate::config::bounded_dev_encoder_contract();
        let bounded_language = exact_encoder_header_facts(bounded_language_contract, None);
        let footprint = bounded_dev_control_registry()
            .footprint(crate::config::FLUX2_DEV_CONTROL_ID, &spec)
            .unwrap()
            .expect("the bounded public registration must expose its footprint callback");
        assert_eq!(
            footprint.text_encoder,
            projected_conditioning_from_exact_facts(
                bounded_language_contract,
                &bounded_language,
                None,
                Some(4),
                None,
                crate::config::FLUX2_DEV_CONTROL_ID,
            )
            .unwrap(),
        );
        assert_eq!(footprint.dit, generic_stored.dit);
        assert_eq!(footprint.vae, generic_stored.vae);
    }

    #[test]
    fn dev_estimated_fallback_preserves_matching_packs_rejects_mismatches_and_keeps_klein_stored() {
        let multimodal_headers = exact_dev_multimodal_header_facts();
        let klein_headers = exact_encoder_header_facts(crate::config::KLEIN_ENCODER_CONTRACT, None);
        for bits in [4, 8] {
            let matching_headers =
                exact_encoder_header_facts(crate::config::DEV_ENCODER_CONTRACT, Some(bits));
            let mismatched_bits = if bits == 4 { 8 } else { 4 };
            let mismatched_headers = exact_encoder_header_facts(
                crate::config::DEV_ENCODER_CONTRACT,
                Some(mismatched_bits),
            );
            for id in [
                FLUX2_DEV_ID,
                FLUX2_DEV_EDIT_ID,
                crate::config::FLUX2_DEV_CONTROL_ID,
            ] {
                let multimodal = (id != crate::config::FLUX2_DEV_CONTROL_ID)
                    .then_some(multimodal_headers.as_slice());
                let matching = projected_conditioning_from_exact_facts(
                    crate::config::DEV_ENCODER_CONTRACT,
                    &matching_headers,
                    Some(bits),
                    Some(bits),
                    multimodal,
                    id,
                )
                .unwrap();
                assert_eq!(
                    matching,
                    expected_stored_header_bytes(&matching_headers)
                        + multimodal.map_or(0, expected_stored_header_bytes),
                    "matching Q{bits} {id}"
                );
                let error = projected_conditioning_from_exact_facts(
                    crate::config::DEV_ENCODER_CONTRACT,
                    &mismatched_headers,
                    Some(mismatched_bits),
                    Some(bits),
                    multimodal,
                    id,
                )
                .unwrap_err()
                .to_string();
                assert!(
                    error.contains("pre-quantized") && error.contains("model policy"),
                    "Q{bits} {id}: {error}"
                );
                assert!(
                    error.contains(id),
                    "route-specific fallback error branding for {id}: {error}"
                );
            }

            for route in [
                FLUX2_KLEIN_9B_ID,
                FLUX2_KLEIN_9B_EDIT_ID,
                crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
            ] {
                assert_eq!(
                    projected_conditioning_from_exact_facts(
                        crate::config::KLEIN_ENCODER_CONTRACT,
                        &klein_headers,
                        None,
                        None,
                        None,
                        route,
                    )
                    .unwrap(),
                    expected_stored_header_bytes(&klein_headers),
                    "Klein {route} keeps its selected Qwen bytes Stored despite Q{bits} request"
                );
            }
        }

        // Bound the real packed-source rejection to one component-directory receipt. The complete
        // route × tier branding matrix above uses the same production resolver without repeatedly
        // SHA-reading sparse logical payloads.
        let mismatch_tmp = tempfile::tempdir().unwrap();
        let mismatch = dev_footprint_spec(
            mismatch_tmp.path(),
            DevFootprintSelection::ComponentDir,
            Some(4),
            None,
            Some(8),
        );
        let error = bounded_component_footprint_for(
            Flux2Variant::DevEdit,
            FLUX2_DEV_EDIT_ID,
            true,
            &mismatch,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(FLUX2_DEV_EDIT_ID)
                && error.contains("pre-quantized")
                && error.contains("model policy"),
            "{error}"
        );
    }

    /// sc-22727: Klein admits its Qwen3 tower exactly as stored. Dense facts price dense with no
    /// load-time fold; packed facts price their stored packed bytes only at the transformer's own
    /// tier. A packed encoder over a dense (bf16) transformer, or at the other packed tier, is
    /// refused rather than silently served above or below the whole-pipeline tier.
    #[test]
    fn klein_projection_policy_prices_language_as_stored_and_rejects_off_tier_packing() {
        let routes = [
            FLUX2_KLEIN_9B_ID,
            FLUX2_KLEIN_9B_EDIT_ID,
            crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
        ];
        let dense_headers = exact_encoder_header_facts(crate::config::KLEIN_ENCODER_CONTRACT, None);
        let expected_dense = expected_stored_header_bytes(&dense_headers);

        for route in routes {
            assert_eq!(
                projected_conditioning_from_exact_facts(
                    crate::config::KLEIN_ENCODER_CONTRACT,
                    &dense_headers,
                    None,
                    None,
                    None,
                    route,
                )
                .unwrap(),
                expected_dense,
                "dense {route}"
            );
            for packed_bits in [4, 8] {
                let headers = exact_encoder_header_facts(
                    crate::config::KLEIN_ENCODER_CONTRACT,
                    Some(packed_bits),
                );
                let expected_packed = expected_stored_header_bytes(&headers);
                assert!(expected_packed < expected_dense, "Q{packed_bits} {route}");
                assert_eq!(
                    projected_conditioning_from_exact_facts(
                        crate::config::KLEIN_ENCODER_CONTRACT,
                        &headers,
                        Some(packed_bits),
                        Some(packed_bits),
                        None,
                        route,
                    )
                    .unwrap(),
                    expected_packed,
                    "packed Q{packed_bits} at tier {route}"
                );
                let other_bits = if packed_bits == 4 { 8 } else { 4 };
                for expected_bits in [None, Some(other_bits)] {
                    let error = projected_conditioning_from_exact_facts(
                        crate::config::KLEIN_ENCODER_CONTRACT,
                        &headers,
                        Some(packed_bits),
                        expected_bits,
                        None,
                        route,
                    )
                    .unwrap_err()
                    .to_string();
                    assert!(
                        error.contains(route)
                            && error.contains("pre-quantized")
                            && error.contains("model policy"),
                        "packed Q{packed_bits} against {expected_bits:?} {route}: {error}"
                    );
                }
            }
        }

        // The registry seam feeds selected-source quantization evidence into the same policy: a
        // complete-snapshot Q4 encoder over a Q4 base prices as stored, and the same encoder over
        // a Q8 base is refused.
        let matched_tmp = tempfile::tempdir().unwrap();
        let matched = klein_footprint_spec(
            matched_tmp.path(),
            DevFootprintSelection::CompleteSnapshot,
            Some(4),
            None,
            Some(4),
        );
        let footprint = bounded_component_footprint_for(
            Flux2Variant::Klein9bKvEdit,
            crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
            false,
            &matched,
        )
        .unwrap();
        assert!(footprint.text_encoder > 0);

        let mismatched_tmp = tempfile::tempdir().unwrap();
        let mismatched = klein_footprint_spec(
            mismatched_tmp.path(),
            DevFootprintSelection::CompleteSnapshot,
            Some(8),
            None,
            Some(4),
        );
        let error = bounded_component_footprint_for(
            Flux2Variant::Klein9bKvEdit,
            crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID,
            false,
            &mismatched,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains(crate::config::FLUX2_KLEIN_9B_KV_EDIT_ID)
                && error.contains("pre-quantized")
                && error.contains("model policy"),
            "{error}"
        );
    }

    #[test]
    fn registry_footprint_excludes_unrelated_loaded_layer_namespace_tensors() {
        let headers = exact_encoder_header_facts(crate::config::KLEIN_ENCODER_CONTRACT, None);
        let selected = crate::config::KLEIN_ENCODER_CONTRACT
            .materialized_dense_language_tensor_headers(&headers)
            .unwrap();
        let baseline = projected_conditioning_bytes(
            crate::config::KLEIN_ENCODER_CONTRACT,
            &selected,
            None,
            None,
            FLUX2_KLEIN_9B_ID,
        )
        .unwrap();

        let mut with_unused = headers;
        with_unused.push(mlx_gen::gen_core::SafetensorsTensorHeader {
            name: "model.layers.0.unused_projection.weight".into(),
            dtype: mlx_gen::gen_core::weightsmeta::Dtype::F16,
            shape: vec![257],
            data_bytes: 514,
        });
        let selected_with_unused = crate::config::KLEIN_ENCODER_CONTRACT
            .materialized_dense_language_tensor_headers(&with_unused)
            .unwrap();
        assert_eq!(selected_with_unused, selected);
        assert_eq!(
            projected_conditioning_bytes(
                crate::config::KLEIN_ENCODER_CONTRACT,
                &selected_with_unused,
                None,
                None,
                FLUX2_KLEIN_9B_ID,
            )
            .unwrap(),
            baseline,
            "a valid but unconsumed tensor sharing a loaded-layer prefix must not affect staged-fit bytes"
        );

        // Retain one real dense builtin source receipt; the unused-namespace contrast above is pure
        // because its subject is the contract's exact materialized-name projection.
        let fixture = tempfile::tempdir().unwrap();
        let bounded_contract = crate::config::bounded_klein_encoder_contract();
        gen_core_testkit::write_encoder_contract_fixture_with_quant(
            &fixture.path().join("text_encoder"),
            bounded_contract,
            None,
        )
        .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(fixture.path().to_path_buf()));
        let bounded_headers = exact_encoder_header_facts(bounded_contract, None);
        let bounded_baseline = expected_stored_header_bytes(&bounded_headers);
        assert_eq!(
            bounded_component_footprint_for(
                Flux2Variant::Klein9b,
                crate::config::FLUX2_KLEIN_9B_ID,
                false,
                &spec,
            )
            .unwrap()
            .text_encoder,
            bounded_baseline
        );
    }

    #[derive(Clone, Copy, Debug)]
    enum DevEncoderSelection {
        Builtin,
        ComponentDir,
        ComponentFile,
        CompleteSnapshot,
    }

    fn dev_encoder_spec_with_sidecars(
        fixture: &Path,
        contract: mlx_gen::gen_core::EncoderContract,
        bits: i32,
        selection: DevEncoderSelection,
        sidecars: &[&str],
    ) -> LoadSpec {
        let base = fixture.join("base");
        let selected = fixture.join("selected");
        let selected_root = match selection {
            DevEncoderSelection::Builtin => base.join("text_encoder"),
            DevEncoderSelection::ComponentDir | DevEncoderSelection::ComponentFile => {
                gen_core_testkit::write_encoder_contract_fixture(
                    &base.join("text_encoder"),
                    contract,
                )
                .unwrap();
                selected.clone()
            }
            DevEncoderSelection::CompleteSnapshot => {
                gen_core_testkit::write_encoder_contract_fixture(
                    &base.join("text_encoder"),
                    contract,
                )
                .unwrap();
                selected.join("text_encoder")
            }
        };
        gen_core_testkit::write_encoder_contract_fixture_with_quant(
            &selected_root,
            contract,
            Some(bits),
        )
        .unwrap();
        for sidecar in sidecars {
            append_sparse_f16_tensor_to(
                &selected_root.join("model.safetensors"),
                &format!("language_model.lm_head.{sidecar}"),
                &[1],
            );
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(base));
        spec.text_encoder = match selection {
            DevEncoderSelection::Builtin => None,
            DevEncoderSelection::ComponentDir => Some(WeightsSource::Dir(selected_root)),
            DevEncoderSelection::ComponentFile => {
                Some(WeightsSource::File(selected_root.join("model.safetensors")))
            }
            DevEncoderSelection::CompleteSnapshot => Some(WeightsSource::Dir(selected)),
        };
        spec
    }

    #[test]
    fn packed_dev_rejects_lm_head_sidecars_on_every_selection_surface() {
        let contract = crate::config::bounded_dev_encoder_contract();
        for bits in [4, 8] {
            for selection in [
                DevEncoderSelection::Builtin,
                DevEncoderSelection::ComponentDir,
                DevEncoderSelection::ComponentFile,
                DevEncoderSelection::CompleteSnapshot,
            ] {
                for sidecars in [&["scales"][..], &["biases"][..], &["scales", "biases"][..]] {
                    let fixture = tempfile::tempdir().unwrap();
                    let spec = dev_encoder_spec_with_sidecars(
                        fixture.path(),
                        contract,
                        bits,
                        selection,
                        sidecars,
                    );
                    let base = mlx_gen::require_base_snapshot(&spec, FLUX2_DEV_ID).unwrap();
                    let error = contract
                        .source_for_load(&spec, base)
                        .expect_err("Dev's dense LM head must reject every packed sidecar")
                        .to_string();
                    assert!(
                        error.contains("language_model.lm_head")
                            && (error.contains("packed_surface")
                                || error.contains("packed_components")),
                        "Q{bits} {selection:?} {sidecars:?}: {error}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_dev_materialized_surface_keeps_the_dense_lm_head_only() {
        let mut expected_matrix_bases = std::collections::BTreeSet::from([
            "language_model.model.embed_tokens".to_owned(),
            "language_model.lm_head".to_owned(),
        ]);
        for layer in 0..crate::config::DEV_ENCODER_CONTRACT.loaded_hidden_layers {
            for suffix in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                expected_matrix_bases
                    .insert(format!("language_model.model.layers.{layer}.{suffix}"));
            }
        }

        for bits in [4, 8] {
            let headers =
                exact_encoder_header_facts(crate::config::DEV_ENCODER_CONTRACT, Some(bits));
            let names = headers
                .iter()
                .map(|header| header.name.clone())
                .collect::<std::collections::BTreeSet<_>>();
            assert!(names.contains("language_model.lm_head.weight"));
            assert!(!names.contains("language_model.lm_head.scales"));
            assert!(!names.contains("language_model.lm_head.biases"));
            let lm_head = headers
                .iter()
                .find(|header| header.name == "language_model.lm_head.weight")
                .unwrap();
            assert_eq!(lm_head.dtype, mlx_gen::gen_core::weightsmeta::Dtype::F16);
            assert_eq!(
                lm_head.shape,
                [
                    crate::config::DEV_ENCODER_CONTRACT.vocab_size,
                    crate::config::DEV_ENCODER_CONTRACT.hidden_size,
                ]
            );

            let actual_matrix_bases = names
                .iter()
                .filter_map(|name| {
                    name.strip_suffix(".weight")
                        .or_else(|| name.strip_suffix(".scales"))
                        .or_else(|| name.strip_suffix(".biases"))
                })
                .filter(|base| {
                    base.ends_with("embed_tokens")
                        || base.ends_with("lm_head")
                        || [
                            "q_proj",
                            "k_proj",
                            "v_proj",
                            "o_proj",
                            "gate_proj",
                            "up_proj",
                            "down_proj",
                        ]
                        .iter()
                        .any(|suffix| base.ends_with(suffix))
                })
                .map(str::to_owned)
                .collect::<std::collections::BTreeSet<_>>();
            assert_eq!(actual_matrix_bases, expected_matrix_bases);
        }

        // One real packed OverrideFile receipt proves the validated-source materialization matches
        // the exact Q4 facts shared with the sparse writer. Q8 differs only in the in-memory packed
        // shapes and is covered above without another production-sized acquisition hash.
        let fixture = tempfile::tempdir().unwrap();
        let bounded_contract = crate::config::bounded_dev_encoder_contract();
        let spec = dev_encoder_spec_with_sidecars(
            fixture.path(),
            bounded_contract,
            4,
            DevEncoderSelection::ComponentFile,
            &[],
        );
        let base = mlx_gen::require_base_snapshot(&spec, FLUX2_DEV_ID).unwrap();
        let selected = bounded_contract.source_for_load(&spec, base).unwrap();
        let actual = selected
            .materialized_language_tensor_headers(&bounded_contract)
            .unwrap()
            .into_iter()
            .map(|header| (header.name, header.dtype, header.shape, header.data_bytes))
            .collect::<std::collections::BTreeSet<_>>();
        let expected = exact_encoder_header_facts(bounded_contract, Some(4))
            .into_iter()
            .map(|header| (header.name, header.dtype, header.shape, header.data_bytes))
            .collect::<std::collections::BTreeSet<_>>();
        assert_eq!(actual, expected);

        let runtime = [
            // The decoder block's projections are constructed by `mlx_llm::CausalLm`.
            include_str!("../../../../llm/mlx-llm/src/models/llama.rs"),
            include_str!("text_encoder/encoder.rs"),
            include_str!("text_encoder/mod.rs"),
        ]
        .join("\n");
        for suffix in [
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "o_proj.weight",
            "gate_proj.weight",
            "up_proj.weight",
            "down_proj.weight",
            "embed_tokens",
            "lm_head.weight",
        ] {
            assert!(
                runtime.contains(suffix),
                "contract matrix surface has no matching runtime constructor for {suffix}"
            );
        }
    }

    #[test]
    fn build_residency_resident_enters_payload_bracket_after_admission() {
        for variant in [Flux2Variant::Klein9b, Flux2Variant::Dev] {
            let fixture = tempfile::tempdir().unwrap();
            let (spec, text_encoder_source, multimodal_encoder_source) =
                bounded_admitted_sources(fixture.path(), variant, OffloadPolicy::Resident);

            std::fs::write(
                fixture
                    .path()
                    .join("text_encoder/added-after-admission.safetensors"),
                [],
            )
            .unwrap();
            let err = build_residency_from_admitted_sources(
                variant,
                &spec,
                text_encoder_source,
                multimodal_encoder_source,
                None,
            )
            .err()
            .expect("Resident must immediately enter the admitted payload-load bracket");
            let msg = err.to_string();
            assert!(
                msg.contains("shard inventory changed after validation"),
                "{}: expected the eager payload bracket to detect the post-admission mutation: {msg}",
                variant.id()
            );
        }
    }
}

fn flux2_pag_step_index_for_eval(
    canonical_solver: mlx_gen::gen_core::sampling::Solver,
    eval_idx: &mut usize,
    total_steps: usize,
    low_res_plan: Option<mlx_gen::gen_core::ResolvedLowResStartPlan>,
    phase0_tokens: usize,
    latent_tokens: usize,
) -> usize {
    let candidate_step =
        mlx_gen::gen_core::sampling::step_index_for_eval(canonical_solver, *eval_idx, total_steps);
    let is_boundary_endpoint_eval =
        low_res_plan.is_some_and(|lr| latent_tokens == phase0_tokens && candidate_step >= lr.k);
    if is_boundary_endpoint_eval {
        low_res_plan.map_or(candidate_step, |lr| lr.k)
    } else {
        *eval_idx += 1;
        candidate_step
    }
}

fn observe_enhancement_outcome(outcome: &str, caption: &str) {
    use sha2::{Digest, Sha256};
    mlx_gen::image_execution::policy(
        "flux2.prompt_enhancement_outcome",
        serde_json::json!({
            "outcome": outcome,
            "effective_caption_sha256": format!("{:x}", Sha256::digest(caption.as_bytes())),
        }),
    );
}

#[cfg(test)]
mod execution_policy_tests {
    use super::*;

    fn capture(observe: impl FnOnce()) -> mlx_gen::gen_core::generator::ExecutionIdentity {
        let descriptor = descriptor_dev();
        mlx_gen::image_execution::complete_image_attempt(
            &descriptor,
            &mlx_gen::CancelFlag::new(),
            || {
                mlx_gen::image_execution::policy_debug("test.output", &"rgb8");
                observe();
                mlx_gen::image_execution::sampled_native(
                    "test-metadata",
                    "resolved-sigmas",
                    mlx_rs::Dtype::Float32,
                    &[1.0, 0.5, 0.0],
                    17,
                );
                Ok(mlx_gen::GenerationOutput::Images(vec![mlx_gen::Image {
                    width: 1,
                    height: 1,
                    pixels: vec![0, 0, 0],
                }]))
            },
        )
        .unwrap()
        .execution
    }

    #[test]
    fn execution_enhancement_distinguishes_absence_fallback_and_effective_caption() {
        let absent = capture(|| observe_enhancement_outcome("absent", "cat"));
        let fallback = capture(|| observe_enhancement_outcome("unsupported_variant", "cat"));
        let enhanced = capture(|| observe_enhancement_outcome("enhanced", "striped cat"));
        let other = capture(|| observe_enhancement_outcome("enhanced", "tabby cat"));
        let quality = |report: &mlx_gen::gen_core::generator::ExecutionIdentity| {
            report.resolved().unwrap().quality_policy.clone()
        };
        assert_ne!(quality(&absent), quality(&fallback));
        assert_ne!(quality(&fallback), quality(&enhanced));
        assert_ne!(quality(&enhanced), quality(&other));
    }

    #[test]
    fn generate_planned_activates_armed_sc20686_observer() {
        let dir = tempfile::tempdir().unwrap();
        let snapshot_root = dir.path().join("snapshot");
        std::fs::create_dir_all(&snapshot_root).unwrap();
        std::fs::write(snapshot_root.join("config.json"), b"{}").unwrap();
        std::fs::write(
            snapshot_root.join(".snapshot-revision"),
            b"fedcba9876543210fedcba9876543210fedcba98",
        )
        .unwrap();
        let events_path = dir.path().join("sc20686-events.jsonl");

        let mut model = Flux2::new_for_tests(Flux2Variant::Klein9b);
        model.loaded_spec = LoadSpec::new(WeightsSource::Dir(snapshot_root));
        let req = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 512,
            height: 512,
            steps: Some(4),
            ..Default::default()
        };
        let plan = compile_trajectory_for(Flux2Variant::Klein9b, &req)
            .unwrap()
            .bind_load(&model.loaded_spec);
        let _armed = mlx_gen::sc20686::request_output(
            events_path.clone(),
            "0123456789abcdef0123456789abcdef01234567",
            "resident",
        )
        .unwrap()
        .arm();

        let err = model
            .generate_planned_with_memory_execution(&req, &plan, None, None, &mut |_| {})
            .unwrap_err()
            .to_string();
        assert!(err.contains("not loaded"), "unexpected error: {err}");
        let events = std::fs::read_to_string(&events_path).expect(
            "generate_planned_with_memory_execution must activate the armed SC-20686 session and write events",
        );
        assert!(
            events.contains("\"phase\":\"phase-window\"")
                && events.contains("\"operation\":\"encode\"")
                && events.contains("\"operation\":\"release-remnant\""),
            "expected SC-20686 events in output, got: {events}"
        );
    }

    #[test]
    fn low_res_start_boundary_evaluation_does_not_shift_pag_step_counter() {
        let desc = descriptor_klein_9b();
        let req = GenerationRequest {
            prompt: "a lighthouse".into(),
            width: 1024,
            height: 1024,
            steps: Some(8),
            sampler: Some("euler".into()),
            features: mlx_gen::gen_core::FeatureParams {
                pag: Some(mlx_gen::gen_core::PagConfig {
                    scale: 1.5,
                    start: Some(0.0),
                    stop: Some(0.625),
                    ..Default::default()
                }),
                low_res_start: Some(mlx_gen::gen_core::LowResStartSpec::new(4, Some(0.5))),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = compile_trajectory_for(Flux2Variant::Klein9b, &req).unwrap();
        let low_res_plan = plan.low_res_start().copied();
        assert_eq!(
            low_res_plan.map(|lr| lr.estimate_source),
            Some(mlx_gen::gen_core::EstimateSource::EndpointEvaluation)
        );
        let pag = desc
            .capabilities
            .resolve_pag(Flux2Variant::Klein9b.id(), &req)
            .unwrap()
            .expect("pag resolved");
        let total_steps = plan.executed_steps();
        assert_eq!(total_steps, 8);
        let phase0_tokens = plan.phase_packed_tokens(0);
        let phase1_tokens = plan.phase_packed_tokens(1);
        assert_ne!(phase0_tokens, phase1_tokens);

        for sampler_name in ["euler", "euler_ancestral"] {
            let solver = mlx_gen::gen_core::sampling::canonical_solver_or_euler(Some(sampler_name));
            let mut eval_idx = 0usize;
            let phase0_steps: Vec<usize> = (0..4)
                .map(|_| {
                    flux2_pag_step_index_for_eval(
                        solver,
                        &mut eval_idx,
                        total_steps,
                        low_res_plan,
                        phase0_tokens,
                        phase0_tokens,
                    )
                })
                .collect();
            assert_eq!(phase0_steps, vec![0, 1, 2, 3]);
            let boundary_step = flux2_pag_step_index_for_eval(
                solver,
                &mut eval_idx,
                total_steps,
                low_res_plan,
                phase0_tokens,
                phase0_tokens,
            );
            assert_eq!(boundary_step, 4);
            assert_eq!(eval_idx, 4);
            let phase1_steps: Vec<(usize, bool)> = (4..8)
                .map(|_| {
                    let step_idx = flux2_pag_step_index_for_eval(
                        solver,
                        &mut eval_idx,
                        total_steps,
                        low_res_plan,
                        phase0_tokens,
                        phase1_tokens,
                    );
                    (step_idx, pag.step_scale(step_idx, total_steps) > 0.0)
                })
                .collect();
            assert_eq!(
                phase1_steps,
                vec![(4, true), (5, false), (6, false), (7, false)]
            );
        }
    }
}
