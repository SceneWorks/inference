//! Chroma provider registration + txt2img generation (sc-3839).
//!
//! Reuses the flux flow-match machinery (`build_linear_sigmas` for the raw `linspace(1,1/N,N)`;
//! `create_noise`/`unpack_latents`; the shared AutoencoderKL `Vae::decode`) and the core
//! `FlowMatchSampler` (Euler `x + v·Δσ`, `timestep(t)=σ`). Chroma's scheduler is **static-shift**
//! (`use_dynamic_shifting=false`, `σ' = shift·σ/(1+(shift-1)·σ)`), NOT FLUX's resolution-dependent
//! exp-shift, so the shift is applied here (see [`denoise`](Chroma::denoise)).
//! Chroma-specific: T5-only masked encode (sc-3838), the per-step **true CFG** (`neg + g·(pos−neg)`),
//! and the full-sequence MMDiT mask (text mask ++ image ones). The transformer runs f32 activations
//! over the bf16 weights (mlx promotes), matching a diffusers-bf16→f32 reference.
//!
//! Component residency (epic 10834; sc-10840): under [`OffloadPolicy::Sequential`] the T5-XXL text
//! encoder is dropped after the prompt encode so peak unified memory is bounded to
//! `max(T5, DiT+VAE)` instead of the sum; the default [`OffloadPolicy::Resident`] holds every
//! component warm and is byte-for-byte the pre-seam path. The staged encode → drop-T5 → denoise →
//! decode lifecycle is driven by the shared [`mlx_gen::Residency`] seam.

use mlx_gen::array::scalar;
use mlx_gen::attention::AttentionPlan;
use mlx_gen::image::decoded_to_image;
use mlx_gen::tokenizer::TextTokenizer;
use mlx_gen::towers::t5::T5TextEncoder;
use mlx_gen::{
    resolve_flow_schedule, run_flow_sampler_with_latent_hook, CancelFlag, Error, GenerationOutput,
    GenerationRequest, Generator, Image, LatentDecoder, LoadSpec, ModelDescriptor, OffloadPolicy,
    Precision, PreviewSink, Progress, Residency, Result, SamplerRun, TimestepConvention,
    WeightsSource,
};
use mlx_gen_flux::{build_linear_sigmas, create_noise, unpack_latents};
use mlx_gen_pid::{flow_capture_for_request, resolve_pid_decoder_at_sigma, PidEngine};
use mlx_gen_z_image::vae::Vae;
use mlx_rs::ops::{add, concatenate_axis, multiply, subtract};
use mlx_rs::Array;
use std::path::Path;

use crate::config::{ChromaTransformerConfig, ChromaVariant, DEFAULT_SAMPLER, HEUN_SAMPLER};
use crate::loader;
use crate::transformer::{ChromaNag, ChromaTransformer, RopeTable};
use mlx_gen::gen_core::NagConfig;

/// The strict heavy loader installs these adapters in order after quantization.
fn applied_adapter_controls(spec: &LoadSpec) -> Vec<(usize, mlx_gen::runtime::AdapterKind, f32)> {
    spec.adapters
        .iter()
        .enumerate()
        .map(|(index, adapter)| (index, adapter.kind, adapter.scale))
        .collect()
}

pub fn descriptor_hd() -> ModelDescriptor {
    ChromaVariant::Hd.descriptor()
}

pub fn descriptor_base() -> ModelDescriptor {
    ChromaVariant::Base.descriptor()
}

pub fn descriptor_flash() -> ModelDescriptor {
    ChromaVariant::Flash.descriptor()
}

pub fn load_hd(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_chroma(ChromaVariant::Hd, spec)?))
}

pub fn load_base(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_chroma(ChromaVariant::Base, spec)?))
}

pub fn load_flash(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    Ok(Box::new(load_chroma(ChromaVariant::Flash, spec)?))
}

/// Construct a [`Chroma`] generator from a [`LoadSpec`], honoring [`LoadSpec::offload_policy`]
/// (sc-10840). `Resident` (default) builds the T5 encoder + DiT + VAE now via `build_residency`
/// and holds them warm; `Sequential` keeps only the per-phase loader closures and re-loads per
/// generate in phase order (encode → drop the T5 encoder → denoise/decode) to bound peak memory to
/// `max(T5, DiT+VAE)`. Both use the same per-phase loaders, so the components are byte-identical.
pub fn load_chroma(variant: ChromaVariant, spec: &LoadSpec) -> Result<Chroma> {
    // Precision + snapshot-dir guard up front for BOTH policies (fail fast); the per-phase loaders
    // re-resolve from the (now validated) spec.
    resolve_root(variant, spec)?;
    // F-181: a `Sequential` + `spec.quantize` load over a *dense* snapshot re-quantizes the DiT on
    // every generate. An already-packed turnkey loads packed (no re-quant, `spec.quantize` is `None`);
    // `Resident` quantizes once. So warn only for the Sequential-over-dense combination that pays the
    // repeated cost.
    if let Some(q) = spec.quantize {
        if matches!(spec.offload_policy, OffloadPolicy::Sequential) {
            mlx_gen::residency::warn_sequential_requantize(variant.id(), q.bits());
        }
    }
    let memory_strategy = crate::memory_strategy::contract_for(variant.id(), spec)
        .map_err(|error| Error::Msg(error.to_string()))?;
    let armed_scope = ArmedScope::new();
    Ok(Chroma {
        descriptor: variant.descriptor(),
        variant,
        residency: build_residency(variant, spec, &armed_scope)?,
        armed_scope,
        loaded_spec: spec.clone(),
        memory_strategy,
    })
}

/// The rung-4 component scope the next staged load should arm, as an atomic the residency's loader
/// closures read.
///
/// A side channel by necessity — the shared residency hands its loaders one `streamable: bool` and
/// has no scope axis — and a **safe** one because of a coupling this provider enforces: rung 4
/// declares `StagedResidency` as an `EngagedInSameRequest` prerequisite, and
/// [`crate::memory_strategy::transformer_window`] refuses a windowed request that is not staged. A
/// staged request always evicts the warm pair and re-runs both loaders, so the value is read in the
/// same request that wrote it and a scope change can never be served by a stale warm pair.
/// `rung_four_scope_is_read_by_the_loaders_of_the_same_request` pins that coupling.
#[derive(Clone)]
pub(crate) struct ArmedScope(std::sync::Arc<std::sync::atomic::AtomicU8>);

impl ArmedScope {
    fn new() -> Self {
        Self(std::sync::Arc::new(std::sync::atomic::AtomicU8::new(0)))
    }

    fn set(&self, component: Option<mlx_gen::gen_core::TransformerComponent>) {
        use mlx_gen::gen_core::TransformerComponent as C;
        let code = match component {
            None => 0,
            Some(C::Dit) => 1,
            Some(C::TextEncoder) => 2,
            Some(C::Both) => 3,
        };
        self.0.store(code, std::sync::atomic::Ordering::SeqCst);
    }

    fn get(&self) -> Option<mlx_gen::gen_core::TransformerComponent> {
        use mlx_gen::gen_core::TransformerComponent as C;
        match self.0.load(std::sync::atomic::Ordering::SeqCst) {
            1 => Some(C::Dit),
            2 => Some(C::TextEncoder),
            3 => Some(C::Both),
            _ => None,
        }
    }
}

/// The policy→[`Residency`] dispatch every Chroma variant shares (sc-10840), routed through one
/// shared seam so no variant re-derives the `match offload_policy`. `Resident` eager-loads the T5
/// encoder + heavy bundle now (the heavy loader with `use_pid = true`, loading any PiD overlay once
/// and reusing it); `Sequential` captures the two per-phase loaders and loads nothing now, deferring
/// each to the request. Both use the same [`load_text_only`] / [`load_heavy`], so the `Resident`
/// composition is byte-identical to the pre-seam one. The deferral is weight-free-testable: under
/// `Sequential` this touches no component weights, so a dispatch that ignored `offload_policy` would
/// eager-load and fail the "Sequential defers" unit test.
///
/// SC-15520: the seam is [`Residency::request_scoped_from_policy`], not `from_policy`, because the
/// two axes are independent. `spec.offload_policy` still supplies the *default* phase staging, which
/// a request-scoped `GenerationMemory::stage_residency` then overrides per request (rung 1); the
/// `streamable` argument threaded into both loaders is the other axis — whether this request wants
/// components built in a re-materializable form (rung 4). `from_policy`'s loaders take no such
/// argument, so it cannot express rung 4 at all.
pub(crate) fn build_residency(
    variant: ChromaVariant,
    spec: &LoadSpec,
    scope: &ArmedScope,
) -> Result<Residency<ChromaTextOwned, ChromaHeavyOwned>> {
    let spec_text = spec.clone();
    let spec_heavy = spec.clone();
    let scope_text = scope.clone();
    let scope_heavy = scope.clone();
    Residency::request_scoped_from_policy(
        spec.offload_policy,
        move |streamable| {
            let arm = streamable
                && scope_text
                    .get()
                    .is_some_and(|component| component.includes_text_encoder());
            load_text_only(variant, &spec_text, arm)
        },
        move |use_pid, streamable| {
            let arm = streamable
                && scope_heavy
                    .get()
                    .is_some_and(|component| component.includes_dit());
            load_heavy(variant, &spec_heavy, use_pid, arm)
        },
    )
}

/// Precision guard (only dense bf16 compute is wired) + snapshot-dir resolution (rejecting a
/// single-file source), shared by [`load_chroma`] and [`build_residency`]'s per-phase loaders.
fn resolve_root(variant: ChromaVariant, spec: &LoadSpec) -> Result<&Path> {
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{}: only bf16 compute is wired for the Chroma port (drop the precision override; Q4/Q8 \
             load via a pre-quantized packed tier or `spec.quantize`, orthogonal to precision)",
            variant.id()
        )));
    }
    match &spec.weights {
        WeightsSource::Dir(p) => Ok(p),
        WeightsSource::File(_) => Err(Error::Msg(format!(
            "{} expects a Chroma diffusers snapshot directory (tokenizer/ text_encoder/ \
             transformer/ vae/), not a single .safetensors file",
            variant.id()
        ))),
    }
}

/// Load the (bundled) tokenizer + the T5-XXL text encoder — the phase-A components dropped first under
/// `Sequential`. The tokenizer is small and rides along so a `Sequential` generate re-loads the two
/// together. Factored so the `Resident` and `Sequential` paths build byte-identical encoders.
fn load_text_only(
    variant: ChromaVariant,
    spec: &LoadSpec,
    streamable: bool,
) -> Result<ChromaTextOwned> {
    let root = resolve_root(variant, spec)?;
    let mut t5 = loader::load_t5_encoder_streamed(root, streamable)?;
    if let Some(q) = spec.quantize {
        loader::quantize_t5_for_dense_source(&mut t5, q.bits())?;
    }
    // Rung 4, TextEncoder scope (SC-15520): arm the reopenable encoder stream LAST — after any
    // load-time quantization — then evict the resident 24-block stack. The token embedding and the
    // final layer norm stay resident; they are not block weights.
    if streamable {
        if !crate::memory_strategy::structurally_streamable(spec) {
            return Err(Error::Unsupported(format!(
                "{}: this load cannot stream its text-encoder blocks",
                variant.id()
            )));
        }
        t5 = t5.with_block_stream(loader::t5_block_stream(root)?)?;
    }
    Ok(ChromaTextOwned {
        tokenizer: loader::load_tokenizer()?,
        t5,
    })
}

/// Load the heavy render-phase components — the DiT transformer (+ Q4/Q8 + LoRA/LoKr residuals), the
/// VAE, and the optional PiD overlay — everything but the T5 encoder. Factored so the `Sequential`
/// path loads these AFTER the encoder is dropped (bounding peak to `max(T5, DiT+VAE)`). The
/// quantize-then-adapters order matches the pre-seam composition; the components are independent of the
/// text encoder (separate weight files, deterministic RNG-free quant), so the `Resident` composition is
/// byte-identical.
fn load_heavy(
    variant: ChromaVariant,
    spec: &LoadSpec,
    load_pid: bool,
    streamable: bool,
) -> Result<ChromaHeavyOwned> {
    let root = resolve_root(variant, spec)?;
    if streamable && !crate::memory_strategy::structurally_streamable(spec) {
        return Err(Error::Unsupported(format!(
            "{}: bounded transformer residency requires a staged request over \
             LoadShape::DeferredMaterialization with a clean, already-packed (or dense) snapshot \
             directory — this load cannot stream its blocks",
            variant.id()
        )));
    }
    let cfg = ChromaTransformerConfig::default();
    let mut transformer = loader::load_transformer_streamed(root, cfg, streamable)?;
    let mut vae = loader::load_vae(root)?;

    // Q4/Q8 over the DiT's heavy block linears (sc-3841 / sc-8777). Two paths, both correct:
    //   * **Pre-quantized packed tier** (the hosted Q4/Q8 turnkeys): the block Linears load already
    //     quantized via `crate::quant::lin` (packed-detect on `{base}.scales`), so `spec.quantize` is
    //     `None` and this `.quantize()` is skipped — no dense transient.
    //   * **Dense snapshot + `spec.quantize`**: the block Linears load dense, then this `.quantize()`
    //     packs them in place (byte-identical to the packed tier). If a packed base ever reaches here
    //     it no-ops (`AdaptableLinear::quantize` only acts on a dense base).
    // T5 and VAE use the same two paths: shipping artifacts packed-detect directly; a dense source
    // with `spec.quantize` is packed in place for byte-identical converter/load-time behavior.
    if let Some(q) = spec.quantize {
        transformer.quantize(q.bits())?;
        loader::quantize_vae_for_dense_source(&mut vae, q.bits())?;
    }
    // Install LoRA/LoKr adapters AFTER quantization (forward-time residual over the quantized base;
    // sc-3842). No-op when empty; any unmatched target errors loudly (never silently dropped).
    crate::adapters::apply_chroma_adapters(&mut transformer, &spec.adapters)?;

    // Rung 4 (SC-15520): arm the reopenable stream LAST, after quantization and adapters, so the
    // capture records the state the resident blocks actually ended up in — then evict both stacks.
    // The embedders, Approximator and `proj_out` stay resident.
    if streamable {
        transformer = transformer.with_block_stream(WeightsSource::Dir(root.join("transformer")));
        transformer.finalize_block_stream()?;
    }

    // Optional PiD decoder overlay (epic 7840, sc-7846): Chroma's FLUX.1 16-ch VAE latent space has a
    // PiD student (the `flux` backbone), so the final decode can route through `mlx_gen_pid` when
    // `req.use_pid` is set. Loaded only when the spec carries `pid` AND this generate uses it
    // (`load_pid`, F-177): the Resident path passes `true` (loaded once, reused), the Sequential path
    // passes `req.use_pid` so a non-PiD generate skips the student + its caption encoder entirely.
    let pid = if load_pid {
        spec.pid
            .as_ref()
            .map(|p| PidEngine::from_spec(p, PID_BACKBONE))
            .transpose()?
    } else {
        None
    };

    Ok(ChromaHeavyOwned {
        transformer,
        vae,
        pid,
    })
}

/// Resolve the curated sampler **name** to drive [`run_flow_sampler`] with. An explicit `req.sampler`
/// wins (already gated by `validate_request` against the advertised curated menu); an unset sampler
/// resolves to the variant default — Flash distills toward the second-order **Heun** (sc-5392),
/// everything else to flow-match **Euler**. The legacy `flow_match` alias and any non-solver name fall
/// back to Euler inside [`run_flow_sampler`] (epic 7114 N3), so they need no special-case here.
fn resolve_sampler_name(variant: ChromaVariant, sampler: Option<&str>) -> &str {
    match sampler {
        Some(s) => s,
        None if matches!(variant, ChromaVariant::Flash) => HEUN_SAMPLER,
        None => DEFAULT_SAMPLER,
    }
}

/// The phase-A text components (tokenizer + T5-XXL encoder) dropped first under `Sequential`.
/// `pub(crate)` so [`build_residency`]'s loader closures name it.
pub(crate) struct ChromaTextOwned {
    tokenizer: TextTokenizer,
    t5: T5TextEncoder,
}

/// The heavy render-phase components (the DiT transformer, the VAE, and the optional PiD decoder) —
/// everything but the T5 encoder. Owned by the `Resident` components or by a `Sequential` generate.
pub(crate) struct ChromaHeavyOwned {
    transformer: ChromaTransformer,
    vae: Vae,
    /// Optional PiD super-resolving decoder overlay (epic 7840, sc-7846). `Some` only when the
    /// `LoadSpec` carried `pid`; selected per-generation by `req.use_pid`. Chroma reuses the FLUX.1
    /// 16-ch VAE (`mlx_gen_flux::load_vae`), so it shares the `flux` PiD student.
    pid: Option<PidEngine>,
}

pub struct Chroma {
    descriptor: ModelDescriptor,
    variant: ChromaVariant,
    /// Component-residency strategy (sc-10840), selected from [`LoadSpec::offload_policy`]. `Resident`
    /// (default) holds the T5 encoder + DiT + VAE warm for the whole job and across jobs; `Sequential`
    /// holds only the per-phase loader closures and re-loads per generation in phase order (encode →
    /// **drop the T5 encoder** → denoise/decode). The [`Residency`] seam owns the eval/drop/clear
    /// discipline, the stage-boundary cancel checks, and the error-safe cache flush.
    ///
    /// SC-15520: the *default* only. A request's `GenerationMemory::stage_residency` is the
    /// production lifecycle authority, so a cached generator may hold a warm pair for one request,
    /// stage the next, and rebuild the warm pair afterwards.
    residency: Residency<ChromaTextOwned, ChromaHeavyOwned>,
    /// The rung-4 component scope the next staged load arms — see [`ArmedScope`].
    armed_scope: ArmedScope,
    /// The spec this generator was loaded from — the memory-strategy contract, its safety check and
    /// its request scope are all functions of it (SC-15520).
    loaded_spec: LoadSpec,
    /// The shared memory-ladder contract for this route (SC-15520).
    memory_strategy: mlx_gen::gen_core::MemoryProviderContract,
}

/// The request-scoped ladder selection, resolved once per `generate` and threaded through the
/// denoise/decode bodies. Every field is `false`/`None`/`UNBOUNDED` for a request that selects
/// nothing, which is byte-for-byte the pre-SC-15520 path.
#[derive(Clone, Copy, Default)]
struct RungPlan {
    /// Rung 1.
    stage_residency: bool,
    /// Rung 4 needs components built in a re-materializable form.
    streamable: bool,
    /// Rung 4's window size in blocks, already validated against the published domain.
    transformer_window: Option<usize>,
    /// Rung 4's component scope, already validated against the published domain.
    window_component: Option<mlx_gen::gen_core::TransformerComponent>,
}

impl RungPlan {
    /// The DiT window for this request — `None` unless rung 4 is selected at a DiT-inclusive scope.
    fn dit_window(&self) -> Option<usize> {
        self.window_component
            .is_some_and(|component| component.includes_dit())
            .then_some(self.transformer_window)
            .flatten()
    }

    /// The T5 encoder window for this request.
    fn text_encoder_window(&self) -> Option<usize> {
        self.window_component
            .is_some_and(|component| component.includes_text_encoder())
            .then_some(self.transformer_window)
            .flatten()
    }
}

/// PiD backbone (latent-space) tag for Chroma (epic 7840, sc-7846). Chroma is a FLUX.1-schnell
/// derivative whose VAE is loaded by `mlx_gen_flux::load_vae` (byte-identical FLUX.1 16-ch
/// `AutoencoderKL`, scale 0.3611 / shift 0.1159), so it resolves to the `flux` PiD student. Used only
/// at load time to build the [`PidEngine`]; shared by all three Chroma variants (hd/base/flash).
pub const PID_BACKBONE: &str = "flux";

/// Chroma is a FLUX.1 derivative whose VAE downsamples by 8 and the DiT packs a 2×2 patch, so both
/// image dims must be multiples of **16** for a clean latent-image-id grid. Exposed as the
/// pinned-engine stride SceneWorks ties each advertised Chroma image bucket to (sc-12612).
/// `validate_impl` enforces exactly this value, so the const cannot drift from the check.
pub const SIZE_MULTIPLE: u32 = 16;

/// FluxPosEmbed image position ids `[h2·w2, 3]` (axis 1 = row, axis 2 = col), row-major over the
/// packed `(height/16, width/16)` grid — diffusers `_prepare_latent_image_ids`.
fn latent_image_ids(h2: usize, w2: usize) -> Array {
    let mut data = vec![0f32; h2 * w2 * 3];
    for i in 0..h2 {
        for j in 0..w2 {
            let o = (i * w2 + j) * 3;
            data[o + 1] = i as f32;
            data[o + 2] = j as f32;
        }
    }
    Array::from_slice(&data, &[(h2 * w2) as i32, 3])
}

/// Text position ids `[L, 3]` — all zero (FluxPosEmbed places every text token at the origin).
fn zero_text_ids(l: usize) -> Array {
    Array::from_slice(&vec![0f32; l * 3], &[l as i32, 3])
}

impl Chroma {
    /// Borrow the warm-resident components as the historical `(tokenizer, t5, transformer, vae)`
    /// tuple — the accessor the public parity/test helpers (`denoise`, `decode`, `*_ref`) reach through
    /// under the default `Resident` policy. Under `Sequential` no components are held between generates,
    /// so this errors (those helpers drive `Resident`; the production `generate` path threads the
    /// components through the residency seam instead).
    fn with_parts<R>(
        &self,
        f: impl FnOnce(&TextTokenizer, &T5TextEncoder, &ChromaTransformer, &Vae) -> Result<R>,
    ) -> Result<R> {
        self.residency
            .with_resident_parts(|text, heavy| {
                f(&text.tokenizer, &text.t5, &heavy.transformer, &heavy.vae)
            })?
            .ok_or_else(|| {
                Error::Msg(format!(
                    "{}: components are not resident (Sequential offload holds no warm components \
                     between generates; the parity/test accessors require the default Resident policy)",
                    self.descriptor.id
                ))
            })?
    }

    /// The full-sequence MMDiT mask `[1, L + Si]` (0/1) = text mask ++ image ones.
    fn full_mask(text_mask: &Array, image_seq: i32) -> Result<Array> {
        let ones = Array::ones::<f32>(&[1, image_seq])?;
        Ok(concatenate_axis(&[text_mask, &ones], 1)?)
    }

    /// Run the true-CFG flow-match denoise from a given **packed** initial latent `[1, Si, 64]` →
    /// final packed latent with the **Euler** sampler. Public so the e2e parity test can inject the
    /// reference's initial latents (mlx and torch RNG differ); [`generate`](Self::generate) seeds it
    /// via `create_noise` and selects the sampler per `resolve_sampler_name`.
    ///
    /// Thin wrapper over `denoise_with_sampler` (the single source of truth for the
    /// encode/sigma/RoPE/mask/CFG setup) forcing Euler — the diffusers reference and every committed
    /// parity golden step with flow-match Euler. The production Flash **Heun** default (sc-5392) is
    /// gated same-backend via [`Self::denoise_with_sampler_name`] (no torch Heun reference exists;
    /// `ChromaPipeline` has no Heun scheduler). Drives the default `Resident` policy (the components are
    /// borrowed warm); a `Sequential`-loaded model errors in `parts`.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise(
        &self,
        prompt: &str,
        negative: &str,
        width: u32,
        height: u32,
        steps: u32,
        guidance: f32,
        latents: Array,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.denoise_with_sampler(
            prompt,
            negative,
            width,
            height,
            steps,
            guidance,
            latents,
            DEFAULT_SAMPLER,
            None, // native schedule (parity / test helper path)
            0,
            cancel,
            on_progress,
        )
    }

    /// Build the flow-match σ schedule for a render (native + optional curated re-shape), factored out
    /// of [`Self::denoise_with_sampler`] so the `generate_impl` PiD `from_ldm` early-stop (sc-8048) can
    /// mint the decoder at the achieved capture σ and truncate the denoise — the schedule must be known
    /// where the decoder is resolved. Native schedule is the byte-exact default (epic 7114 N1): Base's
    /// beta re-spacing, or HD/Flash's static-shift linspace; a curated `scheduler_name` then re-shapes σ
    /// over the variant's static shift (HD `ln(3)`; Base/Flash `ln(1) = 0`).
    fn build_schedule(
        &self,
        width: u32,
        height: u32,
        steps: u32,
        scheduler_name: Option<&str>,
    ) -> Result<Vec<f32>> {
        build_schedule_for(self.variant, width, height, steps, scheduler_name, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_with_sampler(
        &self,
        prompt: &str,
        negative: &str,
        width: u32,
        height: u32,
        steps: u32,
        guidance: f32,
        latents: Array,
        sampler_name: &str,
        scheduler_name: Option<&str>,
        seed: u64,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let sigmas = self.build_schedule(width, height, steps, scheduler_name)?;
        self.denoise_with_schedule(
            prompt,
            negative,
            width,
            height,
            guidance,
            latents,
            sampler_name,
            sigmas,
            seed,
            cancel,
            on_progress,
        )
    }

    /// [`Self::denoise_with_sampler`] over a pre-built σ schedule — the parity/test helper the e2e
    /// suite drives (it re-encodes the prompt from the warm-resident T5 each call). The production
    /// `generate` path does not go through here: it encodes once in the residency seam's phase-A closure
    /// (so the T5 can be dropped under `Sequential`) and then calls [`Self::denoise_prepared`] with the
    /// hoisted embeds. Both share [`Self::denoise_prepared`], so the render is identical. Passing the
    /// full schedule is byte-identical to the prior inline path (chroma is flow-match `vp_frame=false`,
    /// so the schedule σ *is* the degrade σ); a *truncated* schedule stops the denoise at the achieved
    /// capture σ (sc-8048).
    #[allow(clippy::too_many_arguments)]
    fn denoise_with_schedule(
        &self,
        prompt: &str,
        negative: &str,
        width: u32,
        height: u32,
        guidance: f32,
        latents: Array,
        sampler_name: &str,
        sigmas: Vec<f32>,
        seed: u64,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        self.with_parts(|tok, t5, tr, _| {
            let negative = (guidance > 1.0).then_some(negative);
            let encoded = encode_cfg(tok, t5, prompt, negative, None, cancel)?;
            self.denoise_prepared(
                tr,
                &encoded,
                width,
                height,
                guidance,
                latents,
                sampler_name,
                sigmas,
                &PreviewSink::default(),
                seed,
                cancel,
                AttentionPlan::UNBOUNDED,
                None,
                on_progress,
            )
        })
    }

    /// The transformer-side denoise from pre-encoded conditioning — the single body shared by the
    /// public [`Self::denoise_with_schedule`] parity helper (which encodes from the warm-resident T5)
    /// and the production `generate` render closure (which received the phase-A embeds after the T5 was
    /// dropped). Builds the RoPE tables + full-sequence masks (needs the transformer) and runs the
    /// true-CFG denoise loop. The compiled-glue enable is scoped here (per call), matching the pre-seam
    /// per-image scope.
    #[allow(clippy::too_many_arguments)]
    fn denoise_prepared(
        &self,
        tr: &ChromaTransformer,
        encoded: &ChromaEncoded,
        width: u32,
        height: u32,
        guidance: f32,
        latents: Array,
        sampler_name: &str,
        sigmas: Vec<f32>,
        preview: &PreviewSink,
        seed: u64,
        cancel: &CancelFlag,
        attention: AttentionPlan<'_>,
        window: Option<usize>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let (pos_embeds, pos_mask) = (&encoded.pos_embeds, &encoded.pos_mask);

        let h2 = (height / 16) as usize;
        let w2 = (width / 16) as usize;
        let si = (h2 * w2) as i32;
        let img_ids = latent_image_ids(h2, w2);
        let txt_ids_pos = zero_text_ids(pos_embeds.shape()[1] as usize);
        let mask_pos = Self::full_mask(pos_mask, si)?;

        // Scoped compiled-glue enable (F-007): restored on drop instead of leaking on this render
        // thread.
        let _compile_glue = crate::transformer::CompileGlueGuard::enable();

        let rope_pos = tr.build_rope_table(&txt_ids_pos, &img_ids)?;
        let mask_pos2d = ChromaTransformer::attention_mask2d(Some(&mask_pos))?;
        let neg_prepared = match &encoded.neg {
            Some((neg_embeds, neg_mask)) => {
                let txt_ids_neg = zero_text_ids(neg_embeds.shape()[1] as usize);
                let mask_neg = Self::full_mask(neg_mask, si)?;
                Some((
                    neg_embeds,
                    tr.build_rope_table(&txt_ids_neg, &img_ids)?,
                    ChromaTransformer::attention_mask2d(Some(&mask_neg))?,
                ))
            }
            None => None,
        };

        self.denoise_loop(
            tr,
            latents,
            sigmas,
            sampler_name,
            seed,
            width,
            height,
            preview,
            guidance,
            pos_embeds,
            &rope_pos,
            mask_pos2d.as_ref(),
            neg_prepared.as_ref(),
            cancel,
            attention,
            window,
            on_progress,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_prepared_planned(
        &self,
        run: &mlx_gen::gen_core::RenderRun<'_, '_>,
        tr: &ChromaTransformer,
        encoded: &ChromaEncoded,
        latents: Array,
        preview: &PreviewSink,
        seed: u64,
        cancel: &CancelFlag,
        attention: AttentionPlan<'_>,
        window: Option<usize>,
        nag: Option<&NagConfig>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let _compile_glue = crate::transformer::CompileGlueGuard::enable();
        let (pos_embeds, pos_mask) = (&encoded.pos_embeds, &encoded.pos_mask);
        let txt_ids_pos = zero_text_ids(pos_embeds.shape()[1] as usize);
        // NAG (SW-7519): one forward over `[positive caption, image, negative caption]`; the text
        // stream carries both captions and true CFG is off.
        let nag_text = match (nag, &encoded.neg) {
            (Some(config), Some((neg_embeds, neg_mask))) => Some((
                config,
                concatenate_axis(&[pos_embeds, neg_embeds], 1)?,
                neg_mask,
            )),
            (Some(_), None) => {
                return Err(Error::Msg(
                    "chroma: NAG needs the negative caption encoding".into(),
                ))
            }
            (None, _) => None,
        };
        #[allow(clippy::type_complexity)]
        let build_phase_ctx =
            |w: u32,
             h: u32|
             -> Result<(RopeTable, Option<Array>, Option<(RopeTable, Option<Array>)>)> {
                let h2 = (h / 16) as usize;
                let w2 = (w / 16) as usize;
                let si = (h2 * w2) as i32;
                let img_ids = latent_image_ids(h2, w2);
                if let Some((_, _, neg_mask)) = &nag_text {
                    return Ok((
                        tr.build_rope_table(
                            &txt_ids_pos,
                            &concatenate_axis(
                                &[&img_ids, &zero_text_ids(neg_mask.shape()[1] as usize)],
                                0,
                            )?,
                        )?,
                        ChromaTransformer::attention_mask2d(Some(&nag_full_mask(
                            pos_mask, si, neg_mask,
                        )?))?,
                        None,
                    ));
                }
                let mask_pos = Self::full_mask(pos_mask, si)?;
                let rope_pos = tr.build_rope_table(&txt_ids_pos, &img_ids)?;
                let mask_pos2d = ChromaTransformer::attention_mask2d(Some(&mask_pos))?;
                let neg_ctx = match &encoded.neg {
                    Some((neg_embeds, neg_mask)) => {
                        let txt_ids_neg = zero_text_ids(neg_embeds.shape()[1] as usize);
                        let mask_neg = Self::full_mask(neg_mask, si)?;
                        Some((
                            tr.build_rope_table(&txt_ids_neg, &img_ids)?,
                            ChromaTransformer::attention_mask2d(Some(&mask_neg))?,
                        ))
                    }
                    None => None,
                };
                Ok((rope_pos, mask_pos2d, neg_ctx))
            };

        let (phase0_w, phase0_h) = run.plan().phase_output_size(0);
        let phase0_tokens = run.plan().phase_packed_tokens(0) as i32;
        let phase0_ctx = build_phase_ctx(phase0_w, phase0_h)?;
        let (full_w, full_h) = run.plan().output_size();
        let phase1_ctx = if (phase0_w, phase0_h) != (full_w, full_h) {
            Some(build_phase_ctx(full_w, full_h)?)
        } else {
            None
        };

        let window = tr.block_window(window, cancel)?;
        let guidance = run.plan().guidance();
        let denoise_sigmas = run.plan().denoise_sigmas();
        let spans = run.plan().denoise_spans();
        let previews = mlx_gen::preview::PreviewCounter::new(denoise_sigmas);
        if let Some(low_res_report) = run
            .plan()
            .low_res_start_execution_report("bf16", 2, "base_dit")?
        {
            mlx_gen::image_execution::policy(
                "chroma.low_res_start",
                serde_json::to_value(&low_res_report).unwrap_or(serde_json::Value::Null),
            );
        }

        let predict = |latents: &Array, sigma: f32| -> Result<Array> {
            let (rope_pos, mask_pos2d, neg_ctx) = match &phase1_ctx {
                Some(ctx) if latents.shape().get(1).copied() != Some(phase0_tokens) => ctx,
                _ => &phase0_ctx,
            };
            let ts = Array::from_slice(&[sigma], &[1]);
            let pooled = tr.pooled_temb(&ts)?;
            if let Some((config, text, _)) = &nag_text {
                return tr.forward_guided(
                    latents,
                    text,
                    &pooled,
                    rope_pos,
                    mask_pos2d.as_ref(),
                    attention,
                    window,
                    Some(ChromaNag {
                        config,
                        positive_rows: pos_embeds.shape()[1],
                    }),
                );
            }
            let pos = tr.forward_prepared(
                latents,
                pos_embeds,
                &pooled,
                rope_pos,
                mask_pos2d.as_ref(),
                attention,
                window,
            )?;
            match (&encoded.neg, neg_ctx) {
                (Some((neg_embeds, _)), Some((rope_neg, mask_neg2d))) => {
                    let neg = tr.forward_prepared(
                        latents,
                        neg_embeds,
                        &pooled,
                        rope_neg,
                        mask_neg2d.as_ref(),
                        attention,
                        window,
                    )?;
                    Ok(add(
                        &neg,
                        &multiply(&subtract(&pos, &neg)?, scalar(guidance))?,
                    )?)
                }
                _ => Ok(pos),
            }
        };

        mlx_gen::run_flow_sampler_with_phase_transition_spans(
            SamplerRun {
                sampler_name: Some(run.plan().sampler()),
                sigmas: denoise_sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            &spans,
            Some(run),
            |latents, sigma| {
                let (pw, ph) = if latents.shape().get(1).copied() == Some(phase0_tokens) {
                    (phase0_w, phase0_h)
                } else {
                    (full_w, full_h)
                };
                mlx_gen_flux::preview::emit_preview(
                    preview,
                    &previews,
                    denoise_sigmas,
                    sigma,
                    latents,
                    pw,
                    ph,
                );
            },
            predict,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn denoise_loop(
        &self,
        tr: &ChromaTransformer,
        latents: Array,
        sigmas: Vec<f32>,
        sampler_name: &str,
        seed: u64,
        width: u32,
        height: u32,
        preview: &PreviewSink,
        guidance: f32,
        pos_embeds: &Array,
        rope_pos: &RopeTable,
        mask_pos2d: Option<&Array>,
        neg_prepared: Option<&(&Array, RopeTable, Option<Array>)>,
        cancel: &CancelFlag,
        attention: AttentionPlan<'_>,
        window: Option<usize>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        // Rung 4's plans are `Copy` arithmetic over the two sub-stack depths, so they are built once
        // here and re-used by both CFG branches; each `forward_prepared` runs its own traversal.
        let window = tr.block_window(window, cancel)?;
        // The true-CFG velocity field `v = neg + g·(pos − neg)` (single forward when CFG is off).
        // Chroma is rectified-flow (FLOW prediction), so the model is fed the raw schedule sigma as
        // its timestep ([`TimestepConvention::Sigma`]) and `predict` returns the velocity directly.
        let predict = |latents: &Array, sigma: f32| -> Result<Array> {
            let ts = Array::from_slice(&[sigma], &[1]);
            let pooled = tr.pooled_temb(&ts)?;
            let pos = tr.forward_prepared(
                latents, pos_embeds, &pooled, rope_pos, mask_pos2d, attention, window,
            )?;
            match neg_prepared {
                Some((neg_embeds, rope_neg, mask_neg2d)) => {
                    let neg = tr.forward_prepared(
                        latents,
                        neg_embeds,
                        &pooled,
                        rope_neg,
                        mask_neg2d.as_ref(),
                        attention,
                        window,
                    )?;
                    Ok(add(
                        &neg,
                        &multiply(&subtract(&pos, &neg)?, scalar(guidance))?,
                    )?)
                }
                None => Ok(pos),
            }
        };

        // Route through the unified curated-sampler framework (epic 7114 P3): `euler` reproduces the
        // legacy flow-match step within the N1 parity tolerance, `heun` is the second-order refinement
        // (identical to the previous hand-rolled velocity-average arm — for FLOW the k-diffusion
        // derivative `d = (x − x0)/σ` equals the velocity `v`), and the rest of the curated menu
        // (dpmpp_2m / uni_pc / …) becomes available. Cancellation, the per-step `eval` (sc-5514 /
        // sc-5399 — bounds the lazy graph so a mid-render cancel lands within ~1 model eval), and
        // progress are handled inside `run_flow_sampler`.
        let previews = mlx_gen::preview::PreviewCounter::new(&sigmas);
        run_flow_sampler_with_latent_hook(
            SamplerRun {
                sampler_name: Some(sampler_name),
                sigmas: &sigmas,
                seed,
                cancel,
                on_progress,
            },
            TimestepConvention::Sigma,
            latents,
            |latents, sigma| {
                mlx_gen_flux::preview::emit_preview(
                    preview, &previews, &sigmas, sigma, latents, width, height,
                );
            },
            predict,
        )
    }

    /// Test accessors (real-weight e2e, sc-3839). Reach the warm-resident components (the e2e suite
    /// drives the default `Resident` policy); a `Sequential`-loaded model errors in `parts`.
    #[doc(hidden)]
    pub fn with_transformer_ref<R>(&self, f: impl FnOnce(&ChromaTransformer) -> R) -> R {
        self.with_parts(|_, _, transformer, _| Ok(f(transformer)))
            .expect("components resident")
    }
    #[doc(hidden)]
    pub fn with_text_refs<R>(&self, f: impl FnOnce(&TextTokenizer, &T5TextEncoder) -> R) -> R {
        self.with_parts(|tokenizer, t5, _, _| Ok(f(tokenizer, t5)))
            .expect("components resident")
    }

    /// Test accessor (real-weight e2e, sc-6903): run the denoise with an explicit sampler **name**,
    /// routed through the production `resolve_sampler_name` selection. Lets the e2e gate
    /// drive the Flash **Heun** path that `generate` runs by default (sc-5392) but the Euler-forced
    /// [`Self::denoise`] goldens never exercise. `sampler = None` reproduces the variant default
    /// (Heun for Flash, Euler otherwise).
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_with_sampler_name(
        &self,
        prompt: &str,
        negative: &str,
        width: u32,
        height: u32,
        steps: u32,
        guidance: f32,
        latents: Array,
        sampler: Option<&str>,
        cancel: &CancelFlag,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<Array> {
        let name = resolve_sampler_name(self.variant, sampler);
        self.denoise_with_sampler(
            prompt,
            negative,
            width,
            height,
            steps,
            guidance,
            latents,
            name,
            None, // native schedule (e2e sampler-name accessor)
            0,
            cancel,
            on_progress,
        )
    }

    /// Unpack + decode a packed latent `[1, Si, 64]` → an [`Image`]. `decoder` overrides the native
    /// FLUX.1 VAE when `Some` — a PiD super-resolving decode (epic 7840, sc-7846) that consumes the
    /// same normalized latent and 4× upscales; `None` is the byte-exact VAE default (the warm-resident
    /// VAE, reached through `parts` — the parity/test helper path).
    pub fn decode(
        &self,
        latents: &Array,
        width: u32,
        height: u32,
        decoder: Option<&dyn LatentDecoder>,
    ) -> Result<Image> {
        self.with_parts(|_, _, _, vae| {
            Self::decode_with_vae(
                vae,
                latents,
                width,
                height,
                decoder,
                None,
                &CancelFlag::new(),
            )
        })
    }

    /// Decode against an explicit VAE — the body shared by the public [`Self::decode`] (warm-resident
    /// VAE) and the `generate` render closure (the heavy bundle's just-loaded VAE under `Sequential`).
    ///
    /// Ladder rung 2 (SC-15520): `tiling` is `Some` only when the request selected a bounded decode
    /// **and** the decode routes admitted its geometry. PiD is resolved *before* this plan — the
    /// `decoder` override wins — so the super-resolving student never inherits native VAE tile
    /// geometry, whose domains are disjoint by construction.
    fn decode_with_vae(
        vae: &dyn LatentDecoder,
        latents: &Array,
        width: u32,
        height: u32,
        decoder: Option<&dyn LatentDecoder>,
        tiling: Option<&mlx_gen::tiling::TilingConfig>,
        cancel: &CancelFlag,
    ) -> Result<Image> {
        let unpacked = unpack_latents(latents, width, height)?;
        let decoder: &dyn LatentDecoder = decoder.unwrap_or(vae);
        mlx_gen::ensure_decoder_compatible(Some(&mlx_gen::gen_core::FLUX1_LATENT_SPACE), decoder)?;
        let decoded = match tiling {
            Some(tiling) => decoder.decode_tiled(&unpacked, tiling, Some(cancel))?,
            None => decoder.decode(&unpacked)?,
        };
        let decoded = decoded.as_dtype(mlx_rs::Dtype::Float32)?;
        decoded_to_image(&decoded)
    }
}

/// Pre-encoded T5 conditioning (the residency seam's phase-A output): the positive prompt embeds +
/// transformer mask, and — only when true CFG is active (`guidance > 1`) — the negative pair. The
/// masks are tokenizer-derived (host int arrays), so they carry no reference to the T5 weights; only
/// the embeds do, and the seam's `materialize` step evals those before the T5 is dropped.
pub(crate) struct ChromaEncoded {
    pos_embeds: Array,
    pos_mask: Array,
    neg: Option<(Array, Array)>,
}

/// Encode the positive (and, when a pass reads it, the negative) prompt into [`ChromaEncoded`] — the
/// phase-A body shared by the production `generate` (its residency phase-A closure) and the public
/// parity helpers via [`Chroma::denoise_with_schedule`]. Seed-independent, so hoisting it out of the
/// per-image loop (as `generate` now does) is byte-identical to the pre-seam per-image re-encode.
fn encode_cfg(
    tok: &TextTokenizer,
    t5: &T5TextEncoder,
    prompt: &str,
    negative: Option<&str>,
    window: Option<usize>,
    cancel: &CancelFlag,
) -> Result<ChromaEncoded> {
    let (pos_embeds, pos_mask) =
        crate::text::encode_prompt_windowed(tok, t5, prompt, window, cancel)?;
    let neg = negative
        .map(|negative| crate::text::encode_prompt_windowed(tok, t5, negative, window, cancel))
        .transpose()?;
    Ok(ChromaEncoded {
        pos_embeds,
        pos_mask,
        neg,
    })
}

/// The packed NAG mask `[1, Lp + Si + Ln]` (0/1): positive caption mask ++ image ones ++ negative
/// caption mask, in the row order of the packed joint attention (SW-7519).
pub(crate) fn nag_full_mask(pos_mask: &Array, image_seq: i32, neg_mask: &Array) -> Result<Array> {
    let ones = Array::ones::<f32>(&[1, image_seq])?;
    Ok(concatenate_axis(
        &[
            &pos_mask.as_dtype(mlx_rs::Dtype::Float32)?,
            &ones,
            &neg_mask.as_dtype(mlx_rs::Dtype::Float32)?,
        ],
        1,
    )?)
}

fn build_schedule_for(
    variant: ChromaVariant,
    width: u32,
    height: u32,
    steps: u32,
    scheduler_name: Option<&str>,
    scheduler_shift: Option<f32>,
) -> Result<Vec<f32>> {
    let native = if variant.use_beta_sigmas() {
        crate::beta::base_sigmas(steps as usize)
    } else {
        let shift = variant.sigma_shift();
        let mut s = build_linear_sigmas(steps as usize, width, height, false)?;
        for v in s.iter_mut().take(steps as usize) {
            *v = shift * *v / (1.0 + (shift - 1.0) * *v);
        }
        s
    };
    let mu = variant.sigma_shift().ln();
    let scheduled = resolve_flow_schedule(scheduler_name, mu, steps as usize, &native);
    Ok(mlx_gen::resolve_flow_schedule_with_shift(
        scheduler_name,
        scheduler_shift,
        mu,
        steps as usize,
        &scheduled,
    )?)
}

fn validate_request_for_variant(variant: ChromaVariant, req: &GenerationRequest) -> Result<()> {
    let descriptor = variant.descriptor();
    descriptor
        .capabilities
        .validate_request(descriptor.id, req)?;
    if req.source_image.is_some() {
        return Err(Error::Unsupported(format!(
            "{}: source_image is not supported on this route",
            descriptor.id
        )));
    }
    if req.prompt.trim().is_empty() {
        return Err(Error::Msg(format!(
            "{}: prompt must not be empty",
            descriptor.id
        )));
    }
    if !req.width.is_multiple_of(SIZE_MULTIPLE) || !req.height.is_multiple_of(SIZE_MULTIPLE) {
        return Err(Error::Msg(format!(
            "{}: width and height must be multiples of {SIZE_MULTIPLE}, got {}x{}",
            descriptor.id, req.width, req.height
        )));
    }
    if req.steps == Some(0) {
        return Err(Error::Msg(format!("{}: steps must be >= 1", descriptor.id)));
    }
    if let Some(low_res) = &req.features.low_res_start {
        let steps = req.steps.unwrap_or_else(|| variant.default_steps());
        let sigmas = build_schedule_for(
            variant,
            req.width,
            req.height,
            steps,
            req.scheduler.as_deref(),
            req.scheduler_shift,
        )?;
        let (_capture_sigma, keep) = flow_capture_for_request(req, &sigmas, 0);
        low_res.resolve_for_descriptor(&descriptor, req, keep.saturating_sub(1), SIZE_MULTIPLE)?;
    }
    Ok(())
}

/// Compile the weights-free Chroma trajectory for `variant` and `req`.
pub fn compile_trajectory_for(
    variant: ChromaVariant,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::RenderPlan> {
    validate_request_for_variant(variant, req)?;
    let steps = req.steps.unwrap_or_else(|| variant.default_steps());
    let guidance = req.true_cfg.unwrap_or_else(|| variant.default_true_cfg());
    let sampler = resolve_sampler_name(variant, req.sampler.as_deref());
    let sigmas = build_schedule_for(
        variant,
        req.width,
        req.height,
        steps,
        req.scheduler.as_deref(),
        req.scheduler_shift,
    )?;
    let (capture_sigma, keep) = flow_capture_for_request(req, &sigmas, 0);
    let executed_steps = keep.saturating_sub(1);
    mlx_gen::gen_core::RenderPlan::base_image(
        &variant.descriptor(),
        req,
        mlx_gen::gen_core::render::PackedImagePass {
            pixel_stride: SIZE_MULTIPLE,
            token_width: 64,
            sampler,
            guidance,
            sigmas,
            executed_steps,
            capture_sigma,
        },
    )
}

pub(crate) fn compile_base(
    variant: ChromaVariant,
    spec: &LoadSpec,
    req: &GenerationRequest,
) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::RenderPlan>> {
    resolve_root(variant, spec)?;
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

// Hand-written rather than `mlx_gen::impl_generator!`: that macro emits only
// `descriptor`/`validate`/`generate`, so a provider using it inherits the `Generator` defaults for
// the memory-strategy hooks — contract `None` and a safety check that rejects every optimized
// strategy. Adopting the shared ladder means overriding all three (SC-15520).
impl Generator for Chroma {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> mlx_gen::gen_core::Result<()> {
        self.validate_impl(req).map_err(Into::into)
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<GenerationOutput> {
        self.generate_with_report(req, on_progress)?
            .output
            .ok_or_else(|| {
                mlx_gen::gen_core::Error::Msg(format!(
                    "{}: generation completed without output",
                    self.descriptor.id
                ))
            })
    }

    fn generate_with_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::GenerationReport> {
        mlx_gen::image_execution::without_capture(|| {
            let plan = compile_trajectory_for(self.variant, req)?.bind_load(&self.loaded_spec);
            self.generate_planned_with_memory_execution(req, &plan, None, None, on_progress)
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
        let output =
            self.generate_planned_with_observer(req, plan, execution, observer, on_progress)?;
        let mut report = mlx_gen::gen_core::GenerationReport::from_output(output);
        report.low_res_start = plan.low_res_start_execution_report("bf16", 2, "base_dit")?;
        report.nag = self
            .descriptor
            .capabilities
            .resolve_nag(req)?
            .map(|nag| nag.execution_report(plan.executed_steps() as u32));
        Ok(report)
    }

    fn memory_strategy_contract(&self) -> Option<&mlx_gen::gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &mlx_gen::gen_core::MemoryRunContext,
    ) -> mlx_gen::gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(&self.loaded_spec, &self.memory_strategy, context)
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &mlx_gen::gen_core::MemoryRunContext,
        _plan: Option<&mlx_gen::gen_core::RenderPlan>,
    ) -> mlx_gen::gen_core::Result<Option<mlx_gen::gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(&self.loaded_spec, &self.memory_strategy, context)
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
                    "Chroma.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                mlx_gen::image_execution::policy_debug(
                    "Chroma.load_precision_policy",
                    &self.loaded_spec.precision,
                );
                mlx_gen::image_execution::policy_debug(
                    "Chroma.load_quantization_policy",
                    &self.loaded_spec.quantize,
                );
                mlx_gen::image_execution::policy_debug(
                    "Chroma.applied_adapter_controls",
                    &applied_adapter_controls(&self.loaded_spec),
                );
            },
        )
    }
}

impl Chroma {
    fn validate_impl(&self, req: &GenerationRequest) -> Result<()> {
        validate_request_for_variant(self.variant, req)
    }

    fn generate_planned_with_observer(
        &self,
        req: &GenerationRequest,
        plan: &mlx_gen::gen_core::RenderPlan,
        execution: Option<&mlx_gen::gen_core::PreparedMemoryExecution>,
        observer: Option<&mut dyn mlx_gen::gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        plan.check_request(&self.descriptor, req)?;
        plan.check_load(&mlx_gen::gen_core::RenderLoadBinding::from_spec(
            &self.loaded_spec,
        ))?;
        self.validate_impl(req)?;
        let guidance = plan.guidance();
        mlx_gen::image_execution::scalar("chroma.guidance", guidance);
        // Active NAG (SW-7519) runs with true CFG off and reads its own negative caption.
        let nag = req.active_nag();
        let negative = req.negative_conditioning_prompt(guidance > 1.0);
        let base_seed = plan.base_seed();

        let rung_plan = self.rung_plan(req)?;
        let attention = crate::memory_strategy::attention_plan(req);
        mlx_gen::image_execution::policy_debug("chroma.attention", &attention.budget);
        let tiling = crate::memory_strategy::decode_tiling_for_contract(
            req,
            self.descriptor.id,
            &self.memory_strategy,
        )?;
        mlx_gen::image_execution::policy_debug("chroma.tiling", &tiling);
        let lifetimes = crate::memory_strategy::component_lifetimes(self.descriptor.id)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            rung_plan.stage_residency,
            rung_plan.streamable,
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

        driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            // ── Phase A: prompt → T5 conditioning (pos + optional neg).
            |text: &ChromaTextOwned| {
                if req.use_pid() {
                    run.begin_conditioning()?;
                    encode_cfg(
                        &text.tokenizer,
                        &text.t5,
                        &req.prompt,
                        negative,
                        rung_plan.text_encoder_window(),
                        &req.cancel,
                    )
                } else {
                    run.encode(|| {
                        encode_cfg(
                            &text.tokenizer,
                            &text.t5,
                            &req.prompt,
                            negative,
                            rung_plan.text_encoder_window(),
                            &req.cancel,
                        )
                    })
                }
            },
            |encoded| {
                let Some(encoded) = encoded else {
                    return Ok(());
                };
                match &encoded.neg {
                    Some((neg_embeds, _)) => {
                        mlx_gen::exec_policy::materialize_all([&encoded.pos_embeds, neg_embeds])?
                    }
                    None => mlx_gen::exec_policy::materialize(&encoded.pos_embeds)?,
                }
                crate::memory_strategy::calibration_fault(
                    req,
                    mlx_gen::gen_core::MemoryPhase::Conditioning,
                    self.descriptor.id,
                )?;
                Ok(())
            },
            // ── Phase B: denoise/decode from the heavy bundle. Runs identically for both residencies.
            |heavy, encoded, on_progress| {
                let pid_decoder = resolve_pid_decoder_at_sigma(
                    heavy.pid.as_ref(),
                    req,
                    base_seed,
                    self.descriptor.id,
                    run.plan().capture_sigma(),
                )?;
                if req.use_pid() {
                    run.end_conditioning()?;
                }
                let images = run.images_with_denoise_phases(
                    on_progress,
                    |seed| {
                        let (init_w, init_h) = run.plan().phase_output_size(0);
                        create_noise(seed, init_w, init_h)
                    },
                    |seed, latents, on_progress| {
                        let final_latents = self.denoise_prepared_planned(
                            &run,
                            &heavy.transformer,
                            &encoded,
                            latents,
                            &req.preview,
                            seed,
                            &req.cancel,
                            attention,
                            rung_plan.dit_window(),
                            nag,
                            on_progress,
                        )?;
                        mlx_gen::exec_policy::materialize(&final_latents)?;
                        crate::memory_strategy::calibration_fault(
                            req,
                            mlx_gen::gen_core::MemoryPhase::Denoise,
                            self.descriptor.id,
                        )?;
                        Ok(final_latents)
                    },
                    |_seed, final_latents, on_progress| {
                        on_progress(Progress::Decoding);
                        let image = Self::decode_with_vae(
                            &heavy.vae,
                            &final_latents,
                            req.width,
                            req.height,
                            pid_decoder.as_ref().map(|d| d as &dyn LatentDecoder),
                            tiling.as_ref(),
                            &req.cancel,
                        )?;
                        crate::memory_strategy::calibration_fault(
                            req,
                            mlx_gen::gen_core::MemoryPhase::Decode,
                            self.descriptor.id,
                        )?;
                        Ok(image)
                    },
                )?;
                Ok(GenerationOutput::Images(images))
            },
        )
    }

    /// Resolve and validate this request's ladder selection.
    ///
    /// Rung 3's budget and rung 2's geometry are resolved separately (they are consumed at their own
    /// call sites); this owns the two lifecycle axes and the rung-3 domain check, so every published
    /// request-scoped parameter is validated on the same layer.
    fn rung_plan(&self, req: &GenerationRequest) -> Result<RungPlan> {
        crate::memory_strategy::validate_attention_chunk(req, self.descriptor.id)?;
        let Some(memory) = req.memory else {
            // No selection: fall back to the load-time policy default, exactly as before SC-15520.
            self.armed_scope.set(None);
            return Ok(RungPlan {
                stage_residency: self.residency.is_sequential(),
                ..Default::default()
            });
        };
        let transformer_window =
            crate::memory_strategy::transformer_window(req, self.descriptor.id)?;
        let window_component = transformer_window.is_some().then(|| {
            memory
                .transformer_window_component
                .unwrap_or(crate::memory_strategy::TRANSFORMER_WINDOW_COMPONENT)
        });
        if transformer_window.is_some()
            && !crate::memory_strategy::structurally_streamable(&self.loaded_spec)
        {
            return Err(Error::Unsupported(format!(
                "{}: this load cannot stream its blocks — bounded transformer residency needs \
                 a staged request with LoadShape::DeferredMaterialization on a clean base route",
                self.descriptor.id
            )));
        }
        if memory.tile_vae_decode && !self.memory_strategy.lifecycle.decode_tiling {
            return Err(Error::Unsupported(format!(
                "{}: bounded decode is not selectable on this route",
                self.descriptor.id
            )));
        }
        if memory.chunk_attention && !self.memory_strategy.lifecycle.attention_chunking {
            return Err(Error::Unsupported(format!(
                "{}: bounded attention is not selectable on this route",
                self.descriptor.id
            )));
        }
        // Arm the scope the staged loaders will read. Safe because rung 4 requires rung 1 in the
        // same request (checked above, in `transformer_window`), and a staged request always evicts
        // the warm pair and re-runs both loaders — so this value is consumed by the same request
        // that wrote it.
        self.armed_scope.set(window_component);
        Ok(RungPlan {
            stage_residency: memory.stage_residency,
            streamable: transformer_window.is_some(),
            transformer_window,
            window_component,
        })
    }
}

// The registration constants bridge the crate's rich `Result` into backend-neutral
// `gen_core::Result`.
/// Per-component on-disk footprint for the staged-residency split.
pub(crate) fn component_footprint(
    spec: &mlx_gen::LoadSpec,
) -> mlx_gen::gen_core::Result<mlx_gen::PerComponentBytes> {
    mlx_gen::PerComponentBytes::from_spec_subdirs(
        spec,
        &["text_encoder"],
        &["transformer"],
        &["vae"],
    )
}

macro_rules! memory_registration {
    ($registration:ident, $execution:ident, $provider_id:expr) => {
        pub(crate) const $registration: mlx_gen::gen_core::MemoryRegistration =
            mlx_gen::gen_core::MemoryRegistration {
                provider_id: $provider_id,
                contract: |spec| crate::memory_strategy::contract_for($provider_id, spec),
                safety_check: crate::memory_strategy::safety_check,
            };
        pub(crate) const $execution: mlx_gen::gen_core::MemoryExecutionRegistration =
            mlx_gen::gen_core::MemoryExecutionRegistration {
                provider_id: $provider_id,
                valid_fixtures: crate::memory_strategy::registered_fixture,
                prepare_execution: crate::memory_strategy::registered_prepare_execution,
            };
    };
}

memory_registration!(
    HD_MEMORY_REGISTRATION,
    HD_MEMORY_EXECUTION,
    crate::CHROMA1_HD_ID
);
memory_registration!(
    BASE_MEMORY_REGISTRATION,
    BASE_MEMORY_EXECUTION,
    crate::CHROMA1_BASE_ID
);
memory_registration!(
    FLASH_MEMORY_REGISTRATION,
    FLASH_MEMORY_EXECUTION,
    crate::CHROMA1_FLASH_ID
);

pub fn route_hd() -> mlx_gen::gen_core::RouteRecord {
    let mut route = ChromaVariant::Hd.route_record();
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor_hd, |spec| {
        load_hd(spec).map_err(Into::into)
    })
    .with_footprint(component_footprint)
    .with_render_plan(|spec, req| compile_base(ChromaVariant::Hd, spec, req))
    .with_memory_registration(HD_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
    .with_memory_execution_registration(HD_MEMORY_EXECUTION);
    route
}

pub fn route_base() -> mlx_gen::gen_core::RouteRecord {
    let mut route = ChromaVariant::Base.route_record();
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor_base, |spec| {
        load_base(spec).map_err(Into::into)
    })
    .with_footprint(component_footprint)
    .with_render_plan(|spec, req| compile_base(ChromaVariant::Base, spec, req))
    .with_memory_registration(BASE_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
    .with_memory_execution_registration(BASE_MEMORY_EXECUTION);
    route
}

pub fn route_flash() -> mlx_gen::gen_core::RouteRecord {
    let mut route = ChromaVariant::Flash.route_record();
    route.bindings = mlx_gen::gen_core::RouteBindings::generator(descriptor_flash, |spec| {
        load_flash(spec).map_err(Into::into)
    })
    .with_footprint(component_footprint)
    .with_render_plan(|spec, req| compile_base(ChromaVariant::Flash, spec, req))
    .with_memory_registration(FLASH_MEMORY_REGISTRATION)
    .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
    .with_memory_execution_registration(FLASH_MEMORY_EXECUTION);
    route
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::gen_core;
    use std::cell::Cell;

    /// SW-7519: every Chroma route advertises NAG from one declared capability; CFG must be off.
    #[test]
    fn nag_capability_requires_true_cfg_off_and_drives_validation() {
        for variant in [ChromaVariant::Hd, ChromaVariant::Base, ChromaVariant::Flash] {
            let caps = variant.descriptor().capabilities;
            let capability = caps.nag.expect("chroma advertises NAG");
            assert_eq!(capability, crate::config::nag_capability(variant));
            assert_eq!(capability.cfg_off_guidance, 1.0);
            assert!(capability.workspace.is_some_and(|w| w.is_valid()));
            let request = |true_cfg: Option<f32>, phi: f32| GenerationRequest {
                prompt: "a lighthouse".into(),
                true_cfg,
                features: gen_core::FeatureParams {
                    nag: Some(gen_core::NagConfig {
                        negative_prompt: "blurry".into(),
                        phi,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
                ..Default::default()
            };
            assert!(validate_request_for_variant(variant, &request(Some(1.0), 4.0)).is_ok());
            assert!(validate_request_for_variant(variant, &request(Some(4.0), 4.0)).is_err());
            assert_eq!(
                validate_request_for_variant(variant, &request(None, 4.0)).is_ok(),
                variant == ChromaVariant::Flash
            );
            let off = request(Some(4.0), 0.0);
            assert!(validate_request_for_variant(variant, &off).is_ok());
            assert!(caps.resolve_nag(&off).unwrap().is_none());
            assert!(off.negative_conditioning_prompt(false).is_none());
        }
    }

    /// The packed NAG mask is the positive caption mask, image ones, then the negative caption mask.
    #[test]
    fn nag_full_mask_follows_the_packed_row_order() {
        let pos = Array::from_slice(&[1f32, 0.], &[1, 2]);
        let neg = Array::from_slice(&[1f32, 1., 0.], &[1, 3]);
        let mask = nag_full_mask(&pos, 2, &neg).unwrap();
        assert_eq!(mask.as_slice::<f32>(), [1., 0., 1., 1., 1., 1., 0.]);
    }

    #[test]
    fn applied_adapter_controls_distinguish_scale_and_order() {
        use mlx_gen::runtime::{AdapterKind, AdapterSpec};
        let first = AdapterSpec::new("/fixture/one".into(), 0.5, AdapterKind::Lora);
        let second = AdapterSpec::new("/fixture/two".into(), 1.0, AdapterKind::Lokr);
        let source = LoadSpec::new(WeightsSource::Dir("/fixture/base".into()))
            .with_adapters(vec![first.clone(), second.clone()]);
        let scaled = LoadSpec::new(WeightsSource::Dir("/fixture/base".into())).with_adapters(vec![
            AdapterSpec::new(first.path, 0.75, first.kind),
            second.clone(),
        ]);
        let reversed =
            LoadSpec::new(WeightsSource::Dir("/fixture/base".into())).with_adapters(vec![
                second,
                AdapterSpec::new("/fixture/one".into(), 0.5, AdapterKind::Lora),
            ]);
        assert_ne!(
            applied_adapter_controls(&source),
            applied_adapter_controls(&scaled)
        );
        assert_ne!(
            applied_adapter_controls(&source),
            applied_adapter_controls(&reversed)
        );
    }

    struct DecodeSpy {
        output: Array,
        calls: Cell<usize>,
    }

    impl DecodeSpy {
        fn new(output: Array) -> Self {
            Self {
                output,
                calls: Cell::new(0),
            }
        }
    }

    impl LatentDecoder for DecodeSpy {
        fn input_latent_space(&self) -> Option<&mlx_gen::gen_core::LatentSpace> {
            Some(&mlx_gen::gen_core::FLUX1_LATENT_SPACE)
        }

        fn decode(&self, _latents: &Array) -> Result<Array> {
            self.calls.set(self.calls.get() + 1);
            Ok(self.output.clone())
        }
    }

    fn decode_fixture() -> (Array, Array) {
        let native_latent = Array::from_slice(
            &(0..(16 * 4 * 6)).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 16, 4, 6],
        );
        let packed = mlx_gen_flux::pack_latents(&native_latent, 48, 32).unwrap();
        let decoded = Array::from_slice(
            &[
                -1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, // R
                1.0, 0.5, 0.0, -0.5, -1.0, -0.25, // G
                -0.75, -0.25, 0.25, 0.75, -1.0, 1.0, // B
            ],
            &[1, 3, 1, 2, 3],
        );
        (packed, decoded)
    }

    fn legacy_decode_one(decoder: &dyn LatentDecoder, packed: &Array) -> Image {
        let unpacked = unpack_latents(packed, 48, 32).unwrap();
        let decoded = decoder
            .decode(&unpacked)
            .unwrap()
            .as_dtype(mlx_rs::Dtype::Float32)
            .unwrap();
        decoded_to_image(&decoded).unwrap()
    }

    /// SC-18309 N1: compare Chroma's packed-latent decode route against the exact pre-seam
    /// expression, including unpacking, f32 conversion, singleton-frame removal, NCHW-to-RGB
    /// layout, and denormalization. The remaining arms cover the production-only native tiled plan
    /// and the mutually exclusive PiD override, including its dynamic output geometry.
    #[test]
    fn decode_engine_keeps_native_and_pid_dispatch_byte_exact() {
        let (packed, native_output) = decode_fixture();
        let legacy_native = DecodeSpy::new(native_output.clone());
        let expected = legacy_decode_one(&legacy_native, &packed);
        let native = DecodeSpy::new(native_output);
        let cancel = CancelFlag::new();
        let got = Chroma::decode_with_vae(&native, &packed, 48, 32, None, None, &cancel).unwrap();
        assert_eq!(got, expected);
        assert_eq!(native.calls.get(), 1);

        let tiling = mlx_gen::TilingConfig::spatial_only(16, 4);
        let tiled_output = Array::from_slice(
            &[
                -1.0f32, -0.5, 0.0, 0.5, 1.0, 0.25, 1.0, 0.5, 0.0, -0.5, -1.0, -0.25, -0.75, -0.25,
                0.25, 0.75, -1.0, 1.0,
            ],
            &[1, 3, 1, 2, 3],
        );
        let legacy_tiled = DecodeSpy::new(tiled_output.clone());
        let legacy_tiled_decoded = legacy_tiled
            .decode_tiled(
                &unpack_latents(&packed, 48, 32).unwrap(),
                &tiling,
                Some(&cancel),
            )
            .unwrap()
            .as_dtype(mlx_rs::Dtype::Float32)
            .unwrap();
        let expected_tiled = decoded_to_image(&legacy_tiled_decoded).unwrap();
        let native_tiled = DecodeSpy::new(tiled_output);
        let got =
            Chroma::decode_with_vae(&native_tiled, &packed, 48, 32, None, Some(&tiling), &cancel)
                .unwrap();
        assert_eq!(got, expected_tiled);
        assert_eq!(native_tiled.calls.get(), 1);

        let native = DecodeSpy::new(Array::zeros::<f32>(&[1, 3, 1, 2, 3]).unwrap());
        let pid_output = Array::from_slice(&vec![1.0f32; 3 * 4 * 5], &[1, 3, 4, 5]);
        let legacy_pid = DecodeSpy::new(pid_output.clone());
        let expected_pid = legacy_decode_one(&legacy_pid, &packed);
        let pid = DecodeSpy::new(pid_output);
        let got =
            Chroma::decode_with_vae(&native, &packed, 48, 32, Some(&pid), None, &cancel).unwrap();
        assert_eq!(got, expected_pid);
        assert_eq!(native.calls.get(), 0);
        assert_eq!(pid.calls.get(), 1);
    }

    /// A Chroma with no loadable components — enough to exercise the request-boundary paths
    /// (`validate`, pre-run cancellation) that run before any tensor is touched. The residency is
    /// `Sequential` over loader closures that would error if invoked, but the pre-run cancel check in
    /// `Residency::run` returns before either fires (and the `*_ref`/`denoise` accessors are the only
    /// other callers — untested here).
    fn weightless(variant: ChromaVariant) -> Chroma {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent/chroma-weightless".into()))
            .with_offload_policy(OffloadPolicy::Sequential);
        Chroma {
            descriptor: variant.descriptor(),
            variant,
            residency: Residency::sequential(
                || Err(Error::Msg("weightless: text encoder not loadable".into())),
                |_use_pid| Err(Error::Msg("weightless: heavy bundle not loadable".into())),
            ),
            armed_scope: ArmedScope::new(),
            memory_strategy: crate::memory_strategy::weights_free_contract(variant.id(), &spec)
                .expect("weights-free contract"),
            loaded_spec: spec,
        }
    }

    #[test]
    fn generate_honors_pre_cancellation() {
        // F-096: an already-cancelled request must abort before any forward, returning the typed
        // `Error::Canceled` (displays as "cancelled") the cancellation contract mandates — epic 3720
        // / sc-4481. The residency seam's first action is a cancel check, so this returns before either
        // per-phase loader is invoked (no loaded weights needed).
        let model = weightless(ChromaVariant::Hd);
        let req = GenerationRequest {
            prompt: "a fox".into(),
            ..Default::default()
        };
        req.cancel.cancel();
        let mut nop = |_p: Progress| {};
        let err = model.generate(&req, &mut nop).unwrap_err();
        assert!(matches!(err, gen_core::Error::Canceled), "got: {err}");
    }

    #[test]
    fn validate_ties_size_multiple_to_pinned_stride() {
        // sc-12612: `SIZE_MULTIPLE` is the pinned stride SceneWorks ties every advertised Chroma
        // bucket to. Pin the value and mutation-check that a size which is a multiple of 8 but not
        // SIZE_MULTIPLE (16) is still rejected with the stride error, and an on-stride size passes.
        assert_eq!(SIZE_MULTIPLE, 16);
        let model = weightless(ChromaVariant::Hd);
        let off_stride = model
            .validate_impl(&GenerationRequest {
                prompt: "a fox".into(),
                width: 1000, // 125×8 — a multiple of 8 but not SIZE_MULTIPLE
                height: 1024,
                ..Default::default()
            })
            .unwrap_err()
            .to_string();
        assert!(
            off_stride.contains("multiples of 16"),
            "expected the stride error, got: {off_stride}"
        );
        assert!(model
            .validate_impl(&GenerationRequest {
                prompt: "a fox".into(),
                width: 1024, // 64×16 — on-stride
                height: 1024,
                ..Default::default()
            })
            .is_ok());
    }

    // ── sc-10840: weight-free, default-run proof that Chroma's dispatch HONORS `offload_policy`.
    // `build_residency` points at a non-existent snapshot *directory* (so the up-front precision/
    // single-file guard passes) and the discriminator is deferral:
    //   * `Sequential` captures the two per-phase loaders, touches NO weights → `Ok` + `is_sequential`.
    //   * `Resident` eager-loads the T5 encoder from the missing dir → `Err`.
    // A dispatch that ignored `offload_policy` (always `Resident`) would eager-load under a `Sequential`
    // request and fail the first assertion. The A/B real-weight test is `#[ignore]`d; this runs by
    // default.
    fn missing_snapshot_spec(policy: OffloadPolicy) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(
            "/nonexistent/chroma-residency-test-snapshot".into(),
        ))
        .with_offload_policy(policy)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let res = build_residency(
            ChromaVariant::Hd,
            &missing_snapshot_spec(OffloadPolicy::Sequential),
            &ArmedScope::new(),
        )
        .expect("Sequential must defer loads and not touch the (missing) snapshot dir");
        assert!(
            res.is_sequential(),
            "Sequential policy must build a Sequential (deferred) residency"
        );
    }

    /// **The [`ArmedScope`] side channel's safety argument, as a test rather than a paragraph.**
    ///
    /// The shared residency hands its loaders one `streamable: bool` and has no scope axis, so the
    /// rung-4 component scope reaches them through shared mutable state. That is only safe because
    /// of a coupling this provider enforces: rung 4 declares `StagedResidency` as an
    /// `EngagedInSameRequest` prerequisite and
    /// [`crate::memory_strategy::transformer_window`] refuses a windowed request that is not
    /// staged — and a staged request always evicts the warm pair and re-runs BOTH loaders, so the
    /// value is consumed by the same request that wrote it.
    ///
    /// Three things are asserted, each of which would break the argument on its own:
    ///
    /// 1. the loaders of a staged request observe the scope armed immediately before it;
    /// 2. a scope CHANGE re-runs both loaders rather than being served by a stale warm pair;
    /// 3. the coupling that makes (1) and (2) sufficient — rung 4 without rung 1 is refused — still
    ///    holds, so no unstaged request can ever reach a loader with a scope armed for another one.
    ///
    /// Weights-free: the loaders record what they were handed and return a unit bundle, so this runs
    /// without a snapshot.
    #[test]
    fn rung_four_scope_is_read_by_the_loaders_of_the_same_request() {
        use mlx_gen::gen_core::{GenerationMemory, TransformerComponent};
        use std::sync::{Arc, Mutex};

        let observed: Arc<Mutex<Vec<(&'static str, bool)>>> = Arc::new(Mutex::new(Vec::new()));
        let scope = ArmedScope::new();
        let (text_log, heavy_log) = (Arc::clone(&observed), Arc::clone(&observed));
        let (scope_text, scope_heavy) = (scope.clone(), scope.clone());
        // The same `streamable && scope.get()…includes_*` composition `build_residency` applies,
        // over loaders that record instead of loading.
        let residency = Residency::<u8, u8>::request_scoped_from_policy(
            OffloadPolicy::Sequential,
            move |streamable| {
                let armed = streamable
                    && scope_text
                        .get()
                        .is_some_and(|component| component.includes_text_encoder());
                text_log.lock().unwrap().push(("text", armed));
                Ok(0)
            },
            move |_use_pid, streamable| {
                let armed = streamable
                    && scope_heavy
                        .get()
                        .is_some_and(|component| component.includes_dit());
                heavy_log.lock().unwrap().push(("heavy", armed));
                Ok(0)
            },
        )
        .expect("weights-free residency");

        let lifetimes = crate::memory_strategy::component_lifetimes(crate::CHROMA1_HD_ID)
            .expect("chroma component lifetimes");
        let run = |component: Option<TransformerComponent>| {
            scope.set(component);
            residency
                .stage_driver(None, lifetimes.clone(), true, component.is_some())
                .expect("stage driver")
                .run_two_phase(
                    &CancelFlag::new(),
                    false,
                    &mut |_| {},
                    |_| Ok(()),
                    |_| Ok(()),
                    |_, _, _| Ok(()),
                )
                .expect("staged request")
        };

        // (1) Each scope reaches exactly the loader it names, in the request that armed it.
        for (component, expect_text, expect_heavy) in [
            (Some(TransformerComponent::Dit), false, true),
            (Some(TransformerComponent::TextEncoder), true, false),
            (Some(TransformerComponent::Both), true, true),
            (None, false, false),
        ] {
            observed.lock().unwrap().clear();
            run(component);
            assert_eq!(
                *observed.lock().unwrap(),
                vec![("text", expect_text), ("heavy", expect_heavy)],
                "scope {component:?} did not reach the loaders of its own request"
            );
        }

        // (2) A scope change cannot be served by a stale pair: a staged request evicts and re-runs
        // both loaders every time, which is what makes the shared cell safe to read here.
        observed.lock().unwrap().clear();
        run(Some(TransformerComponent::Dit));
        run(Some(TransformerComponent::TextEncoder));
        assert_eq!(
            *observed.lock().unwrap(),
            vec![
                ("text", false),
                ("heavy", true),
                ("text", true),
                ("heavy", false)
            ],
            "a scope change must re-run both loaders rather than reuse the previous arming"
        );

        // (3) The coupling the whole argument rests on: rung 4 without rung 1 in the same request is
        // refused, so an UNSTAGED request can never reach a loader carrying another request's scope.
        let unstaged = GenerationRequest {
            memory: Some(GenerationMemory {
                stage_residency: false,
                stream_transformer_blocks: true,
                transformer_window_size: Some(crate::memory_strategy::TRANSFORMER_WINDOW_SIZE),
                transformer_window_component: Some(
                    crate::memory_strategy::TRANSFORMER_WINDOW_COMPONENT,
                ),
                ..Default::default()
            }),
            ..Default::default()
        };
        let error = crate::memory_strategy::transformer_window(&unstaged, crate::CHROMA1_BASE_ID)
            .expect_err("rung 4 without rung 1 must be refused");
        assert!(
            error.to_string().contains("staged residency"),
            "the coupling must be refused by name, got: {error}"
        );
    }

    #[test]
    fn build_residency_resident_eager_loads_and_fails_on_missing_snapshot() {
        let err = build_residency(
            ChromaVariant::Hd,
            &missing_snapshot_spec(OffloadPolicy::Resident),
            &ArmedScope::new(),
        )
        .err()
        .expect("Resident must eager-load and fail on a missing snapshot dir");
        let msg = err.to_string();
        assert!(
            !msg.contains("single .safetensors file") && !msg.contains("precision override"),
            "expected an eager-load failure, not the up-front guard: {msg}"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_tiled_vae_decode_parity() {
        use mlx_gen::codecs::LatentDecoder;
        use mlx_gen::tiling::TilingConfig;
        use mlx_gen_z_image::vae::{Vae, VaeDecoderConfig};
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../mlx-gen-z-image/tests/fixtures/vae_decoder.safetensors");
        let w = mlx_gen::weights::Weights::from_file(&fixture).unwrap();
        let cfg = VaeDecoderConfig {
            up_blocks: vec![(3, true), (3, false)],
        };
        let vae = Vae::from_weights(&w, "", &cfg).unwrap();
        let latent = w.require("in.latent").unwrap().clone();

        let full = LatentDecoder::decode(&vae, &latent).unwrap();
        let tiling = TilingConfig::spatial_only(8, 0);
        let tiled = LatentDecoder::decode_tiled(&vae, &latent, &tiling, None).unwrap();
        let max_diff = full
            .subtract(&tiled)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            max_diff < 1e-4,
            "mlx chroma full vs tiled VAE decode max_diff={max_diff}"
        );

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED model::tests::resident_vs_optimized_tiled_vae_decode_parity");
    }
}
