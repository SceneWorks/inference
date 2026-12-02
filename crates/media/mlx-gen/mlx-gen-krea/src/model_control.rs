//! `KreaTurboControl` — the Krea 2 Turbo **pose-ControlNet** variant (sc-8465, epic 8459 S5): strict
//! pose conditioning via a trained control branch overlaid on the frozen Krea 2 Turbo base, registered
//! as its own `Generator` (`krea_2_turbo_control`). The MLX twin of the candle `Krea2Control` provider
//! (candle-gen-krea, sc-8464) — same 8-step CFG-free Turbo sampler, same single-forward residual
//! injection, same `control_scale` semantics.
//!
//! Identical to [`crate::model::Krea`] (Turbo) except a [`Krea2ControlBranch`] rides the DiT and
//! `generate` threads a VAE-encoded pose skeleton through it. [`load`] needs the base snapshot
//! (`spec.weights`, either a dense `krea/Krea-2-Turbo` diffusers tree or a packed Q4/Q8 turnkey) and
//! the control overlay checkpoint (`spec.control`). Pose-only with bf16 activations (the base weights
//! may be dense or Q4/Q8; no negative prompt or guidance), mirroring the candle
//! `krea_2_turbo_control` engine.

use mlx_gen::gen_core;
use mlx_gen::{
    require_base_snapshot, require_control, AcceptedControlKinds, ConditioningKind, ControlBranch,
    Error, GenerationOutput, GenerationRequest, Generator, LatentDecoder, LoadSpec,
    ModelDescriptor, Precision, Progress, Quant, Residency, Result, WeightsSource,
    BASE_SNAPSHOT_COMPONENT, VAE_COMPONENT,
};
use mlx_gen_wan::OwnedWanSingleFrameDecoder;

use mlx_gen::default_seed;

use std::path::Path;

use crate::config::Krea2Config;
use crate::control::Krea2ControlBranch;
use crate::pipeline::{maybe_apply_style_gain, KreaHeavy, KreaText, TurboOptions};

/// Registry id for the Krea 2 Turbo pose-ControlNet variant. Matches the SceneWorks worker's
/// `STRICT_CONTROL_ENGINES` `krea_2_turbo_control` id and the candle lane, so one id serves both
/// backends (the worker's OS/feature cfg picks the MLX vs candle provider).
pub const KREA_2_TURBO_CONTROL_ID: &str = "krea_2_turbo_control";

/// Turbo default steps (CFG-free distilled few-step), shared with the base [`crate::model`] Turbo path.
const DEFAULT_STEPS: u32 = 8;

/// Primary typed route declaration for Krea 2 Turbo pose-ControlNet (`REG-1`, `AP5`).
pub fn route_control() -> gen_core::RouteRecord {
    let mut route = crate::model::route_turbo();
    route.route_id = KREA_2_TURBO_CONTROL_ID;
    route.structure.conditioning.kinds = vec![ConditioningKind::Control];
    route.structure.conditioning.control_kinds =
        Some(AcceptedControlKinds::Only(vec![mlx_gen::ControlKind::Pose]));
    route.structure.conditioning.pass0_requirement =
        gen_core::Pass0ConditioningRequirement::RequiresControl;
    route.structure.conditioning.modules = vec!["krea2_pose_controlnet"];
    route.structure.denoiser =
        gen_core::ModelBinding::family_model(gen_core::FamilyModelSpec::new("krea2_dit_control"));
    route.structure.adapters.install_policy = gen_core::AdapterInstallPolicy::BaseDenoiserOnly;
    route.structure.weight_plan.requires_control_overlay = true;
    route.structure.weight_plan.plan = Some(crate::weight_plan::krea_control_weight_plan());
    route.structure.memory_contract =
        Some(crate::memory_strategy::krea_control_memory_contract_spec());
    route.bindings =
        gen_core::RouteBindings::generator(descriptor, |spec| load(spec).map_err(Into::into))
            .with_footprint(crate::model::control_component_footprint)
            .with_memory_registration(MEMORY_REGISTRATION)
            .with_memory_runtime_facts(crate::memory_strategy::runtime_facts)
            .with_memory_load_validation(crate::memory_strategy::validate_load)
            .with_memory_behavior_registration(MEMORY_BEHAVIOR_REGISTRATION)
            .with_memory_execution_registration(MEMORY_EXECUTION_REGISTRATION);
    route
}

/// Krea 2 Turbo pose-control identity + capabilities, computed from `route_control`.
pub fn descriptor() -> ModelDescriptor {
    route_control().compute_descriptor()
}

/// A loaded Krea 2 Turbo pose-control generator: the cached descriptor + a component-residency strategy
/// (the base Turbo text phase + DiT/VAE + the pose control branch).
pub struct KreaTurboControl {
    descriptor: ModelDescriptor,
    memory_strategy: gen_core::MemoryProviderContract,
    loaded_precision: Precision,
    loaded_quant: Option<Quant>,
    adapters: Vec<mlx_gen::AdapterSpec>,
    /// Constructor-time pins retained for every deferred imported base/control reopen.
    _native_dit: Option<mlx_gen::PinnedWeightsFile>,
    _native_control: Option<mlx_gen::PinnedWeightsFile>,
    /// Physical block-reopen eligibility for this exact load. Imported File contracts keep rung 4
    /// Missing until source-specific evidence exists, so this must not be derived from capability
    /// support; it only permits an explicit, eligible request to use the already-pinned stream seam.
    streamable_transformer: bool,
    /// Component-residency strategy (epic 10834 Phase 1, sc-11101; hoisted to the shared seam in
    /// sc-11125), selected from [`LoadSpec::offload_policy`]. `Resident` (default) holds the text phase +
    /// DiT + VAE + branch warm; `Sequential` holds only the per-phase loader closures and re-loads per
    /// generation in phase order (encode → **drop the text phase** → denoise/decode), bounding peak
    /// unified memory to `max(text, DiT+VAE+branch)`. Base weights may be dense bf16 or packed Q4/Q8
    /// (sc-11727); a packed base further lowers the `DiT+VAE+branch` term. The [`Residency`] seam owns the
    /// eval/drop/clear discipline, the stage-boundary cancel checks, and the error-safe cache flush.
    residency: Residency<KreaText, ControlHeavyOwned>,
}

/// The heavy render-phase components for pose control: the single-stream DiT + VAE ([`KreaHeavy`]) plus
/// the pose [`Krea2ControlBranch`] — which is a SECOND heavy component that stays on the heavy side (it
/// rides the DiT), mirroring qwen-image-control's `QwenControlHeavyOwned`. Owned by the `Resident`
/// components or a `Sequential` generate.
struct ControlHeavyOwned {
    heavy: KreaHeavy,
    branch: Krea2ControlBranch,
    alternate_decoder: Option<OwnedWanSingleFrameDecoder>,
    /// The effective base-DiT quant tier (`None` = dense bf16). Captured at load so the render-time
    /// geometry safety check can weigh the resident-weight footprint without re-deriving it from the
    /// (post-quant) modules.
    base_tier: Option<Quant>,
    /// The tier the pose branch was actually packed to at load (sc-15799): it follows the base tier,
    /// with the declared q4 → q8 floor, and is `None` only for a dense branch. Feeds the same geometry
    /// safety check.
    branch_tier: Option<Quant>,
    /// Architecture config, retained for the decode-tiling cost model (block/hidden/FFN widths).
    cfg: Krea2Config,
}

/// A borrow of the pose-control heavy components, so the render loop runs identically whether they are
/// held resident or were just loaded by the `Sequential` path.
struct ControlHeavyRef<'a> {
    heavy: &'a KreaHeavy,
    branch: &'a Krea2ControlBranch,
    alternate_decoder: Option<&'a OwnedWanSingleFrameDecoder>,
}

impl ControlHeavyOwned {
    fn as_ref(&self) -> ControlHeavyRef<'_> {
        ControlHeavyRef {
            heavy: &self.heavy,
            branch: &self.branch,
            alternate_decoder: self.alternate_decoder.as_ref(),
        }
    }
}

fn selected_decode_tiling(
    memory: Option<gen_core::GenerationMemory>,
) -> Result<Option<mlx_gen::tiling::TilingConfig>> {
    match memory {
        Some(memory) if memory.tile_vae_decode => Ok(Some(
            crate::memory::requested_control_decode_tiling(memory)?,
        )),
        _ => Ok(None),
    }
}

/// The exact output geometry requested for a pose-control render. Keeping this as a production seam
/// prevents the feasibility gate, control preprocessing, and render options from independently
/// resolving (or silently rewriting) width and height.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RequestedControlGeometry {
    width: u32,
    height: u32,
}

impl RequestedControlGeometry {
    fn from_request(req: &GenerationRequest) -> Self {
        Self {
            width: req.width,
            height: req.height,
        }
    }

    /// Dimensions supplied to the feasibility model. Render-facing access is available only after
    /// [`Self::require_feasible`] succeeds.
    fn feasibility_dimensions(self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn require_feasible(self, feasible: bool) -> Result<AdmittedControlGeometry> {
        crate::memory::require_control_geometry(self.width, self.height, feasible)?;
        Ok(AdmittedControlGeometry(self))
    }

    /// Run control preprocessing only after this exact requested geometry passes the feasibility
    /// gate. The callback seam keeps the ordering and dimension propagation weight-free-testable.
    fn prepare_after_feasibility<T>(
        self,
        feasible: bool,
        prepare: impl FnOnce(u32, u32) -> Result<T>,
    ) -> Result<(AdmittedControlGeometry, T)> {
        let admitted = self.require_feasible(feasible)?;
        let (width, height) = admitted.dimensions();
        let prepared = prepare(width, height)?;
        Ok((admitted, prepared))
    }
}

/// Requested geometry after the memory gate has admitted it. Both control preprocessing and the
/// render options consume this value, so neither can diverge from the dimensions that were checked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AdmittedControlGeometry(RequestedControlGeometry);

impl AdmittedControlGeometry {
    fn dimensions(self) -> (u32, u32) {
        (self.0.width, self.0.height)
    }

    fn turbo_options(
        self,
        req: &GenerationRequest,
        steps: usize,
        seed: u64,
        transformer_window_size: Option<usize>,
    ) -> TurboOptions {
        TurboOptions {
            width: self.0.width,
            height: self.0.height,
            steps,
            seed,
            sampler: req.sampler.as_deref().map(str::to_owned),
            scheduler: req.scheduler.as_deref().map(str::to_owned),
            transformer_window_size,
            memory: req.memory.unwrap_or_default(),
            provider_id: KREA_2_TURBO_CONTROL_ID,
        }
    }
}

/// Construct a [`KreaTurboControl`] from a [`LoadSpec`].
///
/// `spec.weights` must be a [`mlx_gen::WeightsSource::Dir`] `krea/Krea-2-Turbo` snapshot (`transformer/
/// text_encoder/ vae/ tokenizer/`) — a dense bf16 tier OR a pre-packed Q4/Q8 turnkey — and `spec.control`
/// (required) the converted MLX pose overlay (`control_step5000` — a single `.safetensors` `File`, or a
/// `Dir` of shards). Raw-trained LoRA/LoKr in `spec.adapters` install onto the base DiT (the branch is
/// never an adapter target). Quantization is supported (sc-11727): a pre-packed snapshot runs a true
/// packed forward directly, and a dense snapshot + `spec.quantize` quantizes the base at load — either way
/// only the base DiT/TE pack; the pose overlay itself stays the bf16 it was trained as.
///
/// Component residency (epic 10834 Phase 1, sc-11101; hoisted to the shared [`Residency::from_policy`]
/// seam in sc-11126, F-180): `Resident` (default) builds every component now and holds it warm;
/// `Sequential` keeps only the spec and re-loads per generate in phase order (encode → drop the text
/// phase → denoise/decode). Both use the same per-phase loaders, so the components are byte-identical.
/// Validity (base present, control present, bf16 activations, and only supported Q4/Q8 packing) is
/// checked up front either way.
pub fn load(spec: &LoadSpec) -> Result<Box<dyn Generator>> {
    // Fail fast — validate the whole spec up front for BOTH residencies (mirrors the pre-sc-11101 load
    // order): bf16 activations, a base snapshot, the required control overlay, and any requested
    // supported Q4/Q8 weight packing.
    validate_control_spec(spec)?;
    if matches!(spec.weights, WeightsSource::File(_)) {
        return Ok(Box::new(build_native_krea_control_from_spec(spec)?));
    }
    // A Dir-backed base may still select a single-file pose overlay. Pin that overlay once at
    // construction and retain the pin across every sequential reopen, exactly like the imported-DiT
    // path below. The cloned spec points at the pin's canonical loader path.
    let pinned_control = pin_control_source(spec)?;
    let mut pinned_spec = spec.clone();
    if let Some(control) = &pinned_control {
        pinned_spec.control = Some(WeightsSource::File(control.loader_path().to_path_buf()));
    }
    let loaded_quant =
        crate::model::effective_base_quant_tier(&pinned_spec, KREA_2_TURBO_CONTROL_ID)?;
    let memory_strategy = match &pinned_control {
        Some(control) => control.read_unchanged(|_| {
            crate::memory_strategy::memory_strategy_contract(KREA_2_TURBO_CONTROL_ID, &pinned_spec)
                .map_err(Error::from)
        })?,
        None => {
            crate::memory_strategy::memory_strategy_contract(KREA_2_TURBO_CONTROL_ID, &pinned_spec)?
        }
    };
    let residency = build_control_residency_with_pin(&pinned_spec, pinned_control.clone())?;
    let streamable_transformer = memory_strategy.lifecycle.transformer_window_materialization;
    Ok(Box::new(KreaTurboControl {
        descriptor: descriptor(),
        memory_strategy,
        loaded_precision: spec.precision,
        loaded_quant,
        adapters: spec.adapters.clone(),
        _native_dit: None,
        _native_control: pinned_control,
        streamable_transformer,
        residency,
    }))
}

/// Build a Krea 2 Turbo **pose-control** generator around a **community single-file** DiT checkpoint
/// (the control sibling of [`crate::model::load_from_native_dit_file`], which serves the imported
/// t2i/img2img/edit surfaces): `dit_file` is a ComfyUI-exported Krea 2 DiT (native-mmdit keys, dense
/// bf16 or the descriptor-validated plain int8-per-row format), `base_snapshot_dir` a resident
/// turnkey snapshot supplying the shared text encoder / VAE / tokenizer / architecture config, and
/// `control` the trained pose control-branch overlay (`control_step5000`-style `.safetensors`). The
/// branch is architecturally independent of the DiT's weights — a `control_scale`-scaled RMS-clamped
/// residual folded onto the frozen base at load — so a same-shape imported fine-tune composes with it
/// exactly as the builtin Turbo DiT does.
///
/// Assembly: the DiT loads through the same fail-closed native path as the t2i entrypoint
/// ([`crate::loader::load_transformer_from_native_file`] — key-remap, coverage/shape validation
/// against the base tier's architecture config), `adapters` (Raw-trained LoRA/LoKr) install onto the
/// imported DiT before residency is finalized (the branch is never an adapter target), and the pose
/// branch loads from `control` exactly as the snapshot control load does. Branch tier follows the
/// requested load-time base-DiT tier (sc-15799): Q8 keeps a Q8 branch, Q4 uses the declared Q8 branch
/// floor, and no quantization request keeps both base and branch dense. A native I8 file is first
/// materialized as bf16, then an explicit supported Q4/Q8 request quantizes the loaded base.
///
/// The memory contract keeps the `krea_2_turbo_control` provider identity and calibration fingerprint
/// so same-provider evidence resolves through the same selectors; the pinned File source can also
/// participate in the provider's staged lifecycle.
pub fn load_control_from_native_dit_file(
    dit_file: impl AsRef<Path>,
    base_snapshot_dir: impl AsRef<Path>,
    control: impl AsRef<Path>,
    adapters: &[mlx_gen::AdapterSpec],
) -> Result<Box<dyn Generator>> {
    let mut spec = LoadSpec::new(WeightsSource::File(dit_file.as_ref().to_path_buf()))
        .with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(base_snapshot_dir.as_ref().to_path_buf()),
        )
        .with_control(WeightsSource::File(control.as_ref().to_path_buf()))
        .with_adapters(adapters.to_vec());
    spec.prepare_file_sources()?;
    load(&spec)
}

/// The concrete-[`KreaTurboControl`] assembly behind [`load_control_from_native_dit_file`] (which
/// boxes the result) — the control twin of [`crate::model::build_native_krea`], returning the
/// concrete type so in-crate harnesses can exercise the assembly directly.
#[cfg(test)]
pub(crate) fn build_native_krea_control(
    dit_file: impl AsRef<Path>,
    base_snapshot_dir: impl AsRef<Path>,
    control: impl AsRef<Path>,
    adapters: &[mlx_gen::AdapterSpec],
) -> Result<KreaTurboControl> {
    let mut spec = LoadSpec::new(WeightsSource::File(dit_file.as_ref().to_path_buf()))
        .with_component(
            BASE_SNAPSHOT_COMPONENT,
            WeightsSource::Dir(base_snapshot_dir.as_ref().to_path_buf()),
        )
        .with_control(WeightsSource::File(control.as_ref().to_path_buf()))
        .with_adapters(adapters.to_vec());
    spec.prepare_file_sources()?;
    build_native_krea_control_from_spec(&spec)
}

fn build_native_krea_control_from_spec(spec: &LoadSpec) -> Result<KreaTurboControl> {
    validate_control_spec(spec)?;
    let WeightsSource::File(_) = &spec.weights else {
        return Err(Error::Msg(format!(
            "{KREA_2_TURBO_CONTROL_ID}: imported control assembly requires a single-file DiT"
        )));
    };
    let native_dit = spec
        .weights_file_pin()?
        .expect("File weights must resolve to a pin");
    let base = require_base_snapshot(spec, KREA_2_TURBO_CONTROL_ID)?.to_path_buf();
    let pinned_control =
        match require_control(spec, KREA_2_TURBO_CONTROL_ID, "Krea 2 pose control overlay")? {
            WeightsSource::File(path) => Some(spec.file_pin_for(path)?),
            WeightsSource::Dir(_) => None,
        };
    let mut pinned_spec = spec.clone();
    pinned_spec.weights = WeightsSource::File(native_dit.loader_path().to_path_buf());
    if let Some(control) = &pinned_control {
        pinned_spec.control = Some(WeightsSource::File(control.loader_path().to_path_buf()));
    }
    // Physical File streaming and public authorization are separate. The explicit
    // Sequential + Deferred path may reopen the retained DiT pin, while the contract below remains
    // rung-4 Missing until File-specific evidence is promoted.
    let reopenable = crate::model::native_file_streamable(spec)?;
    let build_memory_contract = || {
        crate::memory_strategy::native_memory_strategy_contract_from_spec(
            KREA_2_TURBO_CONTROL_ID,
            &pinned_spec,
            &base,
            false,
        )
        .map_err(Error::from)
    };
    let memory_strategy = native_dit.read_unchanged(|_| match &pinned_control {
        Some(control) => control.read_unchanged(|_| build_memory_contract()),
        None => build_memory_contract(),
    })?;
    let text_base = base.clone();
    let text_encoder_source =
        crate::model::runtime_encoder_contract().source_for_load(spec, &base)?;
    let expected_text_encoder_bits = crate::model::native_text_encoder_expected_quant_bits(&base)?;
    let text_encoder_load_time_quant_bits = text_encoder_source
        .load_time_quant_bits(expected_text_encoder_bits, KREA_2_TURBO_CONTROL_ID)?;
    let heavy_base = base;
    let heavy_spec = spec.clone();
    let heavy_dit = native_dit.clone();
    let heavy_control = pinned_control.clone();
    let residency = Residency::from_policy(
        spec.offload_policy,
        move || {
            crate::model::load_krea_text_resolved(
                &text_base,
                &text_encoder_source,
                text_encoder_load_time_quant_bits,
            )
        },
        move |_use_pid| {
            load_native_control_heavy(
                &heavy_spec,
                &heavy_base,
                &heavy_dit,
                heavy_control.as_ref(),
                reopenable,
            )
        },
    )?;
    Ok(KreaTurboControl {
        descriptor: descriptor(),
        memory_strategy,
        loaded_precision: spec.precision,
        loaded_quant: spec.quantize,
        adapters: spec.adapters.clone(),
        _native_dit: Some(native_dit),
        _native_control: pinned_control,
        streamable_transformer: reopenable,
        residency,
    })
}

fn load_native_control_heavy(
    spec: &LoadSpec,
    base: &Path,
    dit_file: &mlx_gen::PinnedWeightsFile,
    pinned_control: Option<&mlx_gen::PinnedWeightsFile>,
    streamable: bool,
) -> Result<ControlHeavyOwned> {
    let cfg = Krea2Config::from_snapshot(base)?;
    let dit = if let Some(quant) = spec.quantize {
        crate::loader::load_transformer_from_pinned_native_file_bounded(dit_file, &cfg, |dit| {
            if !spec.adapters.is_empty() {
                spec.read_files_unchanged(
                    spec.adapters.iter().map(|adapter| &adapter.path),
                    || dit.apply_adapters_strict(&spec.adapters, true),
                )?;
            }
            dit.quantize(quant.bits())
        })?
    } else {
        crate::loader::load_transformer_from_pinned_native_file_with_stream(
            dit_file, &cfg, streamable,
        )?
    };
    let vae = crate::vae::load_vae(base)?;
    let mut heavy = KreaHeavy::from_parts(dit, vae);
    if spec.quantize.is_none() && !spec.adapters.is_empty() {
        spec.read_files_unchanged(spec.adapters.iter().map(|adapter| &adapter.path), || {
            heavy.apply_adapters(&spec.adapters)
        })?;
    }
    let base_bits = spec.quantize.map(Quant::bits);
    let branch_bits = crate::memory::control_branch_quant_bits(base_bits);
    let control = require_control(spec, KREA_2_TURBO_CONTROL_ID, "Krea 2 pose control overlay")?;
    let branch = match (pinned_control, branch_bits) {
        (Some(pinned), Some(bits)) => {
            Krea2ControlBranch::from_pinned_file_bounded(pinned, &cfg, bits)?
        }
        (Some(pinned), None) => Krea2ControlBranch::from_pinned_file(pinned, &cfg)?,
        (None, Some(bits)) => Krea2ControlBranch::from_source_bounded(control, &cfg, bits)?,
        (None, None) => Krea2ControlBranch::from_source(control, &cfg)?,
    };
    let alternate_decoder = mlx_gen_wan::load_selected_single_frame_decoder(spec, &descriptor())?;
    Ok(ControlHeavyOwned {
        heavy,
        branch,
        alternate_decoder,
        base_tier: tier_from_bits(base_bits),
        branch_tier: tier_from_bits(branch_bits),
        cfg,
    })
}

/// The **source-independent** load axes the pose-control composition accepts: bf16 activation
/// precision, only the base-snapshot and alternate-decoder components, and an executable Wan decoder
/// selection. Quant is allowed (sc-11727) — a pre-packed snapshot or a `spec.quantize` request both
/// pack only the base DiT/TE, leaving activations bf16 — so there is no quant rejection here.
///
/// Split out of [`validate_control_spec`] (sc-18451) so the weights-free registry surface can apply
/// exactly these axes. That surface's witness is a synthetic snapshot path carrying neither the base
/// snapshot component nor the pose overlay, so it cannot run the presence checks below; sharing this
/// one function is what stops the published declaration from admitting an axis the loader refuses.
pub(crate) fn validate_control_load_axes(spec: &LoadSpec) -> Result<()> {
    spec.validate_prepared_file_pins()?;
    if spec.precision != Precision::Bf16 {
        return Err(Error::Msg(format!(
            "{KREA_2_TURBO_CONTROL_ID}: only the default bf16 activation precision is wired (drop the \
             precision override); Q4/Q8 weight packing is orthogonal and IS supported"
        )));
    }
    mlx_gen::gen_core::reject_unknown_components(
        spec,
        &[BASE_SNAPSHOT_COMPONENT, VAE_COMPONENT],
        KREA_2_TURBO_CONTROL_ID,
    )?;
    mlx_gen_wan::validate_selected_single_frame_decoder(spec, &descriptor())?;
    Ok(())
}

/// The up-front spec validation shared by [`load`] and [`build_control_residency`] (fail-fast for BOTH
/// residencies): the [`validate_control_load_axes`] axes plus a base snapshot dir and the required pose
/// overlay.
pub(crate) fn validate_control_spec(spec: &LoadSpec) -> Result<()> {
    validate_control_load_axes(spec)?;
    let _ = require_base_snapshot(spec, KREA_2_TURBO_CONTROL_ID)?;
    let _ = require_control(spec, KREA_2_TURBO_CONTROL_ID, "Krea 2 pose control overlay")?;
    if matches!(spec.weights, WeightsSource::File(_))
        && (spec.ip_adapter.is_some()
            || !spec.extra_controls.is_empty()
            || spec.pid.is_some()
            || spec.identity.is_some())
    {
        return Err(Error::Unsupported(format!(
            "{KREA_2_TURBO_CONTROL_ID}: imported pose control does not accept IP-adapter, extra-control, PiD, or identity fields"
        )));
    }
    Ok(())
}

/// The policy→[`Residency`] dispatch, routed through the single [`Residency::from_policy`] seam
/// (sc-11101; hoisted to the shared seam in sc-11126, F-180) so the `match offload_policy` lives in one
/// place rather than a bespoke per-crate copy. `Resident` eager-loads the text phase + heavy bundle now;
/// `Sequential` captures the two per-phase loaders and loads nothing now, deferring each to
/// [`Residency::run`]. Both go through the same [`crate::model::load_krea_text`] / [`load_control_heavy`],
/// so the `Resident` composition is byte-identical to the pre-seam one. Quant packs only the base DiT/TE
/// (sc-11727) and there is no re-quant across residencies (both share the load→adapt→quantize order), so
/// no F-181 concern; the pose branch carries no PiD overlay, so the seam's `use_pid` arg is unused. The
/// deferral is weight-free-testable: under
/// `Sequential` this touches no component weights, so a dispatch that mapped `Sequential → Resident`
/// (ignoring `offload_policy`) would eager-load here and fail the "Sequential defers" unit test.
#[cfg(test)]
fn build_control_residency(spec: &LoadSpec) -> Result<Residency<KreaText, ControlHeavyOwned>> {
    let pinned_control = pin_control_source(spec)?;
    let mut pinned_spec = spec.clone();
    if let Some(control) = &pinned_control {
        pinned_spec.control = Some(WeightsSource::File(control.loader_path().to_path_buf()));
    }
    build_control_residency_with_pin(&pinned_spec, pinned_control)
}

fn pin_control_source(spec: &LoadSpec) -> Result<Option<mlx_gen::PinnedWeightsFile>> {
    match require_control(spec, KREA_2_TURBO_CONTROL_ID, "Krea 2 pose control overlay")? {
        WeightsSource::File(path) => Ok(Some(spec.file_pin_for(path)?)),
        WeightsSource::Dir(_) => Ok(None),
    }
}

fn build_control_residency_with_pin(
    spec: &LoadSpec,
    pinned_control: Option<mlx_gen::PinnedWeightsFile>,
) -> Result<Residency<KreaText, ControlHeavyOwned>> {
    // Up-front fail-fast for both policies (precision + base dir + control present), so a direct call
    // (e.g. the F-180 unit test) rejects an invalid spec exactly as `load` does.
    validate_control_spec(spec)?;
    let spec_text = spec.clone();
    let spec_heavy = spec.clone();
    let heavy_control = pinned_control;
    Residency::from_policy(
        spec.offload_policy,
        move || {
            let root = require_base_snapshot(&spec_text, KREA_2_TURBO_CONTROL_ID)?;
            // Reuse the txt2img text loader so the Qwen3-VL TE packs identically (sc-11727): pre-packed
            // auto-detects, dense + `spec.quantize` quantizes at load, activations stay bf16.
            crate::model::load_krea_text(&spec_text, root, KREA_2_TURBO_CONTROL_ID)
        },
        move |_use_pid| {
            let root = require_base_snapshot(&spec_heavy, KREA_2_TURBO_CONTROL_ID)?;
            load_control_heavy(&spec_heavy, root, heavy_control.as_ref())
        },
    )
}

/// Load the pose-control heavy phase — the base DiT + VAE ([`KreaHeavy`]), Raw-trained LoRA/LoKr on the
/// base DiT (the branch is never an adapter target), the optional base-DiT quantize, then the pose branch
/// (`spec.control`). Factored so `Sequential` loads these AFTER the text phase is dropped. `spec.control`
/// was already validated present by [`load`]; re-requiring it here keeps the `Sequential` per-generate
/// path self-contained.
///
/// Quant order mirrors the txt2img lane (sc-11727): install adapters, THEN quantize, so the residual
/// stacks over the (possibly already-packed) base. A pre-packed snapshot needs no `spec.quantize` — the
/// auto-detecting loader already built packed Linears in [`KreaHeavy::from_snapshot`], and
/// [`crate::model::load_time_quant_bits`] returns `None` (or errors on a bit mismatch).
///
/// The pose branch loads bf16 from its overlay (it carries no `.scales`), then is packed to the tier
/// **tier integrity** assigns it (sc-15799): [`crate::memory::control_branch_quant_bits`] of the base
/// width — q8 base ⇒ q8 branch, q4 base ⇒ q8 branch (the declared, measured floor), dense base ⇒ dense
/// branch. It is still a LOAD-TIME decision (a resident weight can't be re-packed mid-render) but it is
/// no longer a budget-gated *lever*: the sc-11748 gate kept a bf16 branch on any machine with headroom,
/// which left **~3.3 GB** of precision the user did not ask for resident on a q8 render — the branch's
/// projections are 3.30 B params ≈ 6.6 GB bf16 against ~3.3 GB packed at q8
/// ([`crate::memory`] / `gen_core::tier_integrity`). (NOT the 8.4 GB the catalog's `branchPackSaveGb`
/// once claimed: 8.4 exceeds the whole branch, so it was never a weight-side quantity; the key is
/// retracted and sc-16013 owns the re-measure.) `control_scale == 0` stays bit-exact to the base at any
/// tier.
fn load_control_heavy(
    spec: &LoadSpec,
    root: &Path,
    pinned_control: Option<&mlx_gen::PinnedWeightsFile>,
) -> Result<ControlHeavyOwned> {
    let plan = crate::model::resolve_load_plan(spec, root, KREA_2_TURBO_CONTROL_ID)?;
    let streamable_transformer = matches!(spec.offload_policy, mlx_gen::OffloadPolicy::Sequential)
        && matches!(
            spec.load_shape,
            mlx_gen::gen_core::LoadShape::DeferredMaterialization
        )
        && !crate::model::adapters_have_diff_patch_for_spec(spec)?
        && plan.load_time_quant_bits.is_none();
    let mut heavy = KreaHeavy::from_snapshot_with_stream(root, streamable_transformer)?;
    if !spec.adapters.is_empty() {
        spec.read_files_unchanged(spec.adapters.iter().map(|adapter| &adapter.path), || {
            heavy.apply_adapters(&spec.adapters)
        })?;
    }
    if let Some(bits) = crate::model::load_time_quant_bits(spec, root, KREA_2_TURBO_CONTROL_ID)? {
        heavy.quantize(bits)?;
    }
    let control = require_control(spec, KREA_2_TURBO_CONTROL_ID, "Krea 2 pose control overlay")?;
    let cfg = Krea2Config::from_snapshot(root)?;
    // sc-15799 — tier integrity. The pose overlay always loads bf16 (it ships no `.scales`); pack it to
    // the tier the base tier implies, whether the base was packed at load or arrived pre-packed. No
    // device-budget reading: the branch's tier is a consequence of the user's tier choice, not a rung.
    let base_bits = crate::model::effective_base_quant_bits(spec, root, KREA_2_TURBO_CONTROL_ID)?;
    let base_tier = tier_from_bits(base_bits);
    let branch_bits = crate::memory::control_branch_quant_bits(base_bits);
    let branch = match (pinned_control, branch_bits) {
        (Some(pinned), Some(bits)) => {
            Krea2ControlBranch::from_pinned_file_bounded(pinned, &cfg, bits)?
        }
        (Some(pinned), None) => Krea2ControlBranch::from_pinned_file(pinned, &cfg)?,
        (None, Some(bits)) => Krea2ControlBranch::from_source_bounded(control, &cfg, bits)?,
        (None, None) => Krea2ControlBranch::from_source(control, &cfg)?,
    };
    let branch_tier = tier_from_bits(branch_bits);
    let alternate_decoder = mlx_gen_wan::load_selected_single_frame_decoder(spec, &descriptor())?;
    Ok(ControlHeavyOwned {
        heavy,
        branch,
        alternate_decoder,
        base_tier,
        branch_tier,
        cfg,
    })
}

/// Map an effective quant width (`4`/`8`) to the [`Quant`] tier the decode-tiling cost model weighs; any
/// other width (or dense bf16) has no tier. Delegates to `crate::memory::tier_from_bits` rather than
/// mirroring it: the base and branch tiers must be read off ONE mapping now that the branch's tier is
/// derived from the base's (sc-15799).
fn tier_from_bits(bits: Option<i32>) -> Option<Quant> {
    bits.and_then(crate::memory::tier_from_bits)
}

/// The pose branch is pose-only (`Only([Pose])`) and defaults an unset `control_scale` to the S0 mid
/// value (0.6). All the resolve/validate-present boilerplate comes from the shared trait (sc-8241).
impl ControlBranch for KreaTurboControl {
    fn model_id(&self) -> &'static str {
        KREA_2_TURBO_CONTROL_ID
    }

    fn default_control_scale(&self) -> f32 {
        crate::control::DEFAULT_CONTROL_SCALE
    }
}

impl KreaTurboControl {
    /// The shared authorized phase-boundary fault (sc-22738). Before this the pose-control arm
    /// honoured `calibration_error_phase` WITHOUT the `calibration_fault_harness_authorized`
    /// conjunct, so an unauthorized phase selection refused an otherwise valid render.
    fn calibration_fault(
        &self,
        req: &GenerationRequest,
        phase: gen_core::MemoryPhase,
    ) -> Result<()> {
        crate::memory_strategy::calibration_fault(req, phase, KREA_2_TURBO_CONTROL_ID)
    }

    /// The rich-`Result` body behind [`Generator::generate`] (the crate's own [`mlx_gen::Error`] so `?`
    /// lifts `mlx_rs` device exceptions; the trait wrapper bridges into [`gen_core::Error`]). Renders
    /// `req.count` CFG-free Turbo images, one per pose per seed (`seed + n`), each pose-locked by the
    /// single-forward residual injection — through the residency (encode → drop text phase under
    /// `Sequential` → load heavy+branch → per-image render → free heavy).
    fn generate_impl_with_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> Result<GenerationOutput> {
        self.validate(req)?;
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        let transformer_window_size =
            crate::model::resolve_transformer_window(req, self.streamable_transformer)?;

        let steps = req.steps.unwrap_or(DEFAULT_STEPS) as usize;
        let base_seed = req.seed.unwrap_or_else(default_seed);
        // The required pose skeleton + its resolved scale (unset → the 0.6 default; Some(0.0) inert).
        let (control_image, control_scale) = self.resolve_control(req)?;

        // Under `Resident` the phase-A Qwen3-VL encoder stays warm through the decode, so its footprint
        // co-resides in the decode peak; under `Sequential` it was dropped before the heavy phase. The
        // selected-shape geometry check needs to know which, so capture it here (before the
        // `stage_driver` borrow) to avoid capturing `self` in the heavy closure below.
        let text_co_resident = !self.residency.is_sequential();
        let lifetimes = crate::memory_strategy::component_lifetimes(KREA_2_TURBO_CONTROL_ID)?;
        let driver = self.residency.stage_driver(
            execution,
            lifetimes,
            self.residency.is_sequential(),
            false,
        )?;

        // Phase A: prompt → context (sc-11101; sc-11125), plus negative context for explicit CFG.
        // The optional text-style gain applies to the conditional context as in txt2img/img2img.
        // Under `Sequential` the shared seam loads the text phase, encodes, materializes, then
        // drops it and clears the cache before loading the DiT/VAE/branch below.
        driver.run_two_phase(
            &req.cancel,
            req.use_pid(),
            on_progress,
            |text: &KreaText| {
                let context = maybe_apply_style_gain(
                    text.encode(&req.prompt)?,
                    req.extensions
                        .krea
                        .as_ref()
                        .and_then(|ext| ext.text_style_gain),
                )?;
                let negative = (req.guidance.unwrap_or(0.0) != 0.0)
                    .then(|| text.encode(req.negative_prompt.as_deref().unwrap_or("")))
                    .transpose()?;
                // `Residency::run` materializes only under Sequential. For calibration fault
                // injection, evaluate at the conditioning boundary here as well so Resident and
                // Sequential exercise the same physical phase without changing ordinary renders.
                if crate::memory_strategy::calibration_fault_armed(
                    req.memory,
                    gen_core::MemoryPhase::Conditioning,
                ) {
                    mlx_gen::exec_policy::materialize_all(
                        std::iter::once(&context).chain(negative.as_ref()),
                    )?;
                    self.calibration_fault(req, gen_core::MemoryPhase::Conditioning)?;
                }
                Ok((context, negative))
            },
            |encoded| {
                if let Some((positive, negative)) = encoded {
                    mlx_gen::exec_policy::materialize_all(
                        std::iter::once(positive).chain(negative.as_ref()),
                    )?;
                }
                Ok(())
            },
            // Phase B: heavy render components (DiT + VAE + the pose branch). The render loop below runs
            // identically for both residencies.
            |heavy_owned, (context, negative), on_progress| {
                // sc-22738: the Denoise + Decode phase EXITS live inside `render_control_from`
                // (pipeline.rs), where this image's produced latent and decoded image actually
                // exist; `turbo_options` below carries the request-scoped `memory` + `provider_id`
                // those hooks read.
                let heavy = heavy_owned.as_ref();
                let safe_gib = mlx_gen::memory::safe_budget_gib();

                // Apply only the bounded-decode parameters selected upstream from promoted evidence.
                // Resident and staged-residency requests remain single-pass: this provider must not run
                // a second live-budget selector and silently upgrade either strategy to bounded decode.
                let decode_tiling = selected_decode_tiling(req.memory)?;
                mlx_gen::image_execution::policy_debug("krea.decode_tiling", &decode_tiling);
                let decode_tile_edge = decode_tiling
                    .as_ref()
                    .and_then(|tiling| tiling.spatial.as_ref())
                    .map(|spatial| spatial.tile_px as u32);
                mlx_gen::image_execution::policy_debug("krea.decode_tile_edge", &decode_tile_edge);

                // Feasibility is evaluated at the requested geometry only. No provider path may rewrite
                // width or height: an infeasible request is refused before control preprocessing or
                // render. There is currently no provider-owned current measurement bundle from which to
                // name a verified alternative, so `alternative` is truthfully absent.
                let requested_geometry = RequestedControlGeometry::from_request(req);
                let (requested_width, requested_height) =
                    requested_geometry.feasibility_dimensions();
                let feasible = crate::memory::control_geometry_fits(
                    safe_gib,
                    &heavy_owned.cfg,
                    heavy.branch.num_blocks(),
                    heavy_owned.base_tier,
                    heavy_owned.branch_tier,
                    requested_width,
                    requested_height,
                    text_co_resident,
                    decode_tile_edge,
                );
                // Hoist the count-invariant pose VAE encode + text prep OUT of the per-image loop
                // (F-073): both depend only on the (shared) context + pose + geometry, not the per-seed
                // noise. Build the plan ONCE; each seed reuses it via `render_control_from`.
                let (admitted_geometry, mut plan) =
                    requested_geometry.prepare_after_feasibility(feasible, |width, height| {
                        heavy
                            .heavy
                            .prepare_control(&context, control_image, width, height)
                    })?;

                heavy
                    .heavy
                    .apply_control_sampling(&mut plan, negative.as_ref(), req, steps)?;
                let mut images = Vec::with_capacity(req.count as usize);
                for n in 0..req.count {
                    let opts = admitted_geometry.turbo_options(
                        req,
                        steps,
                        base_seed.wrapping_add(n as u64),
                        transformer_window_size,
                    );
                    let img = heavy.heavy.render_control_from(
                        &plan,
                        heavy.branch,
                        control_scale,
                        heavy
                            .alternate_decoder
                            .map(|decoder| decoder as &dyn LatentDecoder),
                        decode_tiling.as_ref(),
                        &opts,
                        &req.cancel,
                        &req.preview,
                        on_progress,
                    )?;
                    images.push(img);
                }
                Ok(GenerationOutput::Images(images))
            },
        )
    }
}

impl Generator for KreaTurboControl {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &GenerationRequest) -> gen_core::Result<()> {
        // Capability floor (size/count/guidance/negative/conditioning-kind), then the shared
        // control-present check (a `Conditioning::Control` must be present).
        crate::model::validate_request(&self.descriptor, req)?;
        self.require_control_present(req)?;
        Ok(())
    }

    fn generate(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        mlx_gen::image_execution::without_capture(|| self.generate_observed(req, on_progress))
    }

    fn memory_strategy_contract(&self) -> Option<&gen_core::MemoryProviderContract> {
        Some(&self.memory_strategy)
    }

    fn memory_strategy_safety_check(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::MemorySafetyDecision {
        crate::memory_strategy::safety_check(
            &self.memory_strategy,
            self.loaded_precision,
            self.loaded_quant,
            context,
        )
    }

    fn begin_memory_strategy_request(
        &self,
        context: &gen_core::MemoryRunContext,
    ) -> gen_core::Result<Option<Box<dyn gen_core::MemoryRequestScope + '_>>> {
        crate::memory_strategy::begin_request(
            KREA_2_TURBO_CONTROL_ID,
            &self.memory_strategy,
            self.loaded_precision,
            self.loaded_quant,
            context,
        )
    }

    fn prepare_memory_execution(
        &self,
        _request: &GenerationRequest,
        context: &gen_core::MemoryRunContext,
        _plan: Option<&gen_core::RenderPlan>,
    ) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'_>>> {
        crate::memory_strategy::prepare_execution(
            KREA_2_TURBO_CONTROL_ID,
            &self.memory_strategy,
            self.loaded_precision,
            self.loaded_quant,
            context,
        )
    }

    fn generate_with_execution_report(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        self.generate_with_memory_execution(req, None, None, on_progress)
    }

    fn generate_with_memory_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        _observer: Option<&mut dyn gen_core::PhaseObserver>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> mlx_gen::gen_core::Result<mlx_gen::gen_core::generator::CompletedGeneration> {
        if let Some(exec) = execution {
            exec.validate_admitted_request(req)?;
        }
        mlx_gen::image_execution::complete_image_report_attempt(
            self.descriptor(),
            &req.cancel,
            || {
                mlx_gen::image_execution::policy_debug(
                    "KreaTurboControl.loaded_precision",
                    &self.loaded_precision,
                );
                mlx_gen::image_execution::policy_debug(
                    "KreaTurboControl.loaded_quant",
                    &self.loaded_quant,
                );
                mlx_gen::image_execution::policy_debug(
                    "KreaTurboControl.applied_adapter_controls",
                    &crate::model::applied_adapter_controls(&self.adapters),
                );
                mlx_gen::image_execution::policy_debug(
                    "KreaTurboControl.loaded_sequential_residency",
                    &self.residency.is_sequential(),
                );
                let mut progress =
                    |event| mlx_gen::image_execution::without_capture(|| on_progress(event));
                self.generate_observed_with_execution(req, execution, &mut progress)
                    .map(mlx_gen::gen_core::GenerationReport::from_output)
            },
        )
    }
}

impl KreaTurboControl {
    fn generate_observed(
        &self,
        req: &GenerationRequest,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_observed_with_execution(req, None, on_progress)
    }

    fn generate_observed_with_execution(
        &self,
        req: &GenerationRequest,
        execution: Option<&gen_core::PreparedMemoryExecution>,
        on_progress: &mut dyn FnMut(Progress),
    ) -> gen_core::Result<GenerationOutput> {
        self.generate_impl_with_execution(req, execution, on_progress)
            .map_err(Into::into)
    }
}

// Explicit registration for `krea_2_turbo_control`. The `impl Generator` stays hand-written
// because `validate` adds the control-present check beyond the shared `validate_request`, so it is not
// the plain delegation `impl_generator!` expresses (the z-image control precedent).
pub const MEMORY_REGISTRATION: mlx_gen::gen_core::MemoryRegistration =
    mlx_gen::gen_core::MemoryRegistration {
        provider_id: KREA_2_TURBO_CONTROL_ID,
        contract: |spec| {
            crate::memory_strategy::memory_strategy_contract(KREA_2_TURBO_CONTROL_ID, spec)
        },
        safety_check: crate::memory_strategy::registered_safety_check,
    };
pub const MEMORY_BEHAVIOR_REGISTRATION: mlx_gen::gen_core::MemoryBehaviorRegistration =
    mlx_gen::gen_core::MemoryBehaviorRegistration {
        provider_id: KREA_2_TURBO_CONTROL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        begin_request: |spec, contract, context| {
            crate::memory_strategy::registered_begin_request(
                KREA_2_TURBO_CONTROL_ID,
                spec,
                contract,
                context,
            )
        },
    };
pub const MEMORY_EXECUTION_REGISTRATION: mlx_gen::gen_core::MemoryExecutionRegistration =
    mlx_gen::gen_core::MemoryExecutionRegistration {
        provider_id: KREA_2_TURBO_CONTROL_ID,
        valid_fixtures: crate::memory_strategy::registered_valid_fixture,
        prepare_execution: |spec, contract, context| {
            crate::memory_strategy::registered_prepare_execution(
                KREA_2_TURBO_CONTROL_ID,
                spec,
                contract,
                context,
            )
        },
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::{Conditioning, ControlKind, Modality, OffloadPolicy, Quant, WeightsSource};
    use std::path::PathBuf;

    /// sc-22738: the pose-control `TurboOptions` threads the **request-scoped** memory selection and
    /// this provider's id down to `render_control_from`, whose `denoise_exit_fault` /
    /// `decode_exit_fault` (pipeline.rs) read exactly those two fields. Replacing
    /// `req.memory.unwrap_or_default()` with `Default::default()` makes both hooks unreachable while
    /// leaving every ordering test green, so it is pinned as source text here.
    #[test]
    fn the_control_turbo_options_thread_the_request_scoped_memory_and_provider_id() {
        let source = include_str!("model_control.rs");
        // The construction literal, not the `-> TurboOptions {` return type on the line above it.
        const LITERAL: &str = "\n        TurboOptions {\n";
        let region = source
            .split_once("    fn turbo_options(")
            .expect("turbo_options")
            .1
            .split_once(LITERAL)
            .expect("TurboOptions literal")
            .1
            .split_once("}")
            .expect("TurboOptions literal end")
            .0;
        assert!(
            region.contains("memory: req.memory.unwrap_or_default(),"),
            "turbo_options must take its memory from the request, not a default: {region}"
        );
        assert!(
            region.contains("provider_id: KREA_2_TURBO_CONTROL_ID,"),
            "turbo_options must carry this provider's id: {region}"
        );
        let production = source
            .split_once("\n#[cfg(test)]\n")
            .map(|(head, _)| head)
            .unwrap_or(source);
        assert_eq!(
            production.matches(LITERAL).count(),
            1,
            "one production TurboOptions construction — add the assertions above to any new one"
        );
    }

    /// sc-22738 (coordinator decision): the control `generate_impl` carries the Conditioning fault at
    /// the conditioning phase EXIT (after the encode) and NO entry-convention Denoise hook — the
    /// Denoise and Decode faults are phase exits inside `render_control_from` (pipeline.rs).
    #[test]
    fn the_control_generate_impl_faults_only_at_the_conditioning_exit() {
        let source = include_str!("model_control.rs");
        let body = source
            .split_once("    fn generate_impl(")
            .expect("generate_impl")
            .1
            .split_once("\n    }\n")
            .expect("function end")
            .0;
        let encode = body
            .find("text.encode(&req.prompt)")
            .expect("prompt encode");
        let fault = body
            .find("MemoryPhase::Conditioning)?")
            .expect("Conditioning fault");
        assert!(
            encode < fault,
            "the Conditioning fault must FOLLOW the text encode"
        );
        let negative = body.find("let negative =").expect("negative conditioning");
        assert!(
            negative < fault,
            "both contexts must precede the conditioning fault"
        );
        assert!(
            body[..fault].contains("std::iter::once(&context).chain(negative.as_ref())"),
            "an armed fault must materialize both contexts before measuring the phase exit"
        );
        assert!(
            !body.contains("MemoryPhase::Denoise"),
            "the Denoise fault must fire at its phase exit in pipeline.rs, not in generate_impl"
        );
        assert!(
            !body.contains("MemoryPhase::Decode"),
            "the Decode fault must fire at its phase exit in pipeline.rs, not in generate_impl"
        );
    }

    fn write_minimal_safetensors(path: &Path) {
        let mut header = br#"{"model.diffusion_model.first.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#.to_vec();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend([0_u8; 2]);
        std::fs::write(path, bytes).unwrap();
    }

    fn incomplete_native_control_fixture(tmp: &tempfile::TempDir) -> (PathBuf, PathBuf, PathBuf) {
        let base = tmp.path().join("incomplete-base");
        std::fs::create_dir_all(base.join("transformer")).unwrap();
        std::fs::write(base.join("transformer/config.json"), "{}").unwrap();
        gen_core_testkit::write_encoder_contract_fixture(
            &base.join("text_encoder"),
            crate::model::test_encoder_contract(),
        )
        .expect("validation-complete text encoder fixture");
        let dit = tmp.path().join("native-dit.safetensors");
        let control = tmp.path().join("control.safetensors");
        write_minimal_safetensors(&dit);
        write_minimal_safetensors(&control);
        (dit, base, control)
    }

    #[test]
    fn sequential_native_control_retains_both_constructor_pins() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().join("base");
        for component in ["text_encoder", "vae"] {
            let dir = base.join(component);
            std::fs::create_dir_all(&dir).unwrap();
            write_minimal_safetensors(&dir.join("model.safetensors"));
        }
        gen_core_testkit::write_encoder_contract_fixture(
            &base.join("text_encoder"),
            crate::model::test_encoder_contract(),
        )
        .expect("validation-complete text encoder fixture");
        let dit = tmp.path().join("dit.safetensors");
        let control = tmp.path().join("control.safetensors");
        write_minimal_safetensors(&dit);
        write_minimal_safetensors(&control);
        let mut spec = LoadSpec::new(WeightsSource::File(dit.clone()))
            .with_component(BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(base))
            .with_control(WeightsSource::File(control.clone()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization);
        spec.prepare_file_sources().unwrap();
        let prepared_dit = spec.weights_file_pin().unwrap().unwrap();
        let prepared_control = spec.file_pin_for(&control).unwrap();
        let model = build_native_krea_control_from_spec(&spec).unwrap();
        assert!(
            model.streamable_transformer,
            "an explicit Sequential + Deferred control File load must arm the base DiT stream"
        );
        assert_eq!(
            model
                .memory_strategy
                .capability(gen_core::MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            gen_core::MemoryStrategySupport::Missing,
            "physical control File streaming must not inherit the Dir evidence cell"
        );
        let dit_pin = model._native_dit.expect("native DiT pin");
        let control_pin = model._native_control.expect("native control pin");
        assert_eq!(dit_pin, prepared_dit, "DiT must reuse the cache-key token");
        assert_eq!(
            control_pin, prepared_control,
            "control must reuse the cache-key token"
        );

        std::fs::write(&dit, b"replacement dit").unwrap();
        std::fs::write(&control, b"replacement control").unwrap();
        for (name, pin) in [("DiT", dit_pin), ("control", control_pin)] {
            let error = pin
                .ensure_unchanged()
                .expect_err("later materialization must reject replacement")
                .to_string();
            assert!(error.contains("changed after load"), "{name}: {error}");
        }
    }

    #[test]
    fn decode_tiling_follows_only_the_selected_generation_memory() {
        assert!(selected_decode_tiling(None).unwrap().is_none());
        assert!(
            selected_decode_tiling(Some(gen_core::GenerationMemory {
                stage_residency: true,
                ..Default::default()
            }))
            .unwrap()
            .is_none(),
            "staged residency must not be upgraded by a provider-local budget decision"
        );

        let selected = selected_decode_tiling(Some(gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(crate::memory_strategy::DECODE_TILE_EDGE),
            decode_overlap: Some(crate::memory_strategy::DECODE_OVERLAP),
            ..Default::default()
        }))
        .unwrap()
        .expect("the upstream bounded-decode selection must be applied");
        let spatial = selected.spatial.unwrap();
        assert_eq!(spatial.tile_px, 512);
        assert_eq!(spatial.overlap_px, 64);
    }

    #[test]
    fn requested_geometry_drives_feasibility_preprocessing_and_render_options() {
        use std::cell::Cell;

        let mut req = GenerationRequest {
            width: 640,
            height: 384,
            sampler: Some("euler".into()),
            scheduler: Some("native".into()),
            ..Default::default()
        };

        let requested = RequestedControlGeometry::from_request(&req);
        assert_eq!(requested.feasibility_dimensions(), (640, 384));

        let preprocessing_called = Cell::new(false);
        let refusal = requested
            .prepare_after_feasibility(false, |_, _| {
                preprocessing_called.set(true);
                Ok(())
            })
            .expect_err("infeasible requested geometry must be refused before rendering");
        assert!(
            !preprocessing_called.get(),
            "control preprocessing must not run for refused geometry"
        );
        assert!(
            matches!(
                refusal,
                Error::GeometryRefused {
                    requested_width: 640,
                    requested_height: 384,
                    alternative: None,
                    ..
                }
            ),
            "refusal must retain the exact requested geometry"
        );

        let prepared_dimensions = Cell::new(None);
        let (admitted, ()) = requested
            .prepare_after_feasibility(true, |width, height| {
                prepared_dimensions.set(Some((width, height)));
                Ok(())
            })
            .expect("feasible requested geometry must be admitted unchanged");
        assert_eq!(prepared_dimensions.get(), Some((640, 384)));
        assert_eq!(admitted.dimensions(), (640, 384));

        // Render options must consume the admitted geometry, not re-read substitutable request
        // fields after the gate. This mutation makes that distinction observable without weights.
        req.width = 1024;
        req.height = 768;
        let opts = admitted.turbo_options(&req, 8, 42, None);
        assert_eq!((opts.width, opts.height), (640, 384));
        assert_eq!(opts.steps, 8);
        assert_eq!(opts.seed, 42);
        assert_eq!(opts.sampler.as_deref(), Some("euler"));
        assert_eq!(opts.scheduler.as_deref(), Some("native"));
        assert_eq!(opts.transformer_window_size, None);
    }

    #[test]
    fn descriptor_is_krea_2_turbo_control() {
        let d = descriptor();
        assert_eq!(d.id, "krea_2_turbo_control");
        assert_eq!(d.family, "krea_2");
        assert_eq!(d.backend, "mlx");
        assert_eq!(d.modality, Modality::Image);
        // Pose ControlNet: Control conditioning (not the base Turbo Reference), CFG-free.
        assert!(d.capabilities.accepts(ConditioningKind::Control));
        assert!(!d.capabilities.accepts(ConditioningKind::Reference));
        assert!(d.capabilities.supports_guidance);
        assert!(d.capabilities.supports_negative_prompt);
        // Q4/Q8 base is supported (sc-11727) — inherited from the base Turbo descriptor, no longer blanked.
        assert_eq!(d.capabilities.supported_quants, &[Quant::Q4, Quant::Q8]);
        // Shared surface stays in lockstep with the base Turbo descriptor.
        assert!(d.capabilities.mac_only);
        assert!(d.capabilities.supports_lora && d.capabilities.supports_lokr);
        assert_eq!(
            d.capabilities.max_count,
            crate::model::descriptor().capabilities.max_count
        );
    }

    #[test]
    fn native_control_load_missing_base_fails_during_asset_inventory() {
        // The native control entrypoint proves the base tier is present first, exactly like the t2i
        // native entrypoint. An incomplete base fails during the fail-closed asset inventory before any
        // tensor materialization.
        let tmp = tempfile::tempdir().unwrap();
        let (dit, base, control) = incomplete_native_control_fixture(&tmp);
        let e = load_control_from_native_dit_file(&dit, &base, &control, &[])
            .err()
            .expect("missing base snapshot → err")
            .to_string();
        assert!(
            e.contains("native base VAE asset facts"),
            "expected the missing-base inventory error, got: {e}"
        );
    }

    #[test]
    fn native_control_load_accepts_adapters_without_early_rejection() {
        // Adapters thread through the native control assembly (parity with the snapshot control
        // load's `spec.adapters`) and must NOT be rejected at the door — with an incomplete base the
        // load still fails first at asset inventory, never at an "adapters unsupported" guard.
        let tmp = tempfile::tempdir().unwrap();
        let (dit, base, control) = incomplete_native_control_fixture(&tmp);
        let adapter = tmp.path().join("style.safetensors");
        write_minimal_safetensors(&adapter);
        let adapters = vec![mlx_gen::AdapterSpec::new(
            adapter,
            1.0,
            mlx_gen::AdapterKind::Lora,
        )];
        let e = load_control_from_native_dit_file(&dit, &base, &control, &adapters)
            .err()
            .expect("missing base snapshot → err")
            .to_string();
        assert!(
            !e.to_lowercase().contains("not yet supported")
                && !e.to_lowercase().contains("not supported"),
            "adapters must be accepted by the native control loader, got: {e}"
        );
        assert!(
            e.contains("native base VAE asset facts"),
            "expected the missing-base inventory error, got: {e}"
        );
    }

    #[test]
    fn native_control_valid_config_reaches_fail_closed_asset_sizing() {
        // Real pinned DiT/control files plus a parseable arch config remove ambient path and config
        // ambiguity. The memory contract must fail at component sizing because the intentionally
        // incomplete base has no text encoder / VAE, before any weight materialization.
        let root_tmp = tempfile::tempdir().unwrap();
        let (dit, root, control) = incomplete_native_control_fixture(&root_tmp);

        let e = load_control_from_native_dit_file(&dit, &root, &control, &[])
            .err()
            .expect("missing required components must fail")
            .to_string();
        assert!(
            e.contains("native base VAE asset facts"),
            "expected the fail-closed base asset-sizing stage, got: {e}"
        );
        assert!(!e.contains("config.json"), "config was valid, got: {e}");
    }

    #[test]
    fn load_rejects_missing_control_weights() {
        // A base dir but no `spec.control` → fail on the missing overlay (proving it is a hard
        // requirement — never a silent un-conditioned base).
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-krea".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains("pose control overlay"), "got: {err}");
    }

    #[test]
    fn load_rejects_single_file_without_companion_base() {
        let spec = LoadSpec::new(WeightsSource::File("/tmp/krea.safetensors".into()))
            .with_control(WeightsSource::File("/tmp/control.safetensors".into()));
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(err.contains(BASE_SNAPSHOT_COMPONENT), "got: {err}");
    }

    #[test]
    fn load_accepts_quant_override() {
        // sc-11727: a quant override is NOT rejected (Q4/Q8 base is supported). Pin `Resident` so the load
        // deterministically eager-loads and fails on the missing weights — NOT on a dense-only quant guard.
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-krea".into()))
            .with_control(WeightsSource::File("/tmp/control.safetensors".into()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_quant(Quant::Q8);
        let err = load(&spec).err().expect("expected an error").to_string();
        assert!(
            !err.contains("quantization is not supported")
                && !err.contains("Q4/Q8")
                && !err.contains("precision override"),
            "quant override must be accepted, not rejected by a dense-only guard; got: {err}"
        );
    }

    #[test]
    fn reachable_via_registry_by_id() {
        assert!(
            crate::provider_registry()
                .unwrap()
                .generators()
                .copied()
                .any(|r| (r.descriptor)().id == KREA_2_TURBO_CONTROL_ID),
            "id {KREA_2_TURBO_CONTROL_ID} not registered"
        );
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent-krea".into()))
            .with_control(WeightsSource::File("/tmp/control.safetensors".into()));
        let err = crate::provider_registry()
            .unwrap()
            .load(KREA_2_TURBO_CONTROL_ID, &spec)
            .err()
            .expect("missing weights → err")
            .to_string();
        assert!(
            !err.contains("no generator registered"),
            "id not resolved: {err}"
        );
    }

    #[test]
    fn accepts_pose_rejects_other_control_kinds() {
        // A pose-only branch: the trait's resolve_control admits Pose and rejects Canny/Depth. Exercised
        // through the descriptor's accepted_control_kinds via a lightweight stub-free check on the enum.
        let accepted = AcceptedControlKinds::Only(vec![ControlKind::Pose]);
        assert!(accepted.accepts(&ControlKind::Pose));
        assert!(!accepted.accepts(&ControlKind::Canny));
        assert!(!accepted.accepts(&ControlKind::Depth));
        // Sanity: the trait wiring builds the same Conditioning::Control the worker feeds.
        let _ = Conditioning::Control {
            image: mlx_gen::media::Image {
                width: 8,
                height: 8,
                pixels: vec![0u8; 8 * 8 * 3],
            },
            kind: ControlKind::Pose,
            scale: Some(0.6),
        };
    }

    /// Real-weight harness for the native single-file + pose-branch assembly (the control twin of
    /// `model::native_load_folds_edit_adapter`): the discriminating check the GPU-free tests can't
    /// run (the branch fold needs a real DiT/base/overlay). Set `KREA_NATIVE_DIT` to a ComfyUI
    /// single-file Krea 2 DiT (e.g. a community fine-tune), `KREA_TURBO_DIR` to a resident turnkey
    /// snapshot tier (this fixture uses dense bf16), and `KREA_CONTROL_OVERLAY` to the converted pose
    /// control-branch overlay. Asserts the concrete assembly carries the `krea_2_turbo_control`
    /// identity with the dense-fixture branch tier, so the imported composition is the builtin one
    /// with only the DiT swapped. The ordinary parity tests separately cover Q4/Q8 admission.
    #[test]
    #[ignore = "needs real weights: set KREA_NATIVE_DIT, KREA_TURBO_DIR, KREA_CONTROL_OVERLAY"]
    fn native_control_load_assembles_branch_on_imported_dit() {
        let dit = std::env::var("KREA_NATIVE_DIT").expect("set KREA_NATIVE_DIT");
        let base = std::env::var("KREA_TURBO_DIR").expect("set KREA_TURBO_DIR");
        let overlay = std::env::var("KREA_CONTROL_OVERLAY").expect("set KREA_CONTROL_OVERLAY");
        let model = build_native_krea_control(&dit, &base, &overlay, &[])
            .expect("native single-file control load");
        assert_eq!(model.descriptor.id, KREA_2_TURBO_CONTROL_ID);
        assert_eq!(model.memory_strategy.provider_id, KREA_2_TURBO_CONTROL_ID);
        // The native loader materializes the imported DiT dense (I8 files dequantize at load), so
        // the assembly records no base tier and the branch stays the dense bf16 it was trained as.
        assert!(model.loaded_quant.is_none());
        assert_eq!(model.loaded_precision, Precision::Bf16);
        assert!(
            model
                .memory_strategy
                .resident_components()
                .iter()
                .any(|component| component.id == "pose_control_branch"),
            "the pose branch must be declared resident"
        );
    }

    // ── F-180 (sc-11126): weight-free, default-run proof that Krea-Control's dispatch HONORS
    // `offload_policy` — not a smoke test. `build_control_residency` points at a non-existent base
    // snapshot *directory* (with a control overlay present, so the up-front precision/single-file/
    // missing-control/quant guards all pass). The discriminator is the deferral:
    //   * `Sequential` must capture the two loaders and touch NO component weights → `Ok`, and the built
    //     residency is `Sequential` (`is_sequential()`).
    //   * `Resident` must eager-load the text phase from that non-existent dir → `Err`.
    // A dispatch that ignored `offload_policy` and always built `Resident` (the F-172 bug class) would
    // eager-load under a `Sequential` request and turn the first assertion's `Ok` into an `Err` — this
    // test would fail. The A/B real-weight test is `#[ignore]`d; this runs by default.
    fn missing_snapshot_spec(policy: OffloadPolicy) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(
            "/nonexistent/krea-control-residency-test-snapshot".into(),
        ))
        .with_control(WeightsSource::Dir(
            "/nonexistent/krea-control-residency-test-overlay".into(),
        ))
        .with_offload_policy(policy)
    }

    #[test]
    fn build_residency_sequential_defers_all_component_loads() {
        let res = build_control_residency(&missing_snapshot_spec(OffloadPolicy::Sequential))
            .expect("Sequential must defer loads and not touch the (missing) snapshot dir");
        assert!(
            res.is_sequential(),
            "Sequential policy must build a Sequential residency (the deferred state machine)"
        );
    }

    #[test]
    fn build_residency_resident_eager_loads_and_fails_on_missing_snapshot() {
        let err = build_control_residency(&missing_snapshot_spec(OffloadPolicy::Resident))
            .err()
            .expect("Resident must eager-load and fail on a missing snapshot dir");
        // A load/IO error, not one of the up-front guards (which this valid Dir+control spec passes).
        let msg = err.to_string();
        assert!(
            !msg.contains("single .safetensors file")
                && !msg.contains("precision override")
                && !msg.contains("pose control overlay")
                && !msg.contains("quantization is not supported"),
            "expected an eager-load failure, got an up-front guard: {msg}"
        );
    }
}
