//! Inference-side LTX-2.3 LoRA / PEFT-LoKr loading.
//!
//! The native trainer writes PEFT factors for video attention, while the official Eros distill LoRA
//! also targets feed-forward, gated attention, audio, and cross-modal projections. Inference keeps
//! both dense and MLX-packed bases unchanged and attaches all resolved factors through candle-gen's shared
//! additive [`LoraLinear`](candle_gen::train::lora::LoraLinear) core. LoKr uses the allocation-free
//! Kronecker vec-trick. This avoids materializing a 22B dense transformer merely to fold a small
//! adapter and preserves q4/q8 residency. Untagged third-party LyCORIS LoKr is admitted with its
//! per-module scale. LyCORIS LoHa and full-rank diff patches are rejected explicitly because they
//! have no truthful allocation-free representation on the packed host.

use std::collections::{BTreeMap, HashMap, HashSet};

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::gen_core::{weightsmeta, AdapterKind, AdapterSpec, CancelFlag};
use candle_gen::quant::LokrFactors;
use candle_gen::residency::check_cancel;
use candle_gen::train::lora::{parse_lokr_metadata, LoraAdapterMeta};
use candle_gen::train::merge::{
    has_diff_patch_keys, parse_lokr_thirdparty, read_adapter, read_scalar, AdapterFile, Role,
};
use candle_gen::{CandleError, Result};

use crate::transformer::AvDiT;

mod refinement;

const PATH_PREFIXES: [&str; 6] = [
    "base_model.model.diffusion_model.",
    "base_model.model.",
    "model.diffusion_model.",
    "diffusion_model.",
    "transformer.",
    "",
];

/// `rerank_conditioning_safe=true` identifies the published cond_safe Eros adapter. Unlike a
/// generic user adapter, this artifact has a fixed complete AudioVideo surface and must never load
/// as a video-only subset.
const COND_SAFE_METADATA_KEY: &str = "rerank_conditioning_safe";
const COND_SAFE_TARGETS: usize = 1_660;
const COND_SAFE_TENSORS: usize = 3_320;

/// Result of installing one or more LTX LoRA/LoKr adapters.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct AdditiveReport {
    /// Number of `(adapter file, projection)` residuals installed.
    pub applied: usize,
    /// Non-LoRA keys ignored while parsing (metadata lives in the safetensors header, not here).
    pub skipped_keys: usize,
}

struct PendingLora {
    a: Tensor,
    b: Tensor,
    alpha_over_rank: f64,
    pass_scales: Vec<f64>,
    /// Index of the selected [`AdapterSpec`] that supplied this residual.
    source: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct IcLoraEffect {
    pub(crate) projections: usize,
    pub(crate) max_abs_stage_one_strength: f64,
}

impl IcLoraEffect {
    fn observe_projection(&mut self, alpha_over_rank: f64, stage_one_scale: f64) {
        let strength = (alpha_over_rank * stage_one_scale).abs();
        if strength.is_finite() && strength > 0.0 {
            self.projections += 1;
            self.max_abs_stage_one_strength = self.max_abs_stage_one_strength.max(strength);
        }
    }
}

#[derive(Default)]
struct LokrGroup {
    w1: Option<Tensor>,
    w1_a: Option<Tensor>,
    w1_b: Option<Tensor>,
    w2: Option<Tensor>,
    w2_a: Option<Tensor>,
    w2_b: Option<Tensor>,
}

struct PendingLokr {
    factors: LokrGroup,
    /// Alpha/rank and any LyCORIS module scale. User pass strengths remain separate so the
    /// structured residual can select stage one or two without rebuilding the DiT.
    factor_scale: f64,
    pass_scales: Vec<f64>,
    /// Index of the selected [`AdapterSpec`] that supplied this residual.
    source: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdapterFormat {
    Lora,
    Lokr,
    ThirdPartyLokr,
}

#[derive(Clone, Copy)]
enum InstallPolicy<'a> {
    Ltx23,
    Ltx25,
    Ltx25Dev(&'a CancelFlag),
}

fn classify_format(spec: &AdapterSpec, file: &AdapterFile) -> Result<AdapterFormat> {
    if weightsmeta::keys_contain_loha(file.tensors.keys().map(String::as_str)) {
        return Err(CandleError::Msg(format!(
            "ltx: LoHa factors have no allocation-free structured residual on a packed LTX \
             projection; use LoRA/PEFT-LoKr instead. Offending file: {}",
            spec.path.display()
        )));
    }
    let has_lokr_keys = weightsmeta::keys_contain_lokr(file.tensors.keys().map(String::as_str));
    if spec.kind == AdapterKind::Lokr && !file.declares_lokr() && !has_lokr_keys {
        return Err(CandleError::Msg(format!(
            "ltx: adapter {} was declared LoKr but contains no lokr_w1/w2 factors",
            spec.path.display()
        )));
    }
    if file.declares_lokr() && !has_lokr_keys {
        return Err(CandleError::Msg(format!(
            "ltx: adapter {} declares LoKr but contains no lokr_w1/w2 factors",
            spec.path.display()
        )));
    }
    Ok(if file.declares_lokr() {
        AdapterFormat::Lokr
    } else if has_lokr_keys {
        AdapterFormat::ThirdPartyLokr
    } else {
        AdapterFormat::Lora
    })
}

fn ensure_no_diff_patch(spec: &AdapterSpec) -> Result<()> {
    if has_diff_patch_keys(&spec.path)? {
        return Err(CandleError::Msg(format!(
            "ltx: full-rank diff-patch adapters cannot be applied without materializing every \
             adapted 22B projection; use a LoRA/PEFT-LoKr adapter. Offending file: {}",
            spec.path.display()
        )));
    }
    Ok(())
}

fn strip_path_prefix(path: &str) -> &str {
    PATH_PREFIXES
        .iter()
        .find_map(|prefix| path.strip_prefix(prefix))
        .unwrap_or(path)
}

/// Map published diffusers/PEFT LTX module names onto Candle's canonical namespace via
/// `gen_core::adapter_routing::families::ltx_candle_alias_table` (`WGT-3`).
fn normalize_ltx_adapter_path(path: &str) -> String {
    use candle_gen::gen_core::adapter_routing::{families, AdapterResolution};
    let table = families::ltx_candle_alias_table();
    match table.resolve_stem(path, &BTreeMap::new()) {
        AdapterResolution::Matched(mut targets) if targets.len() == 1 => {
            targets.pop().unwrap().canonical_module
        }
        _ => strip_path_prefix(path).to_string(),
    }
}

fn classify_lora_key(key: &str) -> Option<(String, Role)> {
    use candle_gen::gen_core::adapter_routing::{
        families, split_adapter_key, AdapterFactorRole, AdapterResolution,
    };
    let (stem, factor_role) = split_adapter_key(key)?;
    let role = match factor_role {
        AdapterFactorRole::Down => Role::Down,
        AdapterFactorRole::Up => Role::Up,
        AdapterFactorRole::Alpha => Role::Alpha,
        _ => return None,
    };
    let table = families::ltx_candle_alias_table();
    match table.resolve_stem(stem, &BTreeMap::new()) {
        AdapterResolution::Matched(mut targets) if targets.len() == 1 => {
            Some((targets.pop()?.canonical_module, role))
        }
        _ => None,
    }
}

fn classify_lokr_key(key: &str) -> Option<(String, &'static str)> {
    use candle_gen::gen_core::adapter_routing::{
        families, split_adapter_key, AdapterFactorRole, AdapterResolution,
    };
    let (stem, factor_role) = split_adapter_key(key)?;
    let AdapterFactorRole::LokrFactor(factor) = factor_role else {
        return None;
    };
    if factor == "lokr_t2" {
        return None;
    }
    let table = families::ltx_candle_alias_table();
    match table.resolve_stem(stem, &BTreeMap::new()) {
        AdapterResolution::Matched(mut targets) if targets.len() == 1 => {
            Some((targets.pop()?.canonical_module, factor))
        }
        _ => None,
    }
}

/// User strengths for the distilled LTX stages. A scalar remains uniform for third-party adapters;
/// Eros supplies the explicit two-stage `[stage1, stage2]` vector.
fn effective_pass_scales(spec: &AdapterSpec) -> Result<Vec<f64>> {
    if spec.moe_expert.is_some() {
        return Err(CandleError::Msg(format!(
            "ltx: adapter {} specifies a Wan MoE expert; LTX has one video DiT",
            spec.path.display()
        )));
    }
    let scales: Vec<f64> = match &spec.pass_scales {
        None => vec![spec.scale as f64],
        Some(scales) if scales.len() == 2 => scales.iter().copied().map(f64::from).collect(),
        Some(scales) => {
            return Err(CandleError::Msg(format!(
            "ltx: adapter {} has {} pass_scales entries; omit pass_scales for a uniform scalar \
                 strength, or provide the exact two-stage [stage1, stage2] shape",
            spec.path.display(),
            scales.len()
        )))
        }
    };
    if scales.iter().any(|scale| !scale.is_finite()) {
        return Err(CandleError::Msg(format!(
            "ltx: adapter {} effective pass scales must be finite",
            spec.path.display()
        )));
    }
    Ok(scales)
}

fn is_cond_safe(meta: &HashMap<String, String>) -> bool {
    meta.get(COND_SAFE_METADATA_KEY)
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
}

fn validate_cond_safe_completeness(
    meta: &HashMap<String, String>,
    lora_tensors: usize,
    targets: usize,
) -> Result<()> {
    if is_cond_safe(meta) && (lora_tensors != COND_SAFE_TENSORS || targets != COND_SAFE_TARGETS) {
        return Err(CandleError::Msg(format!(
            "ltx: cond_safe adapter declares {COND_SAFE_METADATA_KEY}=true but has {targets} LoRA \
             targets / {lora_tensors} LoRA tensors; expected the complete {COND_SAFE_TARGETS} targets \
             / {COND_SAFE_TENSORS} tensors (partial cond_safe adapters are unsafe)"
        )));
    }
    Ok(())
}

/// The LTX-2.5 release adapters publish their scaling contract in the safetensors header.  The
/// split provider intentionally does not inherit the 2.3 fallback of deriving rank/alpha from a
/// tensor (or a legacy per-target blob): a missing or mismatched declaration must stop loading.
#[derive(Clone, Copy, Debug)]
struct Ltx25Scale {
    rank: usize,
    alpha: f32,
}

fn ltx25_scale(meta: &HashMap<String, String>, spec: &AdapterSpec) -> Result<Ltx25Scale> {
    let required = |key: &str| -> Result<&str> {
        meta.get(key).map(String::as_str).ok_or_else(|| {
            CandleError::Msg(format!(
                "ltx_2_5 adapter {} is missing required `{key}` safetensors metadata",
                spec.path.display()
            ))
        })
    };
    let rank = required("lora_rank")?;
    let rank = rank.parse::<usize>().map_err(|_| {
        CandleError::Msg(format!(
            "ltx_2_5 adapter {} has non-positive-integer `lora_rank` metadata `{rank}`",
            spec.path.display()
        ))
    })?;
    if rank == 0 {
        return Err(CandleError::Msg(format!(
            "ltx_2_5 adapter {} has invalid `lora_rank` metadata 0",
            spec.path.display()
        )));
    }
    let parse_alpha = |value: &str| -> Result<f32> {
        let value = value.parse::<f32>().map_err(|_| {
            CandleError::Msg(format!(
                "ltx_2_5 adapter {} has non-numeric `lora_alpha` metadata `{value}`",
                spec.path.display()
            ))
        })?;
        if !value.is_finite() || value <= 0.0 {
            return Err(CandleError::Msg(format!(
                "ltx_2_5 adapter {} has invalid `lora_alpha` metadata {value}",
                spec.path.display()
            )));
        }
        Ok(value)
    };
    Ok(Ltx25Scale {
        rank,
        alpha: parse_alpha(required("lora_alpha")?)?,
    })
}

/// Published LTX-2.5 distilled factors use the declared decomposition rank until a projection
/// dimension is smaller, at which point the physical factor width is capped to that dimension.
fn ltx25_factor_rank(declared_rank: usize, in_features: usize, out_features: usize) -> usize {
    declared_rank.min(in_features).min(out_features)
}

fn prepare_lora_pair(
    down: Tensor,
    up: Tensor,
    scale: f64,
    device: &Device,
    refinement_cancel: Option<&CancelFlag>,
) -> Result<(Tensor, Tensor)> {
    if let Some(cancel) = refinement_cancel {
        check_cancel(cancel)?;
    }
    let a = down.to_dtype(DType::F32)?.t()?.contiguous()?;
    let b = (up.to_dtype(DType::F32)?.t()?.contiguous()? * scale)?;
    // The authenticated Dev factors use the existing CPU conversion one pair at a time.
    // Stage each pair on the destination to avoid a second full adapter copy on the host.
    if let Some(cancel) = refinement_cancel {
        check_cancel(cancel)?;
        let a = a.to_device(device)?;
        check_cancel(cancel)?;
        return Ok((a, b.to_device(device)?));
    }
    Ok((a, b))
}

struct LoraFactors<F> {
    down: Option<F>,
    up: Option<F>,
    alpha: Option<f32>,
}

impl<F> Default for LoraFactors<F> {
    fn default() -> Self {
        Self {
            down: None,
            up: None,
            alpha: None,
        }
    }
}

struct StagedLoraPair {
    path: String,
    a: Tensor,
    b: Tensor,
    alpha_over_rank: f64,
}

struct LoraPairStaging<'a> {
    spec: &'a AdapterSpec,
    strict_scale: Option<Ltx25Scale>,
    device: &'a Device,
    refinement_cancel: Option<&'a CancelFlag>,
}

impl LoraPairStaging<'_> {
    fn stage<F>(
        &self,
        meta: &HashMap<String, String>,
        factors: impl IntoIterator<Item = (String, F)>,
        mut read_factor: impl FnMut(F) -> Result<Tensor>,
        report: &mut AdditiveReport,
    ) -> Result<Vec<StagedLoraPair>> {
        let mut triples: BTreeMap<String, LoraFactors<F>> = BTreeMap::new();
        let mut lora_tensors = 0;
        for (key, factor) in factors {
            match classify_lora_key(&key) {
                Some((path, Role::Down)) => {
                    lora_tensors += 1;
                    triples.entry(path).or_default().down = Some(factor)
                }
                Some((path, Role::Up)) => {
                    lora_tensors += 1;
                    triples.entry(path).or_default().up = Some(factor)
                }
                Some((path, Role::Alpha)) => {
                    lora_tensors += 1;
                    triples.entry(path).or_default().alpha =
                        Some(read_scalar(&key, "alpha", &read_factor(factor)?)?)
                }
                None => report.skipped_keys += 1,
            }
        }
        validate_cond_safe_completeness(meta, lora_tensors, triples.len())?;
        let metadata = LoraAdapterMeta::from_file_metadata(meta);
        let mut staged = Vec::with_capacity(triples.len());
        for (path, triple) in triples {
            let (down, up) = match (triple.down, triple.up) {
                (Some(down), Some(up)) => (read_factor(down)?, read_factor(up)?),
                _ => {
                    return Err(CandleError::Msg(format!(
                        "ltx: LoRA target `{path}` has an incomplete A/B factor pair"
                    )))
                }
            };
            let (rank, in_features) = down.dims2().map_err(|_| {
                CandleError::Msg(format!("ltx: LoRA target `{path}` A factor must be rank-2"))
            })?;
            let (out_features, up_rank) = up.dims2().map_err(|_| {
                CandleError::Msg(format!("ltx: LoRA target `{path}` B factor must be rank-2"))
            })?;
            if rank == 0 || up_rank != rank {
                return Err(CandleError::Msg(format!(
                    "ltx: LoRA target `{path}` has incompatible factor shapes {:?} / {:?}",
                    down.dims(),
                    up.dims()
                )));
            }
            let (meta_alpha, meta_rank) = metadata
                .as_ref()
                .map_or((None, None), |meta| meta.effective(&path));
            let (scale_rank, alpha) = match self.strict_scale {
                Some(scale) => {
                    let expected = ltx25_factor_rank(scale.rank, in_features, out_features);
                    if rank != expected {
                        return Err(CandleError::Msg(format!(
                            "ltx_2_5 adapter {} target `{path}` has factor rank {rank} but declares lora_rank {}; projection [{out_features}, {in_features}] requires factor rank {expected}",
                            self.spec.path.display(),
                            scale.rank
                        )));
                    }
                    (scale.rank as f32, scale.alpha)
                }
                None => (
                    meta_rank.unwrap_or(rank as f32),
                    triple.alpha.or(meta_alpha).unwrap_or(rank as f32),
                ),
            };
            if scale_rank <= 0.0 || !scale_rank.is_finite() {
                return Err(CandleError::Msg(format!(
                    "ltx: LoRA target `{path}` has invalid metadata rank {scale_rank}"
                )));
            }
            if !alpha.is_finite() {
                return Err(CandleError::Msg(format!(
                    "ltx: LoRA target `{path}` has non-finite alpha"
                )));
            }
            let alpha_over_rank = f64::from(alpha) / f64::from(scale_rank);
            let (a, b) = prepare_lora_pair(
                down,
                up,
                alpha_over_rank,
                self.device,
                self.refinement_cancel,
            )?;
            debug_assert_eq!(a.dims(), &[in_features, rank]);
            debug_assert_eq!(b.dims(), &[rank, out_features]);
            staged.push(StagedLoraPair {
                path,
                a,
                b,
                alpha_over_rank,
            });
        }
        Ok(staged)
    }
}

/// Read and install LoRA / PEFT-LoKr adapters on the complete LTX AudioVideo projection surface.
///
/// A resolved module outside the exact training surface is an error, as is an incomplete or
/// shape-mismatched pair. Thus a non-empty adapter can never silently render as the base model.
pub fn install_ltx_adapters(dit: &mut AvDiT, specs: &[AdapterSpec]) -> Result<AdditiveReport> {
    install_ltx_adapters_with_policy(dit, specs, InstallPolicy::Ltx23, None)
        .map(|(report, _)| report)
}

pub(crate) fn install_ic_lora(
    dit: &mut AvDiT,
    specs: &[AdapterSpec],
    pin: &candle_gen::gen_core::PinnedWeightsFile,
) -> Result<IcLoraEffect> {
    pin.ensure_unchanged()?;
    let result =
        install_ltx_adapters_with_policy(dit, specs, InstallPolicy::Ltx23, Some(pin.loader_path()));
    pin.ensure_unchanged()?;
    result.map(|(_, effect)| effect)
}

fn install_ltx_adapters_with_policy(
    dit: &mut AvDiT,
    specs: &[AdapterSpec],
    policy: InstallPolicy<'_>,
    ic_lora: Option<&std::path::Path>,
) -> Result<(AdditiveReport, IcLoraEffect)> {
    if !specs.is_empty() {
        let (route_id, surface) = match policy {
            InstallPolicy::Ltx23 => ("ltx_2_3", crate::route_ltx_2_3().structure.adapters),
            InstallPolicy::Ltx25 | InstallPolicy::Ltx25Dev(_) => {
                ("ltx_2_5", crate::route_ltx_2_5().structure.adapters)
            }
        };
        let _plan = candle_gen::train::merge::enforce_adapter_install_policy(
            &surface, route_id, specs, false,
        )?;
    }
    let mut pending: BTreeMap<String, Vec<PendingLora>> = BTreeMap::new();
    let mut pending_lokr: BTreeMap<String, Vec<PendingLokr>> = BTreeMap::new();
    let mut report = AdditiveReport::default();
    let mut used_refinement = false;
    let mut selected_ic_lora = vec![false; specs.len()];
    let mut ic_lora_effect = IcLoraEffect::default();
    let device = dit.device().clone();

    for (source, spec) in specs.iter().enumerate() {
        let pass_scales = effective_pass_scales(spec)?;
        let is_ic_lora = ic_lora.is_some_and(|path| {
            std::path::absolute(&spec.path).is_ok_and(|candidate| candidate.as_path() == path)
                && spec.kind == AdapterKind::Lora
                && pass_scales[0] != 0.0
        });
        selected_ic_lora[source] = is_ic_lora;
        let (refinement, refinement_cancel) = match policy {
            InstallPolicy::Ltx25Dev(cancel) => (
                refinement::read_shipped(spec, &mut used_refinement, cancel)?,
                Some(cancel),
            ),
            _ => (None, None),
        };
        let pairs = if let Some(mut refinement) = refinement {
            let (meta, factors) = refinement.take_layout();
            let staging = LoraPairStaging {
                spec,
                strict_scale: Some(ltx25_scale(&meta, spec)?),
                device: &device,
                refinement_cancel,
            };
            let pairs = staging.stage(
                &meta,
                factors,
                |factor| refinement.read_factor(factor),
                &mut report,
            )?;
            refinement.finish()?;
            pairs
        } else {
            ensure_no_diff_patch(spec)?;
            let file = read_adapter(&spec.path)?;
            let format = classify_format(spec, &file)?;
            if is_ic_lora
                && (format != AdapterFormat::Lora
                    || weightsmeta::keys_contain_lokr(file.tensors.keys().map(String::as_str)))
            {
                return Err(CandleError::Msg(
                    "ltx: the selected IC-LoRA must be a pure LoRA adapter".into(),
                ));
            }
            let strict_scale = if !matches!(policy, InstallPolicy::Ltx23) {
                if spec.kind != AdapterKind::Lora || format != AdapterFormat::Lora {
                    return Err(CandleError::Msg(format!(
                        "ltx_2_5 adapter {} must be a LoRA file; LoKr/third-party LyCORIS are not supported by this route",
                        spec.path.display()
                    )));
                }
                Some(ltx25_scale(&file.meta, spec)?)
            } else {
                None
            };
            if format == AdapterFormat::Lokr {
                let (rank, alpha) = parse_lokr_metadata(
                    file.meta.get("rank").map(String::as_str),
                    file.meta.get("alpha").map(String::as_str),
                )?;
                let factor_scale = alpha as f64 / rank as f64;
                let mut groups: BTreeMap<String, LokrGroup> = BTreeMap::new();
                for (key, tensor) in &file.tensors {
                    if let Some((path, factor)) = classify_lokr_key(key) {
                        let group = groups.entry(path).or_default();
                        match factor {
                            "lokr_w1" => group.w1 = Some(tensor.clone()),
                            "lokr_w1_a" => group.w1_a = Some(tensor.clone()),
                            "lokr_w1_b" => group.w1_b = Some(tensor.clone()),
                            "lokr_w2" => group.w2 = Some(tensor.clone()),
                            "lokr_w2_a" => group.w2_a = Some(tensor.clone()),
                            "lokr_w2_b" => group.w2_b = Some(tensor.clone()),
                            _ => unreachable!(),
                        }
                    } else {
                        report.skipped_keys += 1;
                    }
                }
                for (path, factors) in groups {
                    pending_lokr.entry(path).or_default().push(PendingLokr {
                        factors,
                        factor_scale,
                        pass_scales: pass_scales.clone(),
                        source,
                    });
                }
                continue;
            }
            if format == AdapterFormat::ThirdPartyLokr {
                for (raw_path, group) in parse_lokr_thirdparty(&file)? {
                    let path = normalize_ltx_adapter_path(&raw_path);
                    let lycoris_scale = if let Some(factor) = group.w1_a.as_ref() {
                        let rank = factor.dims()[1] as f64;
                        group.alpha.map_or(1.0, |alpha| alpha as f64 / rank)
                    } else if let Some(factor) = group.w2_a.as_ref() {
                        let rank = factor.dims()[1] as f64;
                        group.alpha.map_or(1.0, |alpha| alpha as f64 / rank)
                    } else {
                        // When both Kronecker legs are full LyCORIS forces alpha=rank, hence scale one.
                        1.0
                    };
                    pending_lokr.entry(path).or_default().push(PendingLokr {
                        factors: LokrGroup {
                            w1: group.w1,
                            w1_a: group.w1_a,
                            w1_b: group.w1_b,
                            w2: group.w2,
                            w2_a: group.w2_a,
                            w2_b: group.w2_b,
                        },
                        factor_scale: lycoris_scale,
                        pass_scales: pass_scales.clone(),
                        source,
                    });
                }
                continue;
            }

            LoraPairStaging {
                spec,
                strict_scale,
                device: &device,
                refinement_cancel: None,
            }
            .stage(&file.meta, file.tensors, Ok, &mut report)?
        };
        for StagedLoraPair {
            path,
            a,
            b,
            alpha_over_rank,
        } in pairs
        {
            pending.entry(path).or_default().push(PendingLora {
                a,
                b,
                alpha_over_rank,
                pass_scales: pass_scales.clone(),
                source,
            });
        }
    }

    let mut matched = HashSet::new();
    // Keep the originating selected spec through parsing and target installation. A stack-level
    // aggregate is insufficient: one valid Eros/distill adapter must not make a second, unrelated
    // selected adapter look applied merely because both were merged into the same pending maps.
    let mut applied_by_spec = vec![0usize; specs.len()];
    dit.visit_adaptable_mut(&mut |loaded_path, linear| {
        let path = strip_path_prefix(loaded_path);
        if let Some(residuals) = pending.get_mut(path) {
            let (out_features, in_features) = linear.base_shape();
            for residual in residuals {
                if residual.a.dims()[0] != in_features
                    || residual.b.dims()[0] != residual.a.dims()[1]
                    || residual.b.dims()[1] != out_features
                {
                    return Err(candle_gen::candle_core::Error::Msg(format!(
                        "ltx: LoRA target `{path}` factor shapes {:?} / {:?} do not match base [{out_features}, {in_features}]",
                        residual.a.dims(),
                        residual.b.dims()
                    )));
                }
                // Release each CPU factor as its device copy becomes resident.
                residual.a = residual.a.to_device(&device)?;
                residual.b = residual.b.to_device(&device)?;
                linear.push_additive_lora_per_pass(
                    residual.a.clone(),
                    residual.b.clone(),
                    residual.pass_scales.clone(),
                )?;
                report.applied += 1;
                applied_by_spec[residual.source] += 1;
                if selected_ic_lora[residual.source] {
                    ic_lora_effect.observe_projection(residual.alpha_over_rank, residual.pass_scales[0]);
                }
            }
            matched.insert(path.to_string());
        }
        if let Some(residuals) = pending_lokr.get(path) {
            let (out_features, in_features) = linear.base_shape();
            for residual in residuals {
                let group = &residual.factors;
                let factors = LokrFactors::build(
                    residual.factor_scale,
                    (out_features, in_features),
                    group.w1.as_ref(),
                    group.w1_a.as_ref(),
                    group.w1_b.as_ref(),
                    group.w2.as_ref(),
                    None,
                    group.w2_a.as_ref(),
                    group.w2_b.as_ref(),
                )
                .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?
                .ok_or_else(|| {
                    candle_gen::candle_core::Error::Msg(format!(
                        "ltx: LoKr target `{path}` has no allocation-free 2-D structured form"
                    ))
                })?;
                let factors = factors
                    .to_device(&device)
                    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                linear.push_additive_lokr_per_pass(factors, residual.pass_scales.clone())?;
                report.applied += 1;
                applied_by_spec[residual.source] += 1;
            }
            matched.insert(path.to_string());
        }
        Ok(())
    })?;

    if let Some((source, spec)) = specs
        .iter()
        .enumerate()
        .find(|(source, _)| applied_by_spec[*source] == 0)
    {
        return Err(CandleError::Msg(format!(
            "ltx: selected adapter #{} ({}) applied zero projection residuals; expected PEFT \
             `<path>.lora_A/B.weight` or `<path>.lokr_w1/w2` keys over the LTX-2.3 AudioVideo \
             transformer projection surface",
            source + 1,
            spec.path.display()
        )));
    }

    let unmatched: Vec<&str> = pending
        .keys()
        .chain(pending_lokr.keys())
        .filter(|path| !matched.contains(path.as_str()))
        .map(String::as_str)
        .collect();
    if !unmatched.is_empty() {
        return Err(CandleError::Msg(format!(
            "ltx: adapter target(s) did not match the loaded DiT: {}",
            unmatched.join(", ")
        )));
    }
    debug_assert_eq!(report.applied, applied_by_spec.into_iter().sum::<usize>());
    if ic_lora.is_some() && ic_lora_effect.projections == 0 {
        return Err(CandleError::Msg(
            "ltx: selected IC-LoRA applied zero nonzero stage-one projection residuals".into(),
        ));
    }
    Ok((report, ic_lora_effect))
}

/// Strict LTX-2.5 adapter install.  The underlying projection walker is shared with LTX-2.3, but
/// its source-scale fallback is disabled and unmatched targets remain fatal, so a selected adapter
/// can never be accepted without affecting the split-provider DiT.
pub fn install_ltx25_adapters(dit: &mut AvDiT, specs: &[AdapterSpec]) -> Result<AdditiveReport> {
    install_ltx_adapters_with_policy(dit, specs, InstallPolicy::Ltx25, None)
        .map(|(report, _)| report)
}

pub(crate) fn install_ltx25_dev_adapters(
    dit: &mut AvDiT,
    specs: &[AdapterSpec],
    cancel: &CancelFlag,
) -> Result<AdditiveReport> {
    install_ltx_adapters_with_policy(dit, specs, InstallPolicy::Ltx25Dev(cancel), None)
        .map(|(report, _)| report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{BTreeSet, HashMap};

    use candle_gen::candle_nn::{Linear, Module};
    use candle_gen::train::lora::LoraLinear;

    #[test]
    fn ltx25_declared_rank_caps_to_projection_dimensions_exactly() {
        assert_eq!(ltx25_factor_rank(450, 4096, 4096), 450);
        assert_eq!(ltx25_factor_rank(450, 2048, 32), 32);
        assert_eq!(ltx25_factor_rank(450, 256, 2048), 256);
        assert_eq!(ltx25_factor_rank(450, 128, 4096), 128);
    }

    #[test]
    fn canceled_refinement_pair_stops_before_factor_conversion() {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let scalar = Tensor::new(1f32, &Device::Cpu).unwrap();
        assert!(matches!(
            prepare_lora_pair(scalar.clone(), scalar, 1.0, &Device::Cpu, Some(&cancel)),
            Err(CandleError::Canceled)
        ));
    }

    #[test]
    fn deferred_factor_sources_use_the_same_order_and_scale_as_buffered_pairs() {
        let device = Device::Cpu;
        let cancel = CancelFlag::new();
        let spec = AdapterSpec::new("fixture.safetensors".into(), 1.0, AdapterKind::Lora);
        let meta = HashMap::from([
            ("lora_rank".into(), "1".into()),
            ("lora_alpha".into(), "3".into()),
        ]);
        let buffered = LoraPairStaging {
            spec: &spec,
            strict_scale: Some(ltx25_scale(&meta, &spec).unwrap()),
            device: &device,
            refinement_cancel: None,
        };
        let deferred = LoraPairStaging {
            refinement_cancel: Some(&cancel),
            ..buffered
        };
        let down = Tensor::new(&[[1.0f32, -2.0]], &device).unwrap();
        let up = Tensor::new(&[[3.0f32], [4.0]], &device).unwrap();
        let tensors = [down.clone(), up.clone(), down, up];
        let keys = [
            "a.lora_A.weight",
            "a.lora_B.weight",
            "z.lora_A.weight",
            "z.lora_B.weight",
        ];
        let indices = [3, 1, 2, 0];
        let mut buffered_report = AdditiveReport::default();
        let buffered_pairs = buffered
            .stage(
                &meta,
                indices.map(|index| (keys[index].into(), tensors[index].clone())),
                Ok,
                &mut buffered_report,
            )
            .unwrap();
        let mut actual_order = Vec::new();
        let mut deferred_report = AdditiveReport::default();
        let pairs = deferred
            .stage(
                &meta,
                indices.map(|index| (keys[index].into(), index)),
                |index| {
                    actual_order.push(index);
                    Ok(tensors[index].clone())
                },
                &mut deferred_report,
            )
            .unwrap();
        assert_eq!(actual_order, [0, 1, 2, 3]);
        assert_eq!(buffered_report, deferred_report);
        for (pair, buffered) in pairs.into_iter().zip(buffered_pairs) {
            let StagedLoraPair {
                path: name,
                a,
                b,
                alpha_over_rank,
            } = pair;
            let StagedLoraPair {
                path: buffered_name,
                a: buffered_a,
                b: buffered_b,
                alpha_over_rank: buffered_scale,
            } = buffered;
            assert_eq!(name, buffered_name);
            assert_eq!(alpha_over_rank, buffered_scale);
            assert_eq!(a.to_vec2::<f32>().unwrap(), vec![vec![1.0], vec![-2.0]]);
            assert_eq!(b.to_vec2::<f32>().unwrap(), vec![vec![9.0, 12.0]]);
            assert_eq!(
                a.to_vec2::<f32>().unwrap(),
                buffered_a.to_vec2::<f32>().unwrap()
            );
            assert_eq!(
                b.to_vec2::<f32>().unwrap(),
                buffered_b.to_vec2::<f32>().unwrap()
            );
        }
    }

    #[test]
    fn ic_lora_requires_effective_stage_one_scale_on_a_resolved_pair() {
        let mut effect = IcLoraEffect::default();
        effect.observe_projection(0.0, 0.8);
        effect.observe_projection(3.0, 0.0);
        assert_eq!(effect, IcLoraEffect::default());
        effect.observe_projection(3.0, -0.5);
        effect.observe_projection(1.0, 0.5);
        assert_eq!(effect.projections, 2);
        assert_eq!(effect.max_abs_stage_one_strength, 1.5);
    }

    #[test]
    fn key_mapping_is_exact() {
        for path in [
            "transformer_blocks.0.attn1.to_q",
            "transformer_blocks.47.attn2.to_k",
            "transformer_blocks.3.attn1.to_v",
            "transformer_blocks.9.attn2.to_out.0",
        ] {
            let key = format!("model.diffusion_model.{path}.lora_A.weight");
            assert_eq!(
                classify_lora_key(&key),
                Some((path.to_string(), Role::Down))
            );
        }
        for path in [
            "transformer_blocks.0.audio_attn1.to_q",
            "transformer_blocks.0.attn1.to_gate_logits",
            "transformer_blocks.0.ff.net.0.proj",
            "transformer_blocks.x.attn1.to_q",
        ] {
            assert!(classify_lora_key(&format!("{path}.lora_A.weight")).is_some());
        }
    }

    /// The published cond_safe adapter has 1,660 paired LoRA targets / 3,320 tensors. Its
    /// diffusers `diffusion_model.` wrapper is intentionally different from Candle's
    /// `model.diffusion_model.` builder root, but after normalization the complete AudioVideo
    /// surface must be present. The historical video-only visitor covered 768 tensors; accepting
    /// any such partial map would recreate the noise-render regression.
    #[test]
    fn cond_safe_key_mapping_is_complete_over_all_3320_tensors() {
        let mut provider_paths = BTreeSet::new();
        for stream in ["", "audio_"] {
            provider_paths.insert(format!("{stream}patchify_proj"));
            provider_paths.insert(format!("{stream}proj_out"));
            for controller in [
                format!("{stream}adaln_single"),
                format!("{stream}prompt_adaln_single"),
                if stream.is_empty() {
                    "av_ca_video_scale_shift_adaln_single".into()
                } else {
                    "av_ca_audio_scale_shift_adaln_single".into()
                },
                if stream.is_empty() {
                    "av_ca_a2v_gate_adaln_single".into()
                } else {
                    "av_ca_v2a_gate_adaln_single".into()
                },
            ] {
                provider_paths.insert(format!("{controller}.emb.timestep_embedder.linear_1"));
                provider_paths.insert(format!("{controller}.emb.timestep_embedder.linear_2"));
                provider_paths.insert(format!("{controller}.linear"));
            }
        }
        for block in 0..48 {
            for attention in [
                "attn1",
                "attn2",
                "audio_attn1",
                "audio_attn2",
                "audio_to_video_attn",
                "video_to_audio_attn",
            ] {
                for projection in ["to_q", "to_k", "to_v", "to_out.0", "to_gate_logits"] {
                    provider_paths.insert(format!(
                        "transformer_blocks.{block}.{attention}.{projection}"
                    ));
                }
            }
            for feed_forward in ["ff", "audio_ff"] {
                provider_paths.insert(format!(
                    "transformer_blocks.{block}.{feed_forward}.net.0.proj"
                ));
                provider_paths.insert(format!("transformer_blocks.{block}.{feed_forward}.net.2"));
            }
        }
        assert_eq!(provider_paths.len(), 1_660);

        let mut mapped = BTreeSet::new();
        let mut mapped_tensors = 0;
        for path in &provider_paths {
            for suffix in ["lora_A.weight", "lora_B.weight"] {
                let key = format!("diffusion_model.{path}.{suffix}");
                let (mapped_path, _) = classify_lora_key(&key).expect("published PEFT key");
                assert!(
                    provider_paths.contains(&mapped_path),
                    "unmapped target: {key}"
                );
                mapped.insert(mapped_path);
                mapped_tensors += 1;
            }
        }
        assert_eq!(mapped_tensors, 3_320);
        assert_eq!(mapped, provider_paths);
    }

    #[test]
    fn cond_safe_partial_surface_is_rejected_before_provider_matching() {
        let file = AdapterFile {
            tensors: HashMap::new(),
            meta: HashMap::from([(COND_SAFE_METADATA_KEY.into(), "true".into())]),
        };
        let error = validate_cond_safe_completeness(&file.meta, 768, 384)
            .unwrap_err()
            .to_string();
        assert!(error.contains("384 LoRA targets / 768 LoRA tensors"));
        assert!(error.contains("1660 targets / 3320 tensors"));
        assert!(error.contains("partial cond_safe adapters are unsafe"));
    }

    #[test]
    fn eros_pass_scales_preserve_both_distilled_stages() {
        let mut spec = AdapterSpec::new("eros.safetensors".into(), 0.25, AdapterKind::Lora);
        spec.pass_scales = Some(vec![0.8, 0.2]);
        assert_eq!(
            effective_pass_scales(&spec).unwrap(),
            vec![0.8_f32 as f64, 0.2_f32 as f64]
        );

        spec.pass_scales = Some(vec![0.6]);
        let error = effective_pass_scales(&spec).unwrap_err().to_string();
        assert!(error.contains("1 pass_scales") && error.contains("omit pass_scales"));

        spec.pass_scales = None;
        assert_eq!(effective_pass_scales(&spec).unwrap(), vec![0.25]);

        spec.pass_scales = Some(vec![0.6, 0.4, 0.2]);
        let error = effective_pass_scales(&spec).unwrap_err().to_string();
        assert!(error.contains("3 pass_scales") && error.contains("[stage1, stage2]"));
    }

    #[test]
    fn effective_pass_scales_reject_non_finite_entries() {
        let spec = AdapterSpec::new("nan.safetensors".into(), f32::NAN, AdapterKind::Lora);
        assert!(effective_pass_scales(&spec)
            .unwrap_err()
            .to_string()
            .contains("effective pass scales must be finite"));

        let mut spec = AdapterSpec::new("inf.safetensors".into(), 1.0, AdapterKind::Lora);
        spec.pass_scales = Some(vec![f32::INFINITY, 0.25]);
        assert!(effective_pass_scales(&spec)
            .unwrap_err()
            .to_string()
            .contains("effective pass scales must be finite"));
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn peft_lokr_routes_to_structured_residual_and_moves_forward() {
        let dev = Device::Cpu;
        let spec = AdapterSpec::new("peft-lokr.safetensors".into(), 1.0, AdapterKind::Lokr);
        let file = AdapterFile {
            tensors: HashMap::from([
                (
                    "transformer_blocks.0.attn1.to_q.lokr_w1".into(),
                    Tensor::from_vec(vec![2f32], (1, 1), &dev).unwrap(),
                ),
                (
                    "transformer_blocks.0.attn1.to_q.lokr_w2".into(),
                    Tensor::from_vec(vec![3f32], (1, 1), &dev).unwrap(),
                ),
            ]),
            meta: HashMap::from([
                ("networkType".into(), "lokr".into()),
                ("rank".into(), "1".into()),
                ("alpha".into(), "1".into()),
            ]),
        };
        assert_eq!(classify_format(&spec, &file).unwrap(), AdapterFormat::Lokr);
        for key in file.tensors.keys() {
            let (path, _factor) = classify_lokr_key(key).expect("canonical LoKr factor");
            assert_eq!(path, "transformer_blocks.0.attn1.to_q");
        }

        let factors = LokrFactors::build(
            1.0,
            (1, 1),
            file.tensors.get("transformer_blocks.0.attn1.to_q.lokr_w1"),
            None,
            None,
            file.tensors.get("transformer_blocks.0.attn1.to_q.lokr_w2"),
            None,
            None,
            None,
        )
        .unwrap()
        .expect("1x1 LoKr is structured");
        let base = Tensor::zeros((1, 1), DType::F32, &dev).unwrap();
        let mut linear = LoraLinear::from_linear(
            Linear::new(base, None),
            1,
            1,
            "transformer_blocks.0.attn1.to_q".into(),
        );
        linear.push_additive_lokr(factors);
        let out = linear
            .forward(&Tensor::from_vec(vec![5f32], (1, 1), &dev).unwrap())
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(out, [30.0]);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED adapters::tests::peft_lokr_routes_to_structured_residual_and_moves_forward");
    }

    #[test]
    fn lycoris_lokr_is_admitted_while_loha_is_rejected_explicitly() {
        let dev = Device::Cpu;
        let spec = AdapterSpec::new("lycoris.safetensors".into(), 1.0, AdapterKind::Lora);
        let loha = AdapterFile {
            tensors: HashMap::from([(
                "transformer_blocks.0.attn1.to_q.hada_w1_a".into(),
                Tensor::ones((1, 1), DType::F32, &dev).unwrap(),
            )]),
            meta: HashMap::new(),
        };
        let error = classify_format(&spec, &loha).unwrap_err().to_string();
        assert!(error.contains("LoHa") && error.contains("allocation-free"));

        let lokr = AdapterFile {
            tensors: HashMap::from([
                (
                    "transformer_blocks.0.attn1.to_q.lokr_w1".into(),
                    Tensor::ones((1, 1), DType::F32, &dev).unwrap(),
                ),
                (
                    "transformer_blocks.0.attn1.to_q.lokr_w2".into(),
                    Tensor::ones((1, 1), DType::F32, &dev).unwrap(),
                ),
            ]),
            meta: HashMap::new(),
        };
        assert_eq!(
            classify_format(&spec, &lokr).unwrap(),
            AdapterFormat::ThirdPartyLokr
        );
        let parsed = parse_lokr_thirdparty(&lokr).unwrap();
        let group = parsed
            .get("transformer_blocks.0.attn1.to_q")
            .expect("dotted LyCORIS target");
        let factors = LokrFactors::build(
            1.0,
            (1, 1),
            group.w1.as_ref(),
            group.w1_a.as_ref(),
            group.w1_b.as_ref(),
            group.w2.as_ref(),
            None,
            group.w2_a.as_ref(),
            group.w2_b.as_ref(),
        )
        .unwrap();
        assert!(factors.is_some(), "LyCORIS LoKr has a structured host form");
    }

    #[test]
    fn diff_patch_is_detected_for_loud_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("full-rank.safetensors");
        let tensors: HashMap<String, Tensor> = HashMap::from([(
            "transformer_blocks.0.attn1.to_q.diff".to_string(),
            Tensor::ones((1, 1), DType::F32, &Device::Cpu).unwrap(),
        )]);
        candle_gen::candle_core::safetensors::save(&tensors, &path).unwrap();
        let spec = AdapterSpec::new(path, 1.0, AdapterKind::Lora);
        let error = ensure_no_diff_patch(&spec).unwrap_err().to_string();
        assert!(error.contains("diff-patch") && error.contains("full-rank"));
    }
}
