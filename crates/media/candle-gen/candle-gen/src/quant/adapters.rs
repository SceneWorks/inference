//! Shared forward-time LoRA/LoKr installer for DiTs whose adapter keys resolve to the same dotted
//! paths exposed by their [`AdaptLinear`] visitor. The frozen base remains dense or packed; adapters
//! are stacked as additive residuals. Family-specific visitors stay in their provider crates.

use std::collections::{BTreeMap, HashSet};

use candle_core::{DType, Device, Result, Tensor};
use gen_core::adapter_routing::{
    families, keys_contain_bora, keys_contain_dora, split_adapter_key, AdapterAliasTable,
    AdapterFactorRole, AdapterInstallPlan, AdapterResolution, AdapterRowSlice, AdapterWeightKind,
    ResolvedAdapterTarget,
};
use gen_core::route::{AdapterInstallPolicy, AdapterSurface};
use gen_core::weightsmeta as wmeta;
use gen_core::{AdapterKind, AdapterSpec, CanonicalAdapterRouting, ExpertAdapterOrder, MoeExpert};

use crate::train::lora::{parse_lokr_metadata, reconstruct_lokr_delta, LoraAdapterMeta};
use crate::train::merge::{
    enforce_adapter_install_policy_with_moe, parse_loha_thirdparty, parse_lokr_thirdparty,
    read_adapter, read_scalar, slice_and_orient_lora_factors, swap_leading_halves, AdapterFile,
    LoraTriple,
};
use crate::{CandleError, Result as CResult};

use super::{apply_adapter_row_slice, AdaptLinear, LokrFactors, OrderedFoldOp, DEFAULT_DORA_EPS};

#[derive(Debug, Default, PartialEq, Eq)]
pub struct AdditiveAdapterReport {
    pub applied: usize,
    pub skipped_targets: Vec<String>,
    pub skipped_keys: usize,
}

struct PendingLora {
    source_key: String,
    a: Tensor,
    b: Tensor,
    scale: f64,
    source: usize,
}

struct PendingLokr {
    source_key: String,
    w1: Option<Tensor>,
    w1_a: Option<Tensor>,
    w1_b: Option<Tensor>,
    w2: Option<Tensor>,
    w2_a: Option<Tensor>,
    w2_b: Option<Tensor>,
    scale: f64,
    source: usize,
    up_slice: Option<AdapterRowSlice>,
}

/// Select the pure-data canonical [`AdapterAliasTable`] for `family` from `gen_core` (`WGT-3`),
/// replacing bespoke hand-written `bfl_candidates` / `wan_candidates` routines.
pub fn canonical_alias_table_for_family(family: &str) -> AdapterAliasTable {
    if family.starts_with("flux2") {
        families::flux2_canonical_alias_table()
    } else if family.starts_with("flux3") {
        families::flux3_alias_table()
    } else if family.starts_with("flux") || family.starts_with("chroma") {
        families::flux1_canonical_alias_table()
    } else if family.starts_with("wan") || family.starts_with("bernini") {
        families::wan_diffusers_alias_table()
    } else if family.starts_with("krea") {
        families::krea_alias_table()
    } else if family.starts_with("sd3") {
        families::sd3_alias_table()
    } else if family.starts_with("sdxl") || family.starts_with("kolors") {
        families::sdxl_alias_table()
    } else if family.starts_with("ltx") {
        families::ltx_candle_alias_table()
    } else if family.starts_with("minimax") || family.starts_with("h3") {
        families::minimax_h3_alias_table()
    } else {
        families::standard_dit_alias_table(family, &["lora_unet_", "lora_transformer_"])
    }
}

fn resolve_lora(
    file: &AdapterFile,
    alias_table: &AdapterAliasTable,
    scale: f32,
    source: usize,
    pending: &mut BTreeMap<String, Vec<PendingLora>>,
    skipped: &mut usize,
) -> CResult<()> {
    let mut triples: BTreeMap<String, LoraTriple> = BTreeMap::new();
    for (key, tensor) in &file.tensors {
        match split_adapter_key(key) {
            Some((stem, AdapterFactorRole::Down)) => {
                triples.entry(stem.to_string()).or_default().down = Some(tensor.clone())
            }
            Some((stem, AdapterFactorRole::Up)) => {
                triples.entry(stem.to_string()).or_default().up = Some(tensor.clone())
            }
            Some((stem, AdapterFactorRole::Alpha)) => {
                triples.entry(stem.to_string()).or_default().alpha =
                    Some(read_scalar(key, "alpha", tensor)?)
            }
            _ => *skipped += 1,
        }
    }
    let metadata = LoraAdapterMeta::from_file_metadata(&file.meta);
    let empty_kohya = BTreeMap::new();
    for (raw_stem, triple) in triples {
        let (Some(down), Some(up)) = (triple.down, triple.up) else {
            *skipped += 1;
            continue;
        };
        if down.rank() != 2 || up.rank() != 2 {
            *skipped += 1;
            continue;
        }
        let rank = down.dim(0)? as f64;
        if rank == 0.0 {
            *skipped += 1;
            continue;
        }
        let destinations: Vec<ResolvedAdapterTarget> = match alias_table
            .resolve_stem(&raw_stem, &empty_kohya)
        {
            AdapterResolution::Foreign => {
                *skipped += 1;
                continue;
            }
            AdapterResolution::Matched(targets) => targets,
            // Unresolved kohya flattened stem (`lora_unet_<flat>` / `lora_transformer_<flat>`):
            // retain under the raw flattened stem so the host visitor can match it against the
            // concrete visited canonical module names.
            AdapterResolution::Unmatched => vec![ResolvedAdapterTarget::direct(raw_stem.clone())],
        };
        for target in destinations {
            let target_path = target.canonical_module.clone();
            let (meta_alpha, meta_rank) = metadata
                .as_ref()
                .map_or((None, None), |m| m.effective(&target_path));
            let (down_sliced, up_sliced, _, alpha_opt) = slice_and_orient_lora_factors(
                &down,
                &up,
                None,
                triple.alpha.or(meta_alpha),
                &target,
            )?;
            let sliced_rank = down_sliced.dim(0)? as f64;
            let eff_rank = meta_rank.map(f64::from).unwrap_or(sliced_rank);
            if eff_rank == 0.0 {
                *skipped += 1;
                continue;
            }
            let alpha = alpha_opt.unwrap_or(eff_rank as f32) as f64;
            let a = down_sliced.to_dtype(DType::F32)?.t()?.contiguous()?;
            let b = (up_sliced.to_dtype(DType::F32)?.t()?.contiguous()? * (alpha / eff_rank))?;
            pending.entry(target_path).or_default().push(PendingLora {
                source_key: raw_stem.clone(),
                a,
                b,
                scale: scale as f64,
                source,
            });
        }
    }
    Ok(())
}

fn resolve_lokr(
    file: &AdapterFile,
    alias_table: &AdapterAliasTable,
    scale: f32,
    source: usize,
    pending: &mut BTreeMap<String, Vec<PendingLokr>>,
    skipped: &mut usize,
) -> CResult<()> {
    let (rank, alpha) = parse_lokr_metadata(
        file.meta.get("rank").map(String::as_str),
        file.meta.get("alpha").map(String::as_str),
    )?;
    let full_scale = alpha as f64 / rank as f64 * scale as f64;
    if !full_scale.is_finite() {
        return Err(CandleError::Msg(format!(
            "LoKr derived scale must be finite, got {full_scale}"
        )));
    }
    let mut grouped: BTreeMap<String, BTreeMap<&'static str, Tensor>> = BTreeMap::new();
    for (key, tensor) in &file.tensors {
        match split_adapter_key(key) {
            Some((stem, AdapterFactorRole::LokrFactor(factor))) if factor != "lokr_t2" => {
                grouped
                    .entry(stem.to_string())
                    .or_default()
                    .insert(factor, tensor.clone());
            }
            _ => *skipped += 1,
        }
    }
    let empty_kohya = BTreeMap::new();
    for (raw_stem, factors) in grouped {
        let destinations: Vec<(String, Option<AdapterRowSlice>)> =
            match alias_table.resolve_stem(&raw_stem, &empty_kohya) {
                AdapterResolution::Foreign => {
                    *skipped += 1;
                    continue;
                }
                AdapterResolution::Matched(targets) => targets
                    .into_iter()
                    .map(|t| (t.canonical_module, t.up_slice))
                    .collect(),
                AdapterResolution::Unmatched => vec![(raw_stem.clone(), None)],
            };
        for (target_path, up_slice) in destinations {
            pending.entry(target_path).or_default().push(PendingLokr {
                source_key: raw_stem.clone(),
                w1: factors.get("lokr_w1").cloned(),
                w1_a: factors.get("lokr_w1_a").cloned(),
                w1_b: factors.get("lokr_w1_b").cloned(),
                w2: factors.get("lokr_w2").cloned(),
                w2_a: factors.get("lokr_w2_a").cloned(),
                w2_b: factors.get("lokr_w2_b").cloned(),
                scale: full_scale,
                source,
                up_slice,
            });
        }
    }
    Ok(())
}

/// Installs a stack on a model that exposes its adaptable projections using canonical dotted keys.
/// `visit` must walk every adaptable projection exactly once. A non-empty stack that matches no
/// projection is an error, as are declared/file kind mismatches and adapter formats without a safe
/// additive representation (including DoRA/BoRA on packed bases).
pub fn install_dotted_adapters(
    family: &str,
    specs: &[AdapterSpec],
    device: &Device,
    visit: impl FnOnce(&mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>) -> Result<()>,
) -> CResult<AdditiveAdapterReport> {
    let alias_table = canonical_alias_table_for_family(family);
    let surface =
        AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual).with_routing(
            CanonicalAdapterRouting::new(family, "transformer", alias_table, true),
        );
    let (_plan, report) =
        install_dotted_adapters_with_policy(&surface, family, family, specs, false, device, visit)?;
    Ok(report)
}

/// Policy-enforcing entry point (`WGT-3`, `DEC-13`): inspects adapter headers, runs
/// [`gen_core::adapter_routing::resolve_adapter_install_policy`] against `surface`, enforces
/// merge-only / non-commutative-phased refusals or records explicit
/// `SwitchedToResidualForRuntimeScales`, executes strictly in `plan.ordered_fold.steps` order, and
/// refuses `DoRA`/`BoRA` on packed/non-dense bases rather than silently dropping magnitude vectors.
pub fn install_dotted_adapters_with_policy(
    surface: &AdapterSurface,
    route_id: &str,
    family: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
    device: &Device,
    visit: impl FnOnce(&mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>) -> Result<()>,
) -> CResult<(AdapterInstallPlan, AdditiveAdapterReport)> {
    install_dotted_adapters_with_policy_moe(
        surface,
        route_id,
        family,
        specs,
        needs_runtime_scales,
        None,
        None,
        device,
        visit,
    )
}

/// MoE-aware form of [`install_dotted_adapters_with_policy`] honoring [`MoeExpert`] filtering and
/// [`ExpertAdapterOrder`] (`WGT-3`, `DEC-13`).
#[allow(clippy::too_many_arguments)]
pub fn install_dotted_adapters_with_policy_moe(
    surface: &AdapterSurface,
    route_id: &str,
    family: &str,
    specs: &[AdapterSpec],
    needs_runtime_scales: bool,
    moe_expert: Option<MoeExpert>,
    expert_order: Option<ExpertAdapterOrder>,
    device: &Device,
    visit: impl FnOnce(&mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>) -> Result<()>,
) -> CResult<(AdapterInstallPlan, AdditiveAdapterReport)> {
    let plan = enforce_adapter_install_policy_with_moe(
        surface,
        route_id,
        specs,
        needs_runtime_scales,
        moe_expert,
        expert_order,
    )?;
    if plan.ordered_fold.steps.is_empty() {
        return Ok((plan, AdditiveAdapterReport::default()));
    }
    let alias_table = surface
        .routing
        .as_ref()
        .map(|r| r.alias_table.clone())
        .unwrap_or_else(|| canonical_alias_table_for_family(family));

    let report = if plan.ordered_fold.requires_strict_order {
        install_dotted_adapters_ordered_fold(
            family,
            &alias_table,
            specs,
            &plan,
            moe_expert.is_some(),
            visit,
        )?
    } else {
        let ordered_specs: Vec<AdapterSpec> = plan
            .ordered_fold
            .steps
            .iter()
            .map(|step| specs[step.request_slot].clone())
            .collect();
        install_dotted_adapters_with_alias_table(
            family,
            &alias_table,
            &ordered_specs,
            moe_expert.is_some(),
            device,
            visit,
        )?
    };
    Ok((plan, report))
}

/// Execute a strict ordered fold plan (`plan.ordered_fold.requires_strict_order == true`, i.e.
/// containing `DoRA` and/or `BoRA`) strictly in `plan.ordered_fold.steps` order over dense
/// [`AdaptLinear`] projections, structurally refusing packed/non-dense bases so DoRA magnitude
/// vectors or BoRA blocks are never silently dropped.
fn install_dotted_adapters_ordered_fold(
    family: &str,
    alias_table: &AdapterAliasTable,
    specs: &[AdapterSpec],
    plan: &AdapterInstallPlan,
    allow_moe_expert: bool,
    visit: impl FnOnce(&mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>) -> Result<()>,
) -> CResult<AdditiveAdapterReport> {
    enum StepTargetOp {
        Ready(OrderedFoldOp),
        Lokr {
            peft_stamped: bool,
            peft_alpha: f32,
            peft_rank: f32,
            tp: crate::train::merge::ThirdPartyLokr,
            target: ResolvedAdapterTarget,
            scale: f32,
        },
        Loha {
            tp: crate::train::merge::ThirdPartyLoha,
            target: ResolvedAdapterTarget,
            scale: f32,
        },
    }

    let empty_kohya = BTreeMap::new();
    let mut step_maps: Vec<BTreeMap<String, Vec<StepTargetOp>>> =
        Vec::with_capacity(plan.ordered_fold.steps.len());
    let mut report = AdditiveAdapterReport::default();

    for step in &plan.ordered_fold.steps {
        let spec = &specs[step.request_slot];
        if !spec.scale.is_finite() {
            return Err(CandleError::Msg(format!(
                "{family}: adapter {} scale must be finite, got {}",
                spec.path.display(),
                spec.scale
            )));
        }
        if !allow_moe_expert {
            if let Some(expert) = spec.moe_expert {
                return Err(CandleError::Msg(format!(
                    "{family}: adapter {} targets the {expert:?} MoE expert, but this model has a single denoiser",
                    spec.path.display()
                )));
            }
        }
        let af = read_adapter(&spec.path)?;
        let mut map: BTreeMap<String, Vec<StepTargetOp>> = BTreeMap::new();

        match step.weight_kind {
            AdapterWeightKind::Lora | AdapterWeightKind::Dora => {
                struct Parts {
                    down: Option<Tensor>,
                    up: Option<Tensor>,
                    magnitude: Option<Tensor>,
                    alpha: Option<f32>,
                    target: ResolvedAdapterTarget,
                }
                let mut groups: BTreeMap<String, Parts> = BTreeMap::new();
                for (key, tensor) in &af.tensors {
                    let Some((raw_stem, role)) = split_adapter_key(key) else {
                        report.skipped_keys += 1;
                        continue;
                    };
                    if !matches!(
                        role,
                        AdapterFactorRole::Down
                            | AdapterFactorRole::Up
                            | AdapterFactorRole::Alpha
                            | AdapterFactorRole::DoraMagnitude
                    ) {
                        report.skipped_keys += 1;
                        continue;
                    }
                    let targets = match alias_table.resolve_stem(raw_stem, &empty_kohya) {
                        AdapterResolution::Foreign => {
                            report.skipped_keys += 1;
                            continue;
                        }
                        AdapterResolution::Matched(t) => t,
                        AdapterResolution::Unmatched => {
                            vec![ResolvedAdapterTarget::direct(raw_stem.to_string())]
                        }
                    };
                    for target in targets {
                        let entry = groups
                            .entry(target.canonical_module.clone())
                            .or_insert_with(|| Parts {
                                down: None,
                                up: None,
                                magnitude: None,
                                alpha: None,
                                target: target.clone(),
                            });
                        match role {
                            AdapterFactorRole::Down => entry.down = Some(tensor.clone()),
                            AdapterFactorRole::Up => entry.up = Some(tensor.clone()),
                            AdapterFactorRole::DoraMagnitude => {
                                entry.magnitude = Some(tensor.clone())
                            }
                            AdapterFactorRole::Alpha => {
                                entry.alpha = Some(read_scalar(key, "alpha", tensor)?);
                            }
                            _ => {}
                        }
                    }
                }
                let meta_cfg = LoraAdapterMeta::from_file_metadata(&af.meta);
                for (module, parts) in groups {
                    let (Some(raw_down), Some(raw_up)) = (parts.down, parts.up) else {
                        report.skipped_keys += 1;
                        continue;
                    };
                    let (meta_alpha, meta_rank) = meta_cfg
                        .as_ref()
                        .map_or((None, None), |m| m.effective(&module));
                    let (down, up, magnitude, alpha_opt) = slice_and_orient_lora_factors(
                        &raw_down,
                        &raw_up,
                        parts.magnitude.as_ref(),
                        parts.alpha.or(meta_alpha),
                        &parts.target,
                    )?;
                    let factor_rank = down.dims().first().copied().unwrap_or(0) as f32;
                    let rank = meta_rank.unwrap_or(factor_rank);
                    let alpha = alpha_opt.unwrap_or(rank);
                    let effective_alpha = if factor_rank > 0.0 && rank > 0.0 && rank != factor_rank
                    {
                        ((f64::from(alpha) / f64::from(rank)) * f64::from(factor_rank)) as f32
                    } else {
                        alpha
                    };
                    let op = match magnitude {
                        Some(magnitude) => OrderedFoldOp::Dora {
                            down,
                            up,
                            magnitude,
                            alpha: effective_alpha,
                            scale: step.scale,
                            eps: DEFAULT_DORA_EPS,
                        },
                        None => OrderedFoldOp::Lora {
                            down,
                            up,
                            alpha: effective_alpha,
                            scale: step.scale,
                        },
                    };
                    map.entry(module).or_default().push(StepTargetOp::Ready(op));
                }
            }
            AdapterWeightKind::Bora => {
                #[derive(Default)]
                struct BoraParts {
                    blocks: Option<Tensor>,
                    bora_a: Option<Tensor>,
                    bora_b: Option<Tensor>,
                    local_scale: Option<f32>,
                }
                let mut groups: BTreeMap<String, BoraParts> = BTreeMap::new();
                for (key, tensor) in &af.tensors {
                    let Some((raw_stem, role)) = split_adapter_key(key) else {
                        report.skipped_keys += 1;
                        continue;
                    };
                    let targets = match alias_table.resolve_stem(raw_stem, &empty_kohya) {
                        AdapterResolution::Foreign => {
                            report.skipped_keys += 1;
                            continue;
                        }
                        AdapterResolution::Matched(t) => t,
                        AdapterResolution::Unmatched => {
                            vec![ResolvedAdapterTarget::direct(raw_stem.to_string())]
                        }
                    };
                    for target in targets {
                        let entry = groups.entry(target.canonical_module).or_default();
                        match role {
                            AdapterFactorRole::BoraBlock => entry.blocks = Some(tensor.clone()),
                            AdapterFactorRole::BoraA => entry.bora_a = Some(tensor.clone()),
                            AdapterFactorRole::BoraB => entry.bora_b = Some(tensor.clone()),
                            AdapterFactorRole::BoraScale => {
                                entry.local_scale = Some(read_scalar(key, "bora_scale", tensor)?);
                            }
                            _ => report.skipped_keys += 1,
                        }
                    }
                }
                for (module, parts) in groups {
                    let eff_scale = step.scale * parts.local_scale.unwrap_or(1.0);
                    let op = match (parts.blocks, parts.bora_a, parts.bora_b) {
                        (Some(blocks), _, _) => OrderedFoldOp::Bora {
                            blocks,
                            scale: eff_scale,
                        },
                        (None, Some(bora_a), Some(bora_b)) => OrderedFoldOp::BoraLowRank {
                            bora_a,
                            bora_b,
                            scale: eff_scale,
                        },
                        _ => {
                            report.skipped_keys += 1;
                            continue;
                        }
                    };
                    map.entry(module).or_default().push(StepTargetOp::Ready(op));
                }
            }
            AdapterWeightKind::Lokr => {
                let peft_stamped = af.declares_lokr();
                let (peft_rank, peft_alpha) = if peft_stamped {
                    parse_lokr_metadata(
                        af.meta.get("rank").map(String::as_str),
                        af.meta.get("alpha").map(String::as_str),
                    )?
                } else {
                    (1.0, 1.0)
                };
                for (raw_stem, tp) in parse_lokr_thirdparty(&af)? {
                    let targets = match alias_table.resolve_stem(&raw_stem, &empty_kohya) {
                        AdapterResolution::Foreign => {
                            report.skipped_keys += 1;
                            continue;
                        }
                        AdapterResolution::Matched(t) => t,
                        AdapterResolution::Unmatched => {
                            vec![ResolvedAdapterTarget::direct(raw_stem.clone())]
                        }
                    };
                    for target in targets {
                        let module = target.canonical_module.clone();
                        map.entry(module).or_default().push(StepTargetOp::Lokr {
                            peft_stamped,
                            peft_alpha,
                            peft_rank,
                            tp: crate::train::merge::ThirdPartyLokr {
                                w1: tp.w1.clone(),
                                w1_a: tp.w1_a.clone(),
                                w1_b: tp.w1_b.clone(),
                                w2: tp.w2.clone(),
                                w2_a: tp.w2_a.clone(),
                                w2_b: tp.w2_b.clone(),
                                alpha: tp.alpha,
                            },
                            target,
                            scale: step.scale,
                        });
                    }
                }
            }
            AdapterWeightKind::Loha => {
                for (raw_stem, tp) in parse_loha_thirdparty(&af)? {
                    let targets = match alias_table.resolve_stem(&raw_stem, &empty_kohya) {
                        AdapterResolution::Foreign => {
                            report.skipped_keys += 1;
                            continue;
                        }
                        AdapterResolution::Matched(t) => t,
                        AdapterResolution::Unmatched => {
                            vec![ResolvedAdapterTarget::direct(raw_stem.clone())]
                        }
                    };
                    for target in targets {
                        let module = target.canonical_module.clone();
                        map.entry(module).or_default().push(StepTargetOp::Loha {
                            tp: crate::train::merge::ThirdPartyLoha {
                                w1_a: tp.w1_a.clone(),
                                w1_b: tp.w1_b.clone(),
                                w2_a: tp.w2_a.clone(),
                                w2_b: tp.w2_b.clone(),
                                alpha: tp.alpha,
                            },
                            target,
                            scale: step.scale,
                        });
                    }
                }
            }
            AdapterWeightKind::DiffPatch => {
                for (key, tensor) in &af.tensors {
                    let Some((raw_stem, AdapterFactorRole::DiffWeight)) = split_adapter_key(key)
                    else {
                        continue;
                    };
                    let targets = match alias_table.resolve_stem(raw_stem, &empty_kohya) {
                        AdapterResolution::Foreign => continue,
                        AdapterResolution::Matched(t) => t,
                        AdapterResolution::Unmatched => {
                            vec![ResolvedAdapterTarget::direct(raw_stem.to_string())]
                        }
                    };
                    for target in targets {
                        let mut delta = match &target.up_slice {
                            Some(slice) => apply_adapter_row_slice(tensor, slice)?,
                            None => tensor.clone(),
                        };
                        if target.half_swap {
                            delta = swap_leading_halves(&delta)?;
                        }
                        map.entry(target.canonical_module)
                            .or_default()
                            .push(StepTargetOp::Ready(OrderedFoldOp::AdditiveDelta {
                                delta,
                                scale: step.scale,
                            }));
                    }
                }
            }
        }
        step_maps.push(map);
    }

    let mut matched: HashSet<(usize, String)> = HashSet::new();
    let mut applied_steps: HashSet<usize> = HashSet::new();
    let mut unsupported_err: Option<CandleError> = None;

    let mut visitor = |path: &str, linear: &mut AdaptLinear| -> Result<()> {
        let (out_features, in_features) = linear.base_shape();
        let flat = path.replace('.', "_");
        let lookup_keys = [
            path.to_string(),
            format!("lora_unet_{flat}"),
            format!("lora_transformer_{flat}"),
        ];
        for (step_idx, step_map) in step_maps.iter().enumerate() {
            for key in &lookup_keys {
                let Some(ops) = step_map.get(key) else {
                    continue;
                };
                if linear.dense_base().is_none() {
                    unsupported_err = Some(CandleError::Unsupported(format!(
                        "{family}: cannot execute ordered DoRA/BoRA adapter fold on non-dense/packed \
                         projection `{path}` (DoRA magnitude vectors and BoRA blocks cannot be \
                         represented as additive residuals)"
                    )));
                    return Err(candle_core::Error::Msg(
                        "non-dense projection refused for DoRA/BoRA ordered fold".into(),
                    ));
                }
                matched.insert((step_idx, key.clone()));
                for op in ops {
                    let fold_op = match op {
                        StepTargetOp::Ready(ready) => ready.clone(),
                        StepTargetOp::Lokr {
                            peft_stamped,
                            peft_alpha,
                            peft_rank,
                            tp,
                            target,
                            scale,
                        } => {
                            let shape_arg = target
                                .up_slice
                                .is_none()
                                .then_some((out_features, in_features));
                            let mut delta = if *peft_stamped {
                                reconstruct_lokr_delta(
                                    tp.w1.as_ref(),
                                    tp.w1_a.as_ref(),
                                    tp.w1_b.as_ref(),
                                    tp.w2.as_ref(),
                                    tp.w2_a.as_ref(),
                                    tp.w2_b.as_ref(),
                                    *peft_alpha,
                                    *peft_rank,
                                    *scale,
                                    shape_arg,
                                )
                            } else {
                                tp.delta(shape_arg, *scale)
                            }
                            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            if let Some(slice) = &target.up_slice {
                                delta = apply_adapter_row_slice(&delta, slice)
                                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            }
                            if target.half_swap {
                                delta = swap_leading_halves(&delta)
                                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            }
                            OrderedFoldOp::AdditiveDelta { delta, scale: 1.0 }
                        }
                        StepTargetOp::Loha { tp, target, scale } => {
                            let shape_arg = target
                                .up_slice
                                .is_none()
                                .then_some((out_features, in_features));
                            let mut delta = tp
                                .delta(shape_arg, *scale)
                                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            if let Some(slice) = &target.up_slice {
                                delta = apply_adapter_row_slice(&delta, slice)
                                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            }
                            if target.half_swap {
                                delta = swap_leading_halves(&delta)
                                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                            }
                            OrderedFoldOp::AdditiveDelta { delta, scale: 1.0 }
                        }
                    };
                    linear
                        .fold_dense_ordered(&[fold_op])
                        .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                    report.applied += 1;
                    applied_steps.insert(step_idx);
                }
            }
        }
        Ok(())
    };

    let visit_res = visit(&mut visitor);
    if let Some(err) = unsupported_err {
        return Err(err);
    }
    visit_res?;

    for (step_idx, step_map) in step_maps.iter().enumerate() {
        for key in step_map.keys() {
            if !matched.contains(&(step_idx, key.clone())) {
                report.skipped_targets.push(key.clone());
            }
        }
    }
    if let Some(step) = plan
        .ordered_fold
        .steps
        .iter()
        .find(|s| !applied_steps.contains(&s.execution_index))
    {
        let spec = &specs[step.request_slot];
        return Err(CandleError::Msg(format!(
            "{family}: adapter {} matched no compatible model projection; every selected adapter must apply",
            spec.path.display()
        )));
    }
    Ok(report)
}

fn install_dotted_adapters_with_alias_table(
    family: &str,
    alias_table: &AdapterAliasTable,
    specs: &[AdapterSpec],
    allow_moe_expert: bool,
    device: &Device,
    visit: impl FnOnce(&mut dyn FnMut(&str, &mut AdaptLinear) -> Result<()>) -> Result<()>,
) -> CResult<AdditiveAdapterReport> {
    let mut loras: BTreeMap<String, Vec<PendingLora>> = BTreeMap::new();
    let mut lokrs: BTreeMap<String, Vec<PendingLokr>> = BTreeMap::new();
    let mut report = AdditiveAdapterReport::default();
    for (source, spec) in specs.iter().enumerate() {
        if !spec.scale.is_finite() {
            return Err(CandleError::Msg(format!(
                "{family}: adapter {} scale must be finite, got {}",
                spec.path.display(),
                spec.scale
            )));
        }
        if !allow_moe_expert {
            if let Some(expert) = spec.moe_expert {
                return Err(CandleError::Msg(format!(
                    "{family}: adapter {} targets the {expert:?} MoE expert, but this model has a single denoiser",
                    spec.path.display()
                )));
            }
        }
        let file = read_adapter(&spec.path)?;
        if keys_contain_dora(file.tensors.keys().map(String::as_str)) {
            return Err(CandleError::Unsupported(format!(
                "{family}: DoRA has no packed-safe additive representation (cannot drop magnitude vectors): {}",
                spec.path.display()
            )));
        }
        if keys_contain_bora(file.tensors.keys().map(String::as_str)) {
            return Err(CandleError::Unsupported(format!(
                "{family}: BoRA has no packed-safe additive representation: {}",
                spec.path.display()
            )));
        }
        let keys_lokr = wmeta::keys_contain_lokr(file.tensors.keys().map(String::as_str));
        let keys_loha = wmeta::keys_contain_loha(file.tensors.keys().map(String::as_str));
        if keys_loha {
            return Err(CandleError::Msg(format!(
                "{family}: LoHa has no packed-safe additive representation: {}",
                spec.path.display()
            )));
        }
        if keys_lokr && !file.declares_lokr() {
            return Err(CandleError::Msg(format!(
                "{family}: untagged LyCORIS LoKr cannot be scaled truthfully on an additive tier: {}",
                spec.path.display()
            )));
        }
        match (spec.kind, file.declares_lokr()) {
            (AdapterKind::Lora, true) => {
                return Err(CandleError::Msg(format!(
                    "{family}: adapter {} was declared LoRA but its metadata says networkType=lokr",
                    spec.path.display()
                )));
            }
            (AdapterKind::Lokr, false) => {
                return Err(CandleError::Msg(format!(
                    "{family}: adapter {} was declared LoKr but does not declare networkType=lokr",
                    spec.path.display()
                )));
            }
            (AdapterKind::Lokr, true) => resolve_lokr(
                &file,
                alias_table,
                spec.scale,
                source,
                &mut lokrs,
                &mut report.skipped_keys,
            )?,
            (AdapterKind::Lora, false) => resolve_lora(
                &file,
                alias_table,
                spec.scale,
                source,
                &mut loras,
                &mut report.skipped_keys,
            )?,
        }
    }

    let mut matched = HashSet::new();
    let mut applied_sources = HashSet::new();
    let mut visitor = |path: &str, linear: &mut AdaptLinear| -> Result<()> {
        let (out_features, in_features) = linear.base_shape();
        let flat = path.replace('.', "_");
        let lookup_keys = [
            path.to_string(),
            format!("lora_unet_{flat}"),
            format!("lora_transformer_{flat}"),
        ];
        for key in &lookup_keys {
            let Some(items) = loras.get(key) else {
                continue;
            };
            matched.insert(key.clone());
            for item in items {
                let a = &item.a;
                let b = &item.b;
                if a.dims()[0] != in_features || b.dims()[1] != out_features {
                    if linear.is_nvfp4() {
                        return Err(candle_core::Error::Msg(format!(
                            "{family}: LoRA factors for `{}` reconstruct [in={}, out={}], which \
                             does not compose against the NVFP4 base [out={out_features}, \
                             in={in_features}]; an NVFP4 base refuses a mismatched factor rather \
                             than skipping it",
                            item.source_key,
                            a.dims()[0],
                            b.dims()[1],
                        )));
                    }
                    report.skipped_keys += 1;
                    continue;
                }
                linear
                    .push_lora(a.to_device(device)?, b.to_device(device)?, item.scale)
                    .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
                report.applied += 1;
                applied_sources.insert(item.source);
            }
        }
        for key in &lookup_keys {
            let Some(items) = lokrs.get(key) else {
                continue;
            };
            matched.insert(key.clone());
            for item in items {
                let built = match &item.up_slice {
                    Some(AdapterRowSlice::EqualChunk { count: _, index }) => {
                        LokrFactors::build_sliced(
                            item.scale,
                            in_features,
                            (*index * out_features, out_features),
                            item.w1.as_ref(),
                            item.w1_a.as_ref(),
                            item.w1_b.as_ref(),
                            item.w2.as_ref(),
                            None,
                            item.w2_a.as_ref(),
                            item.w2_b.as_ref(),
                        )
                    }
                    Some(AdapterRowSlice::Range { row_start, row_len }) => {
                        if *row_len != out_features {
                            return Err(candle_core::Error::Msg(format!(
                                "{family}: fused LoKr target `{}` output slice has length {row_len}, expected host width {out_features}",
                                item.source_key
                            )));
                        }
                        LokrFactors::build_sliced(
                            item.scale,
                            in_features,
                            (*row_start, *row_len),
                            item.w1.as_ref(),
                            item.w1_a.as_ref(),
                            item.w1_b.as_ref(),
                            item.w2.as_ref(),
                            None,
                            item.w2_a.as_ref(),
                            item.w2_b.as_ref(),
                        )
                    }
                    Some(AdapterRowSlice::Dims { dims, index }) => {
                        let start: usize = dims[..*index].iter().sum();
                        let len = dims[*index];
                        if len != out_features {
                            return Err(candle_core::Error::Msg(format!(
                                "{family}: fused LoKr target `{}` output slice has length {len}, expected host width {out_features}",
                                item.source_key
                            )));
                        }
                        LokrFactors::build_sliced(
                            item.scale,
                            in_features,
                            (start, len),
                            item.w1.as_ref(),
                            item.w1_a.as_ref(),
                            item.w1_b.as_ref(),
                            item.w2.as_ref(),
                            None,
                            item.w2_a.as_ref(),
                            item.w2_b.as_ref(),
                        )
                    }
                    Some(AdapterRowSlice::EqualChunkIfDivisible { .. }) | None => {
                        LokrFactors::build(
                            item.scale,
                            (out_features, in_features),
                            item.w1.as_ref(),
                            item.w1_a.as_ref(),
                            item.w1_b.as_ref(),
                            item.w2.as_ref(),
                            None,
                            item.w2_a.as_ref(),
                            item.w2_b.as_ref(),
                        )
                    }
                };
                let Some(factors) =
                    built.map_err(|error| candle_core::Error::Msg(error.to_string()))?
                else {
                    return Err(candle_core::Error::Msg(format!(
                        "{family}: LoKr target `{}` has no packed-safe structured form",
                        item.source_key
                    )));
                };
                linear
                    .push_lokr_structured(
                        factors
                            .to_device(device)
                            .map_err(|error| candle_core::Error::Msg(error.to_string()))?,
                    )
                    .map_err(|error| candle_core::Error::Msg(error.to_string()))?;
                report.applied += 1;
                applied_sources.insert(item.source);
            }
        }
        Ok(())
    };
    visit(&mut visitor)?;

    for path in loras.keys().chain(lokrs.keys()) {
        if !matched.contains(path) {
            report.skipped_targets.push(path.clone());
        }
    }
    if let Some((_source, spec)) = specs
        .iter()
        .enumerate()
        .find(|(source, _)| !applied_sources.contains(source))
    {
        return Err(CandleError::Msg(format!(
            "{family}: adapter {} matched no compatible model projection; every selected adapter must apply (expected dotted PEFT/diffusers LoRA or PEFT-stamped LoKr keys matching the model visitor)",
            spec.path.display()
        )));
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_nn::Linear;
    use std::collections::HashMap;

    fn write_lora(path: &std::path::Path, target: &str, in_dim: usize, out_dim: usize) {
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        tensors.insert(
            format!("{target}.lora_A.weight"),
            Tensor::ones((1, in_dim), DType::F32, &device).unwrap(),
        );
        tensors.insert(
            format!("{target}.lora_B.weight"),
            Tensor::ones((out_dim, 1), DType::F32, &device).unwrap(),
        );
        candle_core::safetensors::save(&tensors, path).unwrap();
    }

    fn write_lokr(path: &std::path::Path, target: &str, w1: Tensor, w2: Tensor, alpha: &str) {
        let tensors = HashMap::from([
            (format!("{target}.lokr_w1"), w1),
            (format!("{target}.lokr_w2"), w2),
        ]);
        safetensors::serialize_to_file(
            tensors.into_iter().collect::<Vec<_>>(),
            Some(HashMap::from([
                ("networkType".to_string(), "lokr".to_string()),
                ("rank".to_string(), "1".to_string()),
                ("alpha".to_string(), alpha.to_string()),
            ])),
            path,
        )
        .unwrap();
    }

    #[test]
    fn dotted_classification_strips_namespaces_and_preserves_stack_targets() {
        let table = canonical_alias_table_for_family("fixture");
        let empty = BTreeMap::new();
        let resolve = |k: &str| {
            let (role, res) = table.resolve_key(k, &empty)?;
            Some((res.single_module()?.to_string(), role))
        };
        assert_eq!(
            resolve("transformer.layers.0.attn.q.lora_A.weight"),
            Some(("layers.0.attn.q".into(), AdapterFactorRole::Down))
        );
        assert_eq!(
            resolve("diffusion_model.layers.0.attn.q.lora_up.weight"),
            Some(("layers.0.attn.q".into(), AdapterFactorRole::Up))
        );
        assert_eq!(
            resolve("transformer.layers.0.attn.q.lokr_w2_b"),
            Some((
                "layers.0.attn.q".into(),
                AdapterFactorRole::LokrFactor("lokr_w2_b")
            ))
        );
        // sc-24158: a raw PEFT `save_pretrained` wrapper, alone or over a namespace.
        assert_eq!(
            resolve("base_model.model.layers.0.attn.q.lora_A.weight"),
            Some(("layers.0.attn.q".into(), AdapterFactorRole::Down))
        );
        assert_eq!(
            resolve("base_model.model.transformer.layers.0.attn.q.lora_B.weight"),
            Some(("layers.0.attn.q".into(), AdapterFactorRole::Up))
        );
    }

    /// sc-24163 (E13): the installed LoRA is priced at what it actually holds on device. The
    /// installer upcasts every factor to f32, and the first forward at the compute dtype caches one
    /// more copy at that width. The file length is half of that f32 copy for a bf16 file, and that
    /// is the size the overlay used to be priced at. Measured on CUDA (Qwen-Image 2.1, 768²): a
    /// bf16 and an f32 LoRA with the same factors both added 6 B per factor element at the render
    /// peak.
    ///
    /// *Mutations that red this:* pricing at the file length (`adapter_stack_resident_bytes`), or
    /// dropping the prepared copy's width from `adapter_stack_upcast_resident_bytes`.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_overlay_price_covers_the_installed_factors_for_bf16_and_f32_files() {
        use gen_core::{
            adapter_stack_resident_bytes, adapter_stack_upcast_resident_bytes,
            AdapterResidencyMode::Additive,
        };
        let temp = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        let (rank, in_dim, out_dim) = (8, 64, 32);
        let elements = (rank * in_dim + out_dim * rank) as u64;
        for file_dtype in [DType::BF16, DType::F32] {
            let path = temp.path().join(format!("{file_dtype:?}.safetensors"));
            let tensors = HashMap::from([
                (
                    "layers.0.proj.lora_A.weight".to_owned(),
                    Tensor::ones((rank, in_dim), file_dtype, &device).unwrap(),
                ),
                (
                    "layers.0.proj.lora_B.weight".to_owned(),
                    Tensor::ones((out_dim, rank), file_dtype, &device).unwrap(),
                ),
            ]);
            candle_core::safetensors::save(&tensors, &path).unwrap();
            let specs = vec![AdapterSpec::new(path, 1.0, AdapterKind::Lora)];
            // A half-precision host (the GPU tiers compute at bf16; CPU has an f16 matmul) and an
            // f32 one, where the prepared copy is the f32 factors themselves.
            for (compute, width) in [(DType::F16, 2u64), (DType::F32, 4)] {
                let base = Tensor::zeros((out_dim, in_dim), compute, &device).unwrap();
                let mut linear = AdaptLinear::from_dense(Linear::new(base, None), in_dim, out_dim);
                install_dotted_adapters("fixture", &specs, &device, |visitor| {
                    visitor("layers.0.proj", &mut linear)
                })
                .unwrap();
                let x = Tensor::ones((1, 4, in_dim), compute, &device).unwrap();
                linear.forward(&x).unwrap();
                let resident = linear.frozen_adapter_bytes() as u64;
                let prepared = if width == 4 { 0 } else { width };
                assert_eq!(
                    resident,
                    elements * (4 + prepared),
                    "{file_dtype:?} file on a {compute:?} host: f32 factors + the prepared copy"
                );
                let priced = adapter_stack_upcast_resident_bytes(
                    &specs,
                    Additive,
                    width,
                    gen_core::UpcastLoraCopy::Cached,
                )
                .unwrap();
                assert!(
                    priced >= resident,
                    "{file_dtype:?} on {compute:?}: priced {priced} < resident {resident}"
                );
                assert_eq!(
                    priced, resident,
                    "{file_dtype:?} on {compute:?}: a plain LoRA is priced exactly"
                );
                if width == 2 {
                    let file = adapter_stack_resident_bytes(&specs, Additive).unwrap();
                    assert!(
                        file < resident,
                        "the file length ({file}) under-prices the installed factors ({resident})"
                    );
                }
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED quant::adapters::tests::the_overlay_price_covers_the_installed_factors_for_bf16_and_f32_files");
    }

    /// sc-24163 review: a **low-rank** LoKr is priced at what `LokrFactors::build` +
    /// `push_lokr_structured` actually hold, not at its stored elements. The build materializes
    /// `w2 = w2_a·w2_b` to its full `[b, d]` in f32 (here 32×16 = 512 elements against 96 stored),
    /// and the forward caches `w1` and `w2ᵀ` at the compute width. The candle-gen-qwen-image edit
    /// stack, the SDXL packed tiers and Qwen-Image 2.1 all install LoKr this way and all price it
    /// through `gen_core::LokrKroneckerDims`.
    ///
    /// *Mutations that red this:* pricing LoKr tensors per stored element like a LoRA, dropping
    /// the `w2ᵀ` copy from `LokrKroneckerDims::resident_bytes`, or dropping the `w1` copy at a
    /// narrower compute width.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_overlay_price_covers_an_installed_low_rank_lokr() {
        use gen_core::{
            adapter_stack_upcast_resident_bytes, AdapterResidencyMode::Additive, UpcastLoraCopy,
        };
        let temp = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        // w1 [2, 4] ⊗ w2 [32, 16] = [64, 64]; w2 low-rank r = 2.
        let (a, c, b, d, r) = (2usize, 4usize, 32usize, 16usize, 2usize);
        let ones = |shape: (usize, usize)| Tensor::ones(shape, DType::BF16, &device).unwrap();
        let (w1, w2_a, w2_b) = (ones((a, c)), ones((b, r)), ones((r, d)));
        let path = temp.path().join("lokr.safetensors");
        let tensors = HashMap::from([
            ("layers.0.proj.lokr_w1".to_owned(), w1.clone()),
            ("layers.0.proj.lokr_w2_a".to_owned(), w2_a.clone()),
            ("layers.0.proj.lokr_w2_b".to_owned(), w2_b.clone()),
        ]);
        safetensors::serialize_to_file(
            tensors.into_iter().collect::<Vec<_>>(),
            Some(HashMap::from([
                ("networkType".to_string(), "lokr".to_string()),
                ("rank".to_string(), "2".to_string()),
                ("alpha".to_string(), "2".to_string()),
            ])),
            &path,
        )
        .unwrap();
        let specs = vec![AdapterSpec::new(path, 1.0, AdapterKind::Lokr)];
        for (compute, width) in [(DType::F16, 2u64), (DType::F32, 4)] {
            let (out_f, in_f) = (a * b, c * d);
            let base = Tensor::zeros((out_f, in_f), compute, &device).unwrap();
            let mut linear = AdaptLinear::from_dense(Linear::new(base, None), in_f, out_f);
            let factors = LokrFactors::build(
                1.0,
                (out_f, in_f),
                Some(&w1),
                None,
                None,
                None,
                None,
                Some(&w2_a),
                Some(&w2_b),
            )
            .unwrap()
            .expect("the factors reconstruct the projection");
            linear.push_lokr_structured(factors).unwrap();
            let x = Tensor::ones((1, 3, in_f), compute, &device).unwrap();
            linear.forward(&x).unwrap();
            let resident = linear.frozen_adapter_bytes() as u64;
            let priced = adapter_stack_upcast_resident_bytes(
                &specs,
                Additive,
                width,
                UpcastLoraCopy::Cached,
            )
            .unwrap();
            assert!(
                priced >= resident,
                "{compute:?}: priced {priced} < installed {resident}"
            );
            assert_eq!(
                priced, resident,
                "{compute:?}: a LoKr module is priced exactly"
            );
            let stored = ((a * c + b * r + r * d) as u64) * (4 + width);
            assert!(
                stored < resident,
                "per-stored-element pricing ({stored}) under-prices the installed LoKr ({resident})"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED quant::adapters::tests::the_overlay_price_covers_an_installed_low_rank_lokr");
    }

    #[test]
    fn installs_a_stacked_lora_on_dense_and_fails_closed_on_zero_match() {
        let temp = tempfile::tempdir().unwrap();
        let first = temp.path().join("first.safetensors");
        let second = temp.path().join("second.safetensors");
        write_lora(&first, "layers.0.proj", 2, 2);
        write_lora(&second, "layers.0.proj", 2, 2);
        let specs = vec![
            AdapterSpec::new(first, 0.5, AdapterKind::Lora),
            AdapterSpec::new(second, 1.0, AdapterKind::Lora),
        ];
        let device = Device::Cpu;
        let base = Tensor::zeros((2, 2), DType::F32, &device).unwrap();
        let mut linear = AdaptLinear::from_dense(Linear::new(base, None), 2, 2);
        let report = install_dotted_adapters("fixture", &specs, &device, |visitor| {
            visitor("layers.0.proj", &mut linear)
        })
        .unwrap();
        assert_eq!(report.applied, 2);
        assert!(linear.is_adapted());

        let missing = temp.path().join("missing.safetensors");
        write_lora(&missing, "layers.9.missing", 2, 2);
        let mut untouched = AdaptLinear::from_dense(
            Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
            2,
            2,
        );
        install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(missing, 1.0, AdapterKind::Lora)],
            &device,
            |visitor| visitor("layers.0.proj", &mut untouched),
        )
        .expect_err("an adapter that reaches no model projection must fail closed");

        let partial = temp.path().join("partial-stack-miss.safetensors");
        write_lora(&partial, "layers.9.missing", 2, 2);
        let mut partially_adapted = AdaptLinear::from_dense(
            Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
            2,
            2,
        );
        let error = install_dotted_adapters(
            "fixture",
            &[
                specs[0].clone(),
                AdapterSpec::new(partial.clone(), 1.0, AdapterKind::Lora),
            ],
            &device,
            |visitor| visitor("layers.0.proj", &mut partially_adapted),
        )
        .expect_err("one valid adapter must not hide a later zero-match adapter");
        assert!(error.to_string().contains(&partial.display().to_string()));
    }

    /// **sc-11045 fix round (MAJOR 7): a mis-shaped factor against an NVFP4 host is a typed
    /// refusal at install, never a silent `skipped_keys` bump.** The scenario the silent skip
    /// hides is exactly this one: an adapter whose file also carries a well-shaped factor for a
    /// sibling projection "applies" (the whole-spec zero-match check passes) while the mis-shaped
    /// key is dropped — a partially, silently un-adapted NVFP4 render (epic E6).
    ///
    /// # Mutation
    ///
    /// Remove the `linear.is_nvfp4()` refusal in the visitor's shape check (restore the plain
    /// `skipped_keys += 1; continue`): the install below succeeds with one silently skipped key
    /// and the `unwrap_err` goes red.
    #[test]
    fn a_mis_shaped_factor_against_an_nvfp4_host_refuses_instead_of_skipping() {
        use super::super::{ActPrecision, Nvfp4Linear};

        let temp = tempfile::tempdir().unwrap();
        let adapter = temp.path().join("nvfp4-mixed-shapes.safetensors");
        // One well-shaped target ("layers.0.good": 64→32) and one mis-shaped ("layers.0.bad":
        // written 16→32 against a 64→32 host) in the SAME file.
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        for (target, in_dim) in [("layers.0.good", 64usize), ("layers.0.bad", 16usize)] {
            tensors.insert(
                format!("{target}.lora_A.weight"),
                Tensor::ones((1, in_dim), DType::F32, &device).unwrap(),
            );
            tensors.insert(
                format!("{target}.lora_B.weight"),
                Tensor::ones((32, 1), DType::F32, &device).unwrap(),
            );
        }
        safetensors::serialize_to_file(tensors.into_iter().collect::<Vec<_>>(), None, &adapter)
            .unwrap();

        let nvfp4_host = |out_dim: usize, in_dim: usize| {
            let w: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| ((i % 17) as f32 - 8.0) / 11.0)
                .collect();
            let w = Tensor::from_vec(w, (out_dim, in_dim), &device).unwrap();
            let lin = Nvfp4Linear::from_dense(&w, None, &device, ActPrecision::W4A16).unwrap();
            AdaptLinear::from_nvfp4(lin)
        };
        let mut good = nvfp4_host(32, 64);
        let mut bad = nvfp4_host(32, 64);
        let error = install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(adapter, 1.0, AdapterKind::Lora)],
            &device,
            |visitor| {
                visitor("layers.0.good", &mut good)?;
                visitor("layers.0.bad", &mut bad)
            },
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("NVFP4 base") && error.contains("layers.0.bad"),
            "the refusal must name the NVFP4 base and the offending key: {error}"
        );
        assert!(
            !bad.is_adapted(),
            "nothing may be attached to the mis-matched host"
        );
    }

    #[test]
    fn installs_on_a_packed_base_and_rejects_declared_kind_mismatch() {
        let temp = tempfile::tempdir().unwrap();
        let adapter = temp.path().join("packed.safetensors");
        write_lora(&adapter, "proj", 64, 2);
        let device = Device::Cpu;
        let codes = Tensor::zeros((2, 8), DType::U32, &device).unwrap();
        let scales = Tensor::ones((2, 1), DType::F32, &device).unwrap();
        let biases = Tensor::zeros((2, 1), DType::F32, &device).unwrap();
        let packed =
            super::super::QLinear::from_packed(&codes, &scales, &biases, None, &device).unwrap();
        let mut linear = AdaptLinear::from_packed(packed, 64, 2);
        let report = install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(adapter.clone(), 1.0, AdapterKind::Lora)],
            &device,
            |visitor| visitor("proj", &mut linear),
        )
        .unwrap();
        assert_eq!(report.applied, 1);
        assert!(linear.is_adapted());

        let mut dense = AdaptLinear::from_dense(
            Linear::new(Tensor::zeros((2, 64), DType::F32, &device).unwrap(), None),
            64,
            2,
        );
        let err = install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(adapter, 1.0, AdapterKind::Lokr)],
            &device,
            |visitor| visitor("proj", &mut dense),
        )
        .unwrap_err();
        assert!(err.to_string().contains("declared LoKr"));

        let mut dense = AdaptLinear::from_dense(
            Linear::new(Tensor::zeros((2, 64), DType::F32, &device).unwrap(), None),
            64,
            2,
        );
        let routed = AdapterSpec::new(
            temp.path().join("packed.safetensors"),
            1.0,
            AdapterKind::Lora,
        )
        .with_moe_expert(gen_core::MoeExpert::High);
        let err = install_dotted_adapters("fixture", &[routed], &device, |visitor| {
            visitor("proj", &mut dense)
        })
        .unwrap_err();
        assert!(err.to_string().contains("single denoiser"));
    }

    #[test]
    fn kohya_flattened_target_resolves_to_the_dotted_visitor_path() {
        let temp = tempfile::tempdir().unwrap();
        let adapter = temp.path().join("kohya.safetensors");
        write_lora(&adapter, "lora_unet_layers_0_proj", 2, 2);
        let device = Device::Cpu;
        let mut linear = AdaptLinear::from_dense(
            Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
            2,
            2,
        );
        let report = install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(adapter, 1.0, AdapterKind::Lora)],
            &device,
            |visitor| visitor("layers.0.proj", &mut linear),
        )
        .unwrap();
        assert_eq!(report.applied, 1);
    }

    #[test]
    fn flux2_bfl_fused_qkv_fans_out_to_split_host_projections() {
        let temp = tempfile::tempdir().unwrap();
        let adapter = temp.path().join("flux2-bfl-qkv.safetensors");
        let device = Device::Cpu;
        let mut tensors = HashMap::new();
        tensors.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.lora_down.weight".to_string(),
            Tensor::ones((1, 2), DType::F32, &device).unwrap(),
        );
        tensors.insert(
            "lora_unet_double_blocks_0_img_attn_qkv.lora_up.weight".to_string(),
            Tensor::arange(0f32, 6f32, &device)
                .unwrap()
                .reshape((6, 1))
                .unwrap(),
        );
        candle_core::safetensors::save(&tensors, &adapter).unwrap();
        let specs = [AdapterSpec::new(adapter, 1.0, AdapterKind::Lora)];
        let make = || {
            AdaptLinear::from_dense(
                Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
                2,
                2,
            )
        };
        let (mut q, mut k, mut v) = (make(), make(), make());
        let report = install_dotted_adapters("flux2", &specs, &device, |visitor| {
            visitor("transformer_blocks.0.attn.to_q", &mut q)?;
            visitor("transformer_blocks.0.attn.to_k", &mut k)?;
            visitor("transformer_blocks.0.attn.to_v", &mut v)
        })
        .unwrap();
        assert_eq!(report.applied, 3);
        assert!(q.is_adapted() && k.is_adapted() && v.is_adapted());
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn flux1_and_flux2_bfl_fused_qkv_lokr_fan_out_structurally() {
        let temp = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        let w1 = Tensor::from_vec(vec![1.0f32, 2.0, 3.0], (3, 1), &device).unwrap();
        let w2 = Tensor::eye(2, DType::F32, &device).unwrap();
        for (family, target) in [
            ("flux", "lora_unet_double_blocks_0_img_attn_qkv"),
            ("flux2", "double_blocks.0.img_attn.qkv"),
        ] {
            let adapter = temp
                .path()
                .join(format!("{family}-bfl-qkv-lokr.safetensors"));
            write_lokr(&adapter, target, w1.clone(), w2.clone(), "1");
            let specs = [AdapterSpec::new(adapter, 1.0, AdapterKind::Lokr)];
            let make = || {
                AdaptLinear::from_dense(
                    Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
                    2,
                    2,
                )
            };
            let (mut q, mut k, mut v) = (make(), make(), make());
            let report = install_dotted_adapters(family, &specs, &device, |visitor| {
                visitor("transformer_blocks.0.attn.to_q", &mut q)?;
                visitor("transformer_blocks.0.attn.to_k", &mut k)?;
                visitor("transformer_blocks.0.attn.to_v", &mut v)
            })
            .unwrap();
            assert_eq!(
                report.applied, 3,
                "{family} fused LoKr must fan out to q/k/v"
            );
            let x = Tensor::ones((1, 2), DType::F32, &device).unwrap();
            let outputs = [
                q.forward(&x).unwrap(),
                k.forward(&x).unwrap(),
                v.forward(&x).unwrap(),
            ];
            for (index, output) in outputs.iter().enumerate() {
                let values = output.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                let want = (index + 1) as f32;
                assert!(values.iter().all(|value| (*value - want).abs() < 1e-6));
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED quant::adapters::tests::flux1_and_flux2_bfl_fused_qkv_lokr_fan_out_structurally");
    }

    #[test]
    fn lokr_rejects_non_finite_metadata_and_user_scale() {
        let temp = tempfile::tempdir().unwrap();
        let device = Device::Cpu;
        let w1 = Tensor::ones((1, 1), DType::F32, &device).unwrap();
        let w2 = Tensor::ones((2, 2), DType::F32, &device).unwrap();
        let bad_meta = temp.path().join("bad-meta.safetensors");
        write_lokr(&bad_meta, "proj", w1.clone(), w2.clone(), "inf");
        let make = || {
            AdaptLinear::from_dense(
                Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
                2,
                2,
            )
        };
        let mut linear = make();
        let error = install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(bad_meta, 1.0, AdapterKind::Lokr)],
            &device,
            |visitor| visitor("proj", &mut linear),
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("invalid metadata scale") && message.contains("alpha must be finite")
        );

        let valid = temp.path().join("valid.safetensors");
        write_lokr(&valid, "proj", w1, w2, "1");
        let mut linear = make();
        let error = install_dotted_adapters(
            "fixture",
            &[AdapterSpec::new(valid, f32::INFINITY, AdapterKind::Lokr)],
            &device,
            |visitor| visitor("proj", &mut linear),
        )
        .unwrap_err();
        assert!(error.to_string().contains("scale must be finite"));
    }

    #[test]
    fn policy_enforces_merge_only_refusal_and_records_residual_switch_on_wan_native_alias() {
        use gen_core::{AdapterInstallPolicy, CanonicalAdapterRouting, InstallPolicySwitch};
        let temp = tempfile::tempdir().unwrap();
        let adapter = temp.path().join("wan-native.safetensors");
        write_lora(&adapter, "diffusion_model.blocks.0.self_attn.q", 2, 2);

        let phased = AdapterSpec::new(adapter.clone(), 1.0, AdapterKind::Lora)
            .with_pass_scales(vec![1.0, 0.5]);
        let device = Device::Cpu;
        let make = || {
            AdaptLinear::from_dense(
                Linear::new(Tensor::zeros((2, 2), DType::F32, &device).unwrap(), None),
                2,
                2,
            )
        };

        // 1. Merge-only surface structurally refuses runtime pass_scales (DEC-13).
        let merge_only = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge)
            .with_routing(CanonicalAdapterRouting::new(
                "wan-merge-only",
                "transformer",
                families::wan_diffusers_alias_table(),
                false,
            ));
        let mut q = make();
        let err = install_dotted_adapters_with_policy(
            &merge_only,
            "wan2_2_ti2v_5b",
            "wan",
            std::slice::from_ref(&phased),
            false,
            &device,
            |visitor| visitor("blocks.0.attn1.to_q", &mut q),
        )
        .unwrap_err();
        assert!(matches!(err, CandleError::Unsupported(_)), "got {err:?}");
        assert!(!q.is_adapted());

        // 2. Residual-capable surface switches to ForwardResidual and records switch in plan.
        let switchable = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::FusedMerge)
            .with_routing(CanonicalAdapterRouting::new(
                "wan-switchable",
                "transformer",
                families::wan_diffusers_alias_table(),
                true,
            ));
        let mut q2 = make();
        let (plan, report) = install_dotted_adapters_with_policy(
            &switchable,
            "wan2_2_ti2v_5b",
            "wan",
            std::slice::from_ref(&phased),
            false,
            &device,
            |visitor| visitor("blocks.0.attn1.to_q", &mut q2),
        )
        .unwrap();
        assert_eq!(plan.declared_policy, AdapterInstallPolicy::FusedMerge);
        assert_eq!(plan.effective_policy, AdapterInstallPolicy::ForwardResidual);
        assert_eq!(
            plan.policy_switch,
            InstallPolicySwitch::SwitchedToResidualForRuntimeScales
        );
        assert_eq!(report.applied, 1);
        assert!(q2.is_adapted());
    }

    #[test]
    fn dora_is_refused_on_packed_base_and_executes_ordered_fold_on_dense_base() {
        use gen_core::{AdapterInstallPolicy, CanonicalAdapterRouting};

        let temp = tempfile::tempdir().unwrap();
        let device = Device::Cpu;

        let dora_path = temp.path().join("dora.safetensors");
        let dora_tensors = HashMap::from([
            (
                "blocks.0.attn1.to_q.lora_down.weight".to_string(),
                Tensor::from_vec(vec![0.5f32, -0.25], (1, 2), &device).unwrap(),
            ),
            (
                "blocks.0.attn1.to_q.lora_up.weight".to_string(),
                Tensor::from_vec(vec![0.5f32, 0.75], (2, 1), &device).unwrap(),
            ),
            (
                "blocks.0.attn1.to_q.lora_magnitude_vector".to_string(),
                Tensor::from_vec(vec![3.0f32, 5.0], 2, &device).unwrap(),
            ),
        ]);
        candle_core::safetensors::save(&dora_tensors, &dora_path).unwrap();

        let lora_path = temp.path().join("lora.safetensors");
        let lora_tensors = HashMap::from([
            (
                "blocks.0.attn1.to_q.lora_down.weight".to_string(),
                Tensor::from_vec(vec![1.0f32, -0.5], (1, 2), &device).unwrap(),
            ),
            (
                "blocks.0.attn1.to_q.lora_up.weight".to_string(),
                Tensor::from_vec(vec![2.0f32, -1.0], (2, 1), &device).unwrap(),
            ),
        ]);
        candle_core::safetensors::save(&lora_tensors, &lora_path).unwrap();

        let surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
            .with_routing(CanonicalAdapterRouting::new(
                "wan-test",
                "transformer",
                families::wan_diffusers_alias_table(),
                true,
            ));

        // 1. Non-dense / external base MUST refuse DoRA structurally (never silently drop magnitude vector!).
        let mut non_dense = AdaptLinear::for_external_base(2, 2, DType::F32, &device).unwrap();
        let err = install_dotted_adapters_with_policy(
            &surface,
            "wan",
            "wan",
            &[AdapterSpec::new(dora_path.clone(), 1.0, AdapterKind::Lora)],
            false,
            &device,
            |visitor| visitor("blocks.0.attn1.to_q", &mut non_dense),
        )
        .unwrap_err();
        assert!(
            matches!(err, CandleError::Unsupported(_)),
            "DoRA on non-dense/packed base must be refused as Unsupported, got {err:?}"
        );
        assert!(!non_dense.is_adapted());

        // 2. Dense AdaptLinear base executes [LoRA, DoRA] vs [DoRA, LoRA] strictly in step order!
        let make_dense = || {
            AdaptLinear::from_dense(
                Linear::new(
                    Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &device).unwrap(),
                    None,
                ),
                2,
                2,
            )
        };
        let s_lora = AdapterSpec::new(lora_path, 1.0, AdapterKind::Lora);
        let s_dora = AdapterSpec::new(dora_path, 1.0, AdapterKind::Lora);

        let mut lin_ld = make_dense();
        let (plan_ld, rep_ld) = install_dotted_adapters_with_policy(
            &surface,
            "wan",
            "wan",
            &[s_lora.clone(), s_dora.clone()],
            false,
            &device,
            |visitor| visitor("blocks.0.attn1.to_q", &mut lin_ld),
        )
        .unwrap();
        assert_eq!(rep_ld.applied, 2);
        assert!(plan_ld.ordered_fold.requires_strict_order);

        let mut lin_dl = make_dense();
        let (_plan_dl, rep_dl) = install_dotted_adapters_with_policy(
            &surface,
            "wan",
            "wan",
            &[s_dora, s_lora],
            false,
            &device,
            |visitor| visitor("blocks.0.attn1.to_q", &mut lin_dl),
        )
        .unwrap();
        assert_eq!(rep_dl.applied, 2);

        let w_ld = lin_ld
            .dense_base()
            .unwrap()
            .weight()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let w_dl = lin_dl
            .dense_base()
            .unwrap()
            .weight()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let diff = w_ld
            .iter()
            .zip(w_dl.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff > 0.25,
            "ordered [LoRA, DoRA] vs [DoRA, LoRA] on dense AdaptLinear must diverge, diff={diff}"
        );
    }

    #[test]
    fn dotted_residual_honors_comfyui_minimax_h3_alpha_divisor_half_swap_and_moe_order() {
        use gen_core::{AdapterInstallPolicy, CanonicalAdapterRouting};

        let temp = tempfile::tempdir().unwrap();
        let device = Device::Cpu;

        // 1. ComfyUI MiniMax-H3 qkv_proj (alpha_divisor=3) + mlp.fc1 (half_swap=true) on residual path.
        let comfy_path = temp.path().join("h3_comfy.safetensors");
        let tensors = HashMap::from([
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight".to_string(),
                Tensor::from_vec(vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0], (3, 2), &device).unwrap(),
            ),
            (
                "diffusion_model.blocks.0.attn.qkv_proj.lora_up.weight".to_string(),
                Tensor::from_vec(
                    vec![
                        2.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                        4.0, 0.0, 0.0, 0.0,
                    ],
                    (6, 3),
                    &device,
                )
                .unwrap(),
            ),
            (
                "diffusion_model.blocks.0.attn.qkv_proj.alpha".to_string(),
                Tensor::from_vec(vec![6.0f32], 1, &device).unwrap(),
            ),
            (
                "diffusion_model.blocks.0.mlp.fc1.lora_down.weight".to_string(),
                Tensor::from_vec(vec![1.0f32, 0.0], (1, 2), &device).unwrap(),
            ),
            (
                "diffusion_model.blocks.0.mlp.fc1.lora_up.weight".to_string(),
                Tensor::from_vec(vec![10.0f32, 20.0, 30.0, 40.0], (4, 1), &device).unwrap(),
            ),
        ]);
        candle_core::safetensors::save(&tensors, &comfy_path).unwrap();

        let h3_surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
            .with_routing(CanonicalAdapterRouting::new(
                "minimax-h3-candle",
                "transformer",
                families::minimax_h3_alias_table(),
                true,
            ));
        let make_zero = |out_f: usize| {
            AdaptLinear::from_dense(
                Linear::new(
                    Tensor::zeros((out_f, 2), DType::F32, &device).unwrap(),
                    None,
                ),
                2,
                out_f,
            )
        };
        let (mut q, mut k, mut v, mut fc1) =
            (make_zero(2), make_zero(2), make_zero(2), make_zero(4));
        let (_plan, rep) = install_dotted_adapters_with_policy(
            &h3_surface,
            "minimax_h3",
            "minimax_h3",
            &[AdapterSpec::new(comfy_path, 1.0, AdapterKind::Lora)],
            false,
            &device,
            |visitor| {
                visitor("transformer_blocks.0.attn.to_q", &mut q)?;
                visitor("transformer_blocks.0.attn.to_k", &mut k)?;
                visitor("transformer_blocks.0.attn.to_v", &mut v)?;
                visitor("transformer_blocks.0.ff.net.0.proj", &mut fc1)
            },
        )
        .unwrap();
        assert_eq!(rep.applied, 4);

        let x = Tensor::from_vec(vec![1.0f32, 1.0], (1, 2), &device).unwrap();
        let y_q = q
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let y_k = k
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let y_v = v
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let y_fc1 = fc1
            .forward(&x)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        // q: (6/3 / 1) * [2,0]*1 = [4, 0]
        assert_eq!(y_q, vec![4.0, 0.0]);
        // k: (6/3 / 1) * [3,0]*1 = [6, 0]
        assert_eq!(y_k, vec![6.0, 0.0]);
        // v: (6/3 / 1) * [4,0]*(1+1) = [16, 0]
        assert_eq!(y_v, vec![16.0, 0.0]);
        // fc1 half-swapped: [30, 40, 10, 20] * 1
        assert_eq!(y_fc1, vec![30.0, 40.0, 10.0, 20.0]);

        // 2. ExpertAdapterOrder::SharedFirst is respected for non-commutative [High DoRA, Shared LoRA].
        let high_dora = temp.path().join("high_dora.safetensors");
        candle_core::safetensors::save(
            &HashMap::from([
                (
                    "blocks.0.attn1.to_q.lora_down.weight".to_string(),
                    Tensor::from_vec(vec![0.5f32, -0.25], (1, 2), &device).unwrap(),
                ),
                (
                    "blocks.0.attn1.to_q.lora_up.weight".to_string(),
                    Tensor::from_vec(vec![0.5f32, 0.75], (2, 1), &device).unwrap(),
                ),
                (
                    "blocks.0.attn1.to_q.lora_magnitude_vector".to_string(),
                    Tensor::from_vec(vec![3.0f32, 5.0], 2, &device).unwrap(),
                ),
            ]),
            &high_dora,
        )
        .unwrap();
        let shared_lora = temp.path().join("shared_lora.safetensors");
        candle_core::safetensors::save(
            &HashMap::from([
                (
                    "blocks.0.attn1.to_q.lora_down.weight".to_string(),
                    Tensor::from_vec(vec![1.0f32, -0.5], (1, 2), &device).unwrap(),
                ),
                (
                    "blocks.0.attn1.to_q.lora_up.weight".to_string(),
                    Tensor::from_vec(vec![2.0f32, -1.0], (2, 1), &device).unwrap(),
                ),
            ]),
            &shared_lora,
        )
        .unwrap();
        let wan_surface = AdapterSurface::lora_and_lokr(AdapterInstallPolicy::ForwardResidual)
            .with_routing(
                CanonicalAdapterRouting::new(
                    "wan-moe",
                    "transformer",
                    families::wan_diffusers_alias_table(),
                    true,
                )
                .with_expert_order(ExpertAdapterOrder::SharedFirst),
            );
        let specs_moe = [
            AdapterSpec::new(high_dora, 1.0, AdapterKind::Lora).with_moe_expert(MoeExpert::High),
            AdapterSpec::new(shared_lora, 1.0, AdapterKind::Lora),
        ];
        let mut lin_sf = AdaptLinear::from_dense(
            Linear::new(
                Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &device).unwrap(),
                None,
            ),
            2,
            2,
        );
        let (plan_sf, _) = install_dotted_adapters_with_policy_moe(
            &wan_surface,
            "wan2_2_t2v_14b",
            "wan",
            &specs_moe,
            false,
            Some(MoeExpert::High),
            Some(ExpertAdapterOrder::SharedFirst),
            &device,
            |visitor| visitor("blocks.0.attn1.to_q", &mut lin_sf),
        )
        .unwrap();
        assert_eq!(
            plan_sf
                .ordered_fold
                .steps
                .iter()
                .map(|s| s.request_slot)
                .collect::<Vec<_>>(),
            vec![1, 0],
            "SharedFirst must execute shared LoRA (slot 1) before High expert DoRA (slot 0)"
        );
    }
}
