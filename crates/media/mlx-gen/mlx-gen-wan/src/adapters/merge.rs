//! Load-time Wan adapters fold into dense weights or attach to the original native projection.

use super::*;
use std::{collections::BTreeSet, path::Path};

/// Header-only price of full logical deltas that a dense-fold Wan loader keeps beside
/// native FP8/ConvRot projections. Plain dense merges add no independently resident tensor.
pub(crate) fn retained_native_adapter_bytes(
    checkpoint: &Path,
    specs: &[AdapterSpec],
    expert: MoeExpert,
) -> Result<u64> {
    if !specs.iter().any(|spec| spec.applies_to_expert(expert)) {
        return Ok(0);
    }
    let targets = crate::memory_strategy::native_adapter_targets(checkpoint)?;
    if targets.elements.is_empty() {
        return Ok(0);
    }
    let table: BTreeMap<_, _> = targets
        .modules
        .iter()
        .map(|path| (path.replace('.', "_"), path.clone()))
        .collect();
    specs
        .iter()
        .filter(|spec| spec.applies_to_expert(expert))
        .try_fold(0_u64, |sum, spec| {
            let bytes = retained_native_file_bytes(&targets.elements, &table, spec)?;
            Ok(sum.saturating_add(bytes))
        })
}

fn retained_native_file_bytes(
    targets: &BTreeMap<String, u64>,
    table: &BTreeMap<String, String>,
    spec: &AdapterSpec,
) -> Result<u64> {
    use mlx_gen::adapters::facts::{dtype_width, native_header_dtype};
    use mlx_gen::gen_core::weightsmeta as wm;

    let headers = wm::safetensors_path_tensor_headers(&spec.path)?;
    let metadata = wm::safetensors_file_metadata(&spec.path)?;
    let peft_lokr = spec.kind == AdapterKind::Lokr
        || wm::is_lokr_network_type(metadata.get("networkType").map(String::as_str));
    let thirdparty_lokr =
        !peft_lokr && wm::keys_contain_lokr(headers.iter().map(|h| h.name.as_str()));
    let thirdparty_loha = !peft_lokr
        && !thirdparty_lokr
        && wm::keys_contain_loha(headers.iter().map(|h| h.name.as_str()));

    if peft_lokr || thirdparty_lokr || thirdparty_loha {
        // The merge constructors reconstruct each raw group separately at F32. Two raw
        // aliases resolving to one native weight therefore retain two distinct deltas.
        let suffixes: &[&str] = if peft_lokr {
            &wm::LOKR_SUFFIXES
        } else if thirdparty_lokr {
            &wm::LOKR_TP_SUFFIXES
        } else {
            &wm::LOHA_TP_SUFFIXES
        };
        let stems: BTreeSet<_> = headers
            .iter()
            .filter_map(|header| wm::split_factor_key(&header.name, suffixes).map(|(stem, _)| stem))
            .collect();
        return Ok(stems.into_iter().fold(0_u64, |sum, raw| {
            let path = if peft_lokr {
                normalize_wan_key(raw)
            } else {
                resolve_wan_thirdparty(raw, table, normalize_wan_key)
            };
            sum.saturating_add(targets.get(&path).copied().unwrap_or(0).saturating_mul(4))
        }));
    }

    // The LoRA merge groups by normalized path, and matmul preserves the promoted factor dtype.
    // Price complete down/up groups targeting native projections; dense and orphan groups add
    // no retained delta. A conflicting alias cannot make the estimate smaller.
    let mut groups: BTreeMap<String, (Option<Dtype>, Option<Dtype>)> = BTreeMap::new();
    for header in &headers {
        let Some((stem, role)) = SUFFIXES
            .iter()
            .find_map(|(suffix, role)| header.name.strip_suffix(suffix).map(|stem| (stem, *role)))
        else {
            continue;
        };
        let path = normalize_wan_key(stem);
        if !targets.contains_key(&path) {
            continue;
        }
        let pair = groups.entry(path).or_default();
        let slot = match role {
            Role::Down => &mut pair.0,
            Role::Up => &mut pair.1,
            Role::Alpha => continue,
        };
        let dtype = native_header_dtype(header.dtype)?;
        *slot = Some(slot.map_or(dtype, |previous| {
            Dtype::from_promoting_types(previous, dtype)
        }));
    }
    Ok(groups.into_iter().fold(0_u64, |sum, (path, (down, up))| {
        let (Some(down), Some(up)) = (down, up) else {
            return sum;
        };
        let dtype = Dtype::from_promoting_types(down, up);
        let width = if dtype.is_inexact() {
            dtype_width(dtype)
        } else {
            4
        };
        sum.saturating_add(targets[&path].saturating_mul(width))
    }))
}

/// Merge one LoRA file's deltas into the weight map `w` at `spec.scale`, accumulating into `report`.
/// Mirrors `apply_lora_to_linear` per module: `ΔW = (B·A)·(alpha/rank·strength)` at the factor dtype,
/// cast to the weight dtype and added — so the no-LoRA forward and the merged forward share one bf16
/// GEMM (no per-step residual). Multiple files accumulate because each reads the (already-merged)
/// weight back from `w`.
pub(super) fn merge_one(
    w: &mut Weights,
    spec: &AdapterSpec,
    normalize: fn(&str) -> String,
    report: &mut WanLoraReport,
) -> Result<()> {
    let prepared = PreparedWanAdapter::load(spec)?;
    let lw = &prepared.weights;
    // Adapter factors are lazy too: read them at load so neither the fold nor the first forward
    // waits on the safetensors reads (sc-24245; the SDXL/LTX adapter loaders' precedent).
    lw.materialize()?;
    match prepared.family {
        WanAdapterFamily::Lokr if prepared.peft_lokr => {
            return merge_one_lokr(w, lw, spec.scale, normalize, report)
        }
        WanAdapterFamily::Lokr => {
            return merge_one_lokr_thirdparty(w, lw, spec.scale, normalize, report)
        }
        WanAdapterFamily::Loha => {
            return merge_one_loha_thirdparty(w, lw, spec.scale, normalize, report)
        }
        WanAdapterFamily::Lora => {}
    }

    // Group factors by normalized module path.
    let groups = group_lora_factors(lw, normalize)?;

    // PEFT/diffusers `save_lora_adapter` files carry no per-target `.alpha` tensor — `lora_alpha`/`r`
    // (+ per-module overrides) live in the `lora_adapter_metadata` header blob (sc-5513). `None` for a
    // file without it (kohya / trainer files ship a `.alpha` tensor), in which case the per-target
    // `.alpha` or the factor rank is used exactly as before.
    let cfg = LoraAdapterMeta::from_metadata(lw.metadata(LORA_ADAPTER_METADATA_KEY));
    for (path, parts) in groups {
        let (Some(down), Some(up)) = (parts.down, parts.up) else {
            // A down/up whose partner targeted a non-LoRA key — skip the orphan, surface the path.
            report.skipped.push(path);
            continue;
        };
        let wkey = format!("{path}.weight");
        if w.peek(&wkey).is_none() {
            report.skipped.push(path);
            continue;
        }
        // Reject degenerate factors BEFORE deriving the scale (F-058, mirroring the additive twin's
        // guard at `install_one_lora_additive`). A non-2-D factor or a 0-size `lora_A` leading dim
        // would make `rank = 0`, so `alpha/rank = 0/0 = NaN` (or `∞`) silently replaces the ENTIRE base
        // weight with NaN via the merge below — every subsequent render is garbage while the load
        // reports success. Fail this one job with a typed error instead (sc-11129).
        if down.shape().len() != 2 || up.shape().len() != 2 {
            return Err(format!(
                "wan LoRA at '{path}' has non-2-D factors (down {:?}, up {:?})",
                down.shape(),
                up.shape()
            )
            .into());
        }
        if down.shape()[0] == 0 {
            return Err(format!("wan LoRA at '{path}' has zero rank").into());
        }
        // lora_A: [rank, in], lora_B: [out, rank]. delta = B·A → [out, in], the weight's shape.
        // Effective scaling: per-target `.alpha` tensor → `alpha_pattern`/`lora_alpha` blob → factor
        // rank (today's default). The denominator honors the blob `r`/`rank_pattern` when given
        // (always `> 0`), else the stored `down` leading dim (which equals it for a well-formed file).
        let (cfg_alpha, cfg_rank) = cfg.as_ref().map_or((None, None), |c| c.effective(&path));
        let rank = cfg_rank.map(|r| r as f64).unwrap_or(down.shape()[0] as f64);
        let alpha = parts.alpha.or(cfg_alpha).map(|a| a as f64).unwrap_or(rank);
        // (alpha/rank)·strength as a single value, matching the reference's Python-float `scale·strength`.
        let eff = (alpha / rank * spec.scale as f64) as f32;
        merge_wan_delta(w, path, |_| Ok(matmul(&up, &down)?), eff, report)?;
    }
    Ok(())
}

/// Merge one LoKr file's deltas into the weight map `w` at `scale` (sc-2393 — net-new; the reference
/// Wan path is LoRA-only). Each module's `[out,in]` delta is reconstructed (f32, `alpha/rank` folded
/// in) from its Kronecker factors via the core `reconstruct_lokr_delta`, scaled by the user strength,
/// and folded into the weight (cast to its dtype) — the same in-place merge as the LoRA path, so the
/// no-adapter forward stays byte-identical and adapters accumulate by reading the merged weight back.
/// A target absent from this checkpoint is surfaced (skipped), never fatal.
pub(super) fn merge_one_lokr(
    w: &mut Weights,
    lw: &Weights,
    scale: f32,
    normalize: fn(&str) -> String,
    report: &mut WanLoraReport,
) -> Result<()> {
    let file = parse_lokr(lw)?;
    for (raw_path, factors) in &file.groups {
        let path = normalize(raw_path);
        merge_wan_delta(
            w,
            path,
            |shape| file.delta(factors, shape, Dtype::Float32),
            scale,
            report,
        )?;
    }
    Ok(())
}

/// Build the `flattened-stem → checkpoint-module-path` table from the expert weight map `w` (every
/// `‹path›.weight` key → `‹path›`), so a third-party LyCORIS file's kohya-flattened key resolves to a
/// Wan module (sc-3671). Dotted third-party keys instead go through [`normalize_wan_key`].
pub(super) fn wan_module_table(w: &Weights) -> BTreeMap<String, String> {
    w.keys()
        .filter_map(|k| k.strip_suffix(".weight"))
        .map(|p| (p.replace('.', "_"), p.to_string()))
        .collect()
}

/// Resolve a third-party LoKr/LoHa raw module key to a Wan checkpoint module path: prefer the
/// flattened-stem table (kohya `lora_unet_…`), else the dotted-path `normalize` (the host's rename
/// map — [`normalize_wan_key`] for native Wan, [`normalize_vace_key`] for the diffusers VACE host —
/// which a dotted diffusers third-party file shares with the peft path).
pub(super) fn resolve_wan_thirdparty(
    raw: &str,
    table: &BTreeMap<String, String>,
    normalize: fn(&str) -> String,
) -> String {
    resolve_lokr_path(raw, table)
        .map(str::to_string)
        .unwrap_or_else(|| normalize(raw))
}

/// Apply one logical delta at the resolved path and retain the mode used for this target.
pub(super) fn merge_wan_delta(
    w: &mut Weights,
    path: String,
    delta_at: impl FnOnce(&[i32]) -> Result<Array>,
    scale: f32,
    report: &mut WanLoraReport,
) -> Result<()> {
    let wkey = format!("{path}.weight");
    if w.peek(&wkey).is_none() {
        report.skipped.push(path);
        return Ok(());
    }
    w.merge_projection_delta(&path, |shape| {
        let delta = delta_at(shape)?;
        Ok(multiply(&delta, &scalar(scale).as_dtype(delta.dtype())?)?)
    })?;
    if !w.native_projection_deltas(&path).is_empty() {
        report.native_residuals += 1;
    }
    report.applied += 1;
    Ok(())
}

/// Merge a third-party LyCORIS **LoKr** file (kohya/lycoris keys, per-module `.alpha`, no
/// `networkType` stamp) into `w` at `scale` (sc-3671). Reconstruction reuses the core
/// `ThirdPartyLokr::delta` (f32, lycoris per-module scale baked in); install is the same in-place
/// weight fold as the peft `merge_one_lokr`.
pub(super) fn merge_one_lokr_thirdparty(
    w: &mut Weights,
    lw: &Weights,
    scale: f32,
    normalize: fn(&str) -> String,
    report: &mut WanLoraReport,
) -> Result<()> {
    let table = wan_module_table(w);
    for (raw, g) in &parse_lokr_thirdparty(lw)? {
        let path = resolve_wan_thirdparty(raw, &table, normalize);
        merge_wan_delta(w, path, |bs| g.delta(bs, Dtype::Float32), scale, report)?;
    }
    Ok(())
}

/// Merge a third-party LyCORIS **LoHa** file into `w` at `scale` (sc-3671). As
/// [`merge_one_lokr_thirdparty`] with the Hadamard reconstruction (`ThirdPartyLoha::delta`).
pub(super) fn merge_one_loha_thirdparty(
    w: &mut Weights,
    lw: &Weights,
    scale: f32,
    normalize: fn(&str) -> String,
    report: &mut WanLoraReport,
) -> Result<()> {
    let table = wan_module_table(w);
    for (raw, g) in &parse_loha_thirdparty(lw)? {
        let path = resolve_wan_thirdparty(raw, &table, normalize);
        merge_wan_delta(w, path, |bs| g.delta(bs, Dtype::Float32), scale, report)?;
    }
    Ok(())
}

/// Merge every adapter in `specs` that targets `expert` into the expert weight map `w` (sc-2683 LoRA /
/// sc-2393 LoKr). Shared
/// specs (`moe_expert == None`) are applied first, then this expert's specific ones (`Some(expert)`),
/// mirroring the reference `(loras)+(loras_high/low)` order so a module hit by both accumulates in
/// the same order. LoRA and LoKr are dispatched per file by metadata / the spec kind; per-key skips
/// are reported, not fatal (the reference warns on skip). Returns the merge report; the caller
/// enforces the "matched nothing across both experts" error.
pub fn merge_wan_adapters(
    w: &mut Weights,
    specs: &[AdapterSpec],
    expert: MoeExpert,
) -> Result<WanLoraReport> {
    merge_adapters_into(w, specs, expert, normalize_wan_key)
}

/// Merge every adapter in `specs` onto the **diffusers-layout** Wan-VACE transformer weight map `w`
/// (sc-3439). The VACE DiT ([`crate::vace::WanVaceTransformer`]) is a single dense model (no MoE), so
/// it takes only **shared** (untagged) specs — `MoeExpert::High` is passed purely so the untagged
/// pass fires; a `moe_expert`-tagged spec is a misconfiguration the caller
/// ([`crate::model_vace`]) rejects before calling here. Identical merge math + format dispatch as
/// [`merge_wan_adapters`] (PEFT/kohya LoRA, peft LoKr, third-party LyCORIS LoKr/LoHa), differing only
/// in the key→module map: `normalize_vace_key` targets the diffusers `attn1/attn2.{to_*}` +
/// `ffn.net.0.proj`/`net.2` + `vace_blocks.*` host instead of the native Wan layout.
pub fn merge_vace_adapters(w: &mut Weights, specs: &[AdapterSpec]) -> Result<WanLoraReport> {
    merge_adapters_into(w, specs, MoeExpert::High, normalize_vace_key)
}

/// Per-expert VACE adapter merge for the **dual-expert (Wan2.2-A14B) VACE-Fun** — the high/low sibling
/// of [`merge_vace_adapters`]. Shared (untagged) specs merge onto this `expert`'s weight map and a spec
/// tagged for the *other* expert is skipped, exactly like [`merge_wan_adapters`]'s `MoeExpert` routing,
/// but on the diffusers-named VACE key surface (`normalize_vace_key`). The caller
/// ([`crate::model_vace`]) merges once per expert (`MoeExpert::High` onto `transformer/`, `Low` onto
/// `transformer_2/`) and enforces the "matched nothing across both experts" error.
pub fn merge_vace_adapters_expert(
    w: &mut Weights,
    specs: &[AdapterSpec],
    expert: MoeExpert,
) -> Result<WanLoraReport> {
    merge_adapters_into(w, specs, expert, normalize_vace_key)
}

/// Shared merge core for both the native Wan ([`merge_wan_adapters`]) and the diffusers VACE
/// ([`merge_vace_adapters`]) hosts — only the `normalize` key→module map differs. Pass 1: shared
/// (untagged) files. Pass 2: this `expert`'s specific files (the reference `(loras)+(loras_*)` order).
pub(super) fn merge_adapters_into(
    w: &mut Weights,
    specs: &[AdapterSpec],
    expert: MoeExpert,
    normalize: fn(&str) -> String,
) -> Result<WanLoraReport> {
    let selected: Vec<(usize, &AdapterSpec)> =
        select_expert_adapters(specs, expert, ExpertAdapterOrder::SharedFirst).collect();
    if !selected.is_empty() {
        let selected_specs: Vec<AdapterSpec> = selected.iter().map(|(_, s)| (*s).clone()).collect();
        let surface = crate::model::route_t2v_14b().structure.adapters;
        let plan = mlx_gen::adapters::loader::enforce_adapter_install_policy_with_moe(
            &surface,
            "wan",
            &selected_specs,
            false,
            Some(expert),
            Some(ExpertAdapterOrder::SharedFirst),
        )?;
        if plan.effective_policy == mlx_gen::gen_core::AdapterInstallPolicy::ForwardResidual {
            return Err(mlx_gen::Error::Unsupported(
                "wan: dense merge_adapters_into cannot execute a ForwardResidual plan (runtime \
                 pass_scales require forward-time residual installation)"
                    .into(),
            ));
        }
    }
    let mut report = WanLoraReport::default();
    for (index, spec) in selected {
        apply_recorded(&mut report, index, |r| merge_one(w, spec, normalize, r))?;
    }
    let mode = match report.native_residuals {
        0 => "dense_fold",
        n if n == report.applied => "native_residual",
        _ => "dense_fold_and_native_residual",
    };
    record_execution_adapters(specs, &report, expert, mode);
    Ok(report)
}
