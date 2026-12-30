//! Reproducible serving witness. Both providers and the harness import the
//! same canonical directory; each factor carries a distinct row signature.
//! No random library or learned operation participates in its creation.
use super::*;

/// Exact byte identity of the portable fixture. Native output that differs
/// from this digest requires an explicit, externally approved artifact pin.
pub const DIGEST: &str = "sha256:ad94ffef688b230acece3108f27e45384c89ad8ec0768c52abfb8e3116fd7c21";

pub fn pilot_modules() -> Vec<String> {
    [5, 12, 21, 30, 39, 48, 57, 64]
        .into_iter()
        .flat_map(|i| ["wq", "wo"].map(|stem| format!("layers.{i}.attention.{stem}")))
        .collect()
}

pub fn spec() -> LoraTrainingSpec {
    let mut modules = pilot_modules();
    for (name, target) in targets() {
        if (name.starts_with("layers.0.")
            || name.starts_with("layers.1.")
            || name.starts_with("layers.5."))
            && target.expert.is_none_or(|e| matches!(e, 0 | 1 | 511))
            && !modules.contains(name)
        {
            modules.push(name.clone());
        }
    }
    modules.sort();
    LoraTrainingSpec {
        rank: 2,
        alpha: 4.,
        use_rslora: true,
        target_modules: modules,
        target_parameters: Vec::new(),
        rank_pattern: BTreeMap::from([("layers.5.experts.511.w1".into(), 4)]),
        alpha_pattern: BTreeMap::from([("layers.5.attention.wo".into(), 7.)]),
        init_seed: 0,
    }
}

/// Test data with exactly representable coefficients, keyed by module and
/// factor, then by physical row and column. Values range over [-8,8]/256.
fn factor(module: &str, role: &str, rows: usize, cols: usize) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rows * cols * 4);
    let seed = Sha256::digest(format!("{module}.{role}").as_bytes());
    for r in 0..rows {
        for c in 0..cols {
            let n = (usize::from(seed[r % 32]) + 7 * r + 11 * c + usize::from(seed[c % 32])) % 17;
            bytes.extend_from_slice(&((n as f32 - 8.) / 256.).to_le_bytes());
        }
    }
    bytes
}

pub(super) fn payloads(
    lora: &LoraTrainingSpec,
) -> std::result::Result<Vec<PeftTensorPayload<Projection>>, TrainingContractError> {
    let specs = resolve_targets(lora).map_err(|e| TrainingContractError::PeftExportFailed {
        reason: e.to_string(),
    })?;
    let payloads: Vec<_> = specs
        .into_iter()
        .map(|s| {
            let module = s.projection.module(s.layer);
            PeftTensorPayload {
                layer: s.layer,
                projection: s.projection,
                rank: s.rank,
                dtype: s.dtype,
                in_features: s.in_features,
                out_features: s.out_features,
                lora_a_bytes: factor(&module, "A", s.rank as usize, s.in_features),
                lora_b_bytes: factor(&module, "B", s.out_features, s.rank as usize),
            }
        })
        .collect();
    Ok(payloads)
}

pub fn write(dir: &Path) -> std::result::Result<PeftExportReceipt, TrainingContractError> {
    let lora = spec();
    let payloads = payloads(&lora)?;
    let receipt = write_peft_adapter(dir, &lora, &payloads)?;
    if receipt.adapter_digest != DIGEST {
        return Err(TrainingContractError::PeftExportFailed {
            reason: "Nano serving fixture differs from the frozen adapter".into(),
        });
    }
    Ok(receipt)
}
