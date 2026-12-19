//! Header-derived upper bounds for the shared dense ordered adapter fold. The actual loader's
//! canonical router and resolved output slices select the same source groups here.
use super::*;
use mlx_gen::gen_core::adapter_routing::{
    AdapterFactorRole, AdapterInstallPlan, AdapterResolution, AdapterWeightKind,
    CanonicalAdapterRouter, CanonicalAdapterSurface, ResolvedAdapterTarget,
};
use mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader;
use serde_json::json;

struct Group<'a> {
    targets: Vec<ResolvedAdapterTarget>,
    roles: BTreeMap<String, Vec<&'a SafetensorsTensorHeader>>,
}

fn role_name(role: AdapterFactorRole) -> &'static str {
    match role {
        AdapterFactorRole::Down => "down",
        AdapterFactorRole::Up => "up",
        AdapterFactorRole::Alpha => "alpha",
        AdapterFactorRole::DoraMagnitude => "magnitude",
        AdapterFactorRole::BoraBlock => "bora_block",
        AdapterFactorRole::BoraA => "bora_a",
        AdapterFactorRole::BoraB => "bora_b",
        AdapterFactorRole::BoraScale => "bora_scale",
        AdapterFactorRole::LokrFactor(name) | AdapterFactorRole::LohaFactor(name) => name,
        AdapterFactorRole::DiffWeight => "diff",
        AdapterFactorRole::DiffBias => "diff_b",
    }
}

fn selected_rows(fact: &TensorFacts, target: &ResolvedAdapterTarget) -> Result<TensorFacts> {
    let mut fact = fact.clone();
    if let Some(slice) = &target.up_slice {
        let rows = usize::try_from(
            *fact
                .shape
                .first()
                .ok_or_else(|| Error::Msg("ordered adapter row slice of scalar".into()))?,
        )
        .map_err(|_| Error::Msg("ordered adapter row count invalid".into()))?;
        let (_, count) = slice
            .resolve_bounds(rows)
            .map_err(|e| Error::Msg(e.to_string()))?
            .ok_or_else(|| Error::Msg("ordered adapter row slice unresolved".into()))?;
        fact.shape[0] = i32::try_from(count)
            .map_err(|_| Error::Msg("ordered adapter row count exceeds i32".into()))?;
    }
    Ok(fact)
}

fn f32_fact(shape: &[i32]) -> TensorFacts {
    output_fact(shape.to_vec(), Dtype::Float32)
}

fn cast_f32(buffers: &mut Vec<TensorFacts>, fact: &TensorFacts) {
    if fact.dtype != Dtype::Float32 {
        buffers.push(f32_fact(&fact.shape));
    }
}

fn repeat_output(buffers: &mut Vec<TensorFacts>, shape: &[i32], count: usize) {
    buffers.extend((0..count).map(|_| f32_fact(shape)));
}

/// Reconstruct the source geometry for BoRA before rotating: the two GEGLU halves
/// are destinations, not independent blocks. Check the same gap-free row partition
/// as the actual shared loader.
fn fused_shape(
    targets: &[ResolvedAdapterTarget],
    table: &BTreeMap<String, HeaderTarget>,
) -> Result<Vec<i32>> {
    let mut rows = 0usize;
    let mut columns = None;
    let mut dtype = None;
    let mut ranges = Vec::new();
    for target in targets {
        let value = table
            .get(&target.canonical_module)
            .ok_or_else(|| Error::Msg("ordered adapter destination missing".into()))?;
        if !value.linear || value.source_packed_bits.is_some() || value.shape.len() != 2 {
            return Err(Error::Msg(
                "ordered BoRA requires a dense linear destination".into(),
            ));
        }
        if dtype
            .replace(value.weight_dtype)
            .is_some_and(|old| old != value.weight_dtype)
        {
            return Err(Error::Msg("ordered BoRA destination dtypes differ".into()));
        }
        if columns
            .replace(value.shape[1])
            .is_some_and(|old| old != value.shape[1])
        {
            return Err(Error::Msg("ordered BoRA destination columns differ".into()));
        }
        rows = rows
            .checked_add(
                usize::try_from(value.shape[0])
                    .map_err(|_| Error::Msg("invalid BoRA rows".into()))?,
            )
            .ok_or_else(|| Error::Msg("BoRA source rows overflow".into()))?;
    }
    for target in targets {
        let count = table[&target.canonical_module].shape[0] as usize;
        let (start, len) = match &target.up_slice {
            Some(slice) => slice
                .resolve_bounds(rows)
                .map_err(|e| Error::Msg(e.to_string()))?
                .ok_or_else(|| Error::Msg("ordered BoRA unresolved row slice".into()))?,
            None if targets.len() == 1 => (0, rows),
            None => return Err(Error::Msg("ordered BoRA missing fused row slice".into())),
        };
        if len != count {
            return Err(Error::Msg(
                "ordered BoRA slice and destination rows differ".into(),
            ));
        }
        ranges.push((start, len));
    }
    ranges.sort_unstable();
    let mut next = 0usize;
    for (start, len) in ranges {
        if start != next {
            return Err(Error::Msg(
                "ordered BoRA row slices overlap or leave a gap".into(),
            ));
        }
        next += len;
    }
    if next != rows {
        return Err(Error::Msg(
            "ordered BoRA row slices do not cover source".into(),
        ));
    }
    Ok(vec![
        i32::try_from(rows).map_err(|_| Error::Msg("BoRA rows exceed i32".into()))?,
        columns.ok_or_else(|| Error::Msg("no BoRA destinations".into()))?,
    ])
}

fn matrix_product(
    work: &mut Vec<AdapterWork>,
    batch: i32,
    rows: i32,
    columns: i32,
    inner: i32,
) -> Result<()> {
    let dims = [batch, rows, columns, inner].map(|dim| {
        u64::try_from(dim)
            .map_err(|_| Error::Msg("invalid ordered adapter matrix dimension".into()))
    });
    let [batch, rows, columns, inner] = dims;
    work.push(AdapterWork::OrderedMatmul {
        batch: batch?,
        rows: rows?,
        columns: columns?,
        inner: inner?,
    });
    Ok(())
}

fn bora_graph(
    factors: &HeaderFactors<'_>,
    base: &TensorFacts,
    scale: f32,
    buffers: &mut Vec<TensorFacts>,
    work: &mut Vec<AdapterWork>,
) -> Result<()> {
    let [out, input] = base.shape.as_slice() else {
        return Err(Error::Msg("BoRA base is not a matrix".into()));
    };
    let blocks = factors
        .get("bora_block")
        .copied()
        .map(header_tensor_fact)
        .transpose()?;
    if let Some(blocks) = blocks {
        let (n, k) = match blocks.shape.as_slice() {
            [r, c] if r == c && r == out => (1, *r),
            [n, r, c] if r == c && *n > 0 && *r > 0 && n.checked_mul(*r) == Some(*out) => (*n, *r),
            _ => {
                return Err(Error::Msg(
                    "BoRA blocks do not partition the source rows".into(),
                ))
            }
        };
        if scale != 0.0 {
            cast_f32(buffers, base);
            cast_f32(buffers, &blocks);
            // Eye, scaled eye, scaled blocks, their sum and the batched product.
            repeat_output(buffers, &[1, k, k], 2);
            repeat_output(buffers, &[n, k, k], 2);
            matrix_product(work, n, k, *input, k)?;
            repeat_output(buffers, &[], 2);
        }
    } else {
        let a = header_tensor_fact(required_factor(factors, "bora_a")?)?;
        let b = header_tensor_fact(required_factor(factors, "bora_b")?)?;
        let (n, rank, k) = match (a.shape.as_slice(), b.shape.as_slice()) {
            ([r, k], [bk, br]) if r == br && k == bk && *r > 0 && *k > 0 => (1, *r, *k),
            ([n, r, k], [bn, bk, br])
                if n == bn && r == br && k == bk && *n > 0 && *r > 0 && *k > 0 =>
            {
                (*n, *r, *k)
            }
            _ => {
                return Err(Error::Msg(
                    "BoRA low-rank factors have incompatible shapes".into(),
                ))
            }
        };
        if n.checked_mul(k) != Some(*out) {
            return Err(Error::Msg(
                "BoRA low-rank factors do not partition the source rows".into(),
            ));
        }
        if scale != 0.0 {
            for fact in [base, &a, &b] {
                cast_f32(buffers, fact);
            }
            // A@W, B@(A@W), scaled delta and W+delta; no quadratic rotation is materialized.
            matrix_product(work, n, rank, *input, k)?;
            matrix_product(work, n, k, *input, rank)?;
            repeat_output(buffers, &[*out, *input], 2);
            repeat_output(buffers, &[], 1);
        }
    }
    if scale != 0.0 && base.dtype != Dtype::Float32 {
        buffers.push(base.clone());
    }
    Ok(())
}

fn lora_graph(
    factors: &HeaderFactors<'_>,
    base: &TensorFacts,
    target: &ResolvedAdapterTarget,
    scale: f32,
    buffers: &mut Vec<TensorFacts>,
    work: &mut Vec<AdapterWork>,
) -> Result<()> {
    let mut down = header_tensor_fact(required_factor(factors, "down")?)?;
    let raw_up = header_tensor_fact(required_factor(factors, "up")?)?;
    let mut up = selected_rows(&raw_up, target)?;
    let magnitude = factors
        .get("magnitude")
        .map(|header| header_tensor_fact(header))
        .transpose()?
        .map(|m| selected_rows(&m, target))
        .transpose()?;
    if target.up_slice.is_some() {
        buffers.push(up.clone());
        if let Some(m) = magnitude.as_ref() {
            buffers.push(m.clone());
        }
    }
    if down.shape.first().is_none_or(|rank| *rank <= 0) {
        return Err(Error::Msg("ordered LoRA rank must be positive".into()));
    }
    // A pointwise shortcut is a Linear in SDXL. The shared loader reshapes both factors and
    // executes the normal ordered FP32 matrix fold rather than the convolution merge graph.
    if base.shape.len() == 2
        && magnitude.is_none()
        && down.shape.len() == 4
        && up.shape.len() == 4
        && down.shape[2..] == [1, 1]
        && up.shape[2..] == [1, 1]
    {
        down.shape.truncate(2);
        up.shape.truncate(2);
    }
    if down.shape.len() == 4 && up.shape.len() == 4 && magnitude.is_none() {
        if down.shape[0] != up.shape[1] || shape_elements(&up.shape[2..])? != 1 {
            return Err(Error::Msg("ordered conv LoRA factor mismatch".into()));
        }
        for factor in [&down, &up] {
            cast_f32(buffers, factor);
        }
        // Native conv_lora_delta produces NCHW, then casts/transposes for OHWI storage.
        let product = vec![up.shape[0], down.shape[1], down.shape[2], down.shape[3]];
        let flattened = down.shape[1..]
            .iter()
            .try_fold(1i32, |n, dim| n.checked_mul(*dim))
            .ok_or_else(|| Error::Msg("ordered convolution factor overflow".into()))?;
        matrix_product(work, 1, up.shape[0], flattened, down.shape[0])?;
        repeat_output(buffers, &product, 1);
        if up.dtype != Dtype::Float32 {
            buffers.push(output_fact(product.clone(), up.dtype));
            buffers.push(f32_fact(&product));
        }
        if shape_elements(&product)? != base.elements() {
            return Err(Error::Msg("ordered conv LoRA target shape mismatch".into()));
        }
        buffers.push(base.clone());
        buffers.push(base.clone());
        repeat_output(buffers, &[], 1);
        return Ok(());
    }
    let output = matmul_shape(&up.shape, &down.shape)?;
    if output != base.shape {
        return Err(Error::Msg(
            "ordered LoRA factors do not match dense target".into(),
        ));
    }
    if scale != 0.0 {
        for factor in [&down, &up, base] {
            cast_f32(buffers, factor);
        }
        if base.shape.len() != 2 || down.shape.len() != 2 || up.shape.len() != 2 {
            return Err(Error::Msg(
                "ordered linear LoRA requires matrix operands".into(),
            ));
        }
        matrix_product(work, 1, up.shape[0], down.shape[1], down.shape[0])?;
    }
    if let Some(m) = magnitude {
        if m.elements() != base.shape[0] as u64 {
            return Err(Error::Msg(
                "DoRA magnitude does not match output rows".into(),
            ));
        }
        if scale == 0.0 {
            return Ok(());
        }
        cast_f32(buffers, &m);
        // B@A, intrinsic scale, W', squared W', row sum, sqrt, epsilon, magnitude/denom,
        // normalized W', then interpolation of the complete update when strength != 1.
        repeat_output(buffers, &output, 3);
        repeat_output(buffers, &[base.shape[0], 1], 4);
        repeat_output(buffers, &output, 1);
        repeat_output(buffers, &[], 2);
        if scale != 1.0 {
            repeat_output(buffers, &output, 3);
            repeat_output(buffers, &[], 1);
        }
    } else if scale != 0.0 {
        // B@A, multiply by effective strength, W+delta.
        repeat_output(buffers, &output, 2);
        repeat_output(buffers, &[], 1);
    }
    if scale != 0.0 && base.dtype != Dtype::Float32 {
        buffers.push(base.clone());
    }
    Ok(())
}

fn factor_products(
    factors: &HeaderFactors<'_>,
    full: &str,
    a: &str,
    b: &str,
    tucker: Option<&str>,
    buffers: &mut Vec<TensorFacts>,
    work: &mut Vec<AdapterWork>,
) -> Result<()> {
    if factors.contains_key(full) {
        return Ok(());
    }
    let a = header_shape(required_factor(factors, a)?)?;
    let b = header_shape(required_factor(factors, b)?)?;
    if let Some(t) = tucker.and_then(|key| factors.get(key)) {
        let t = header_shape(t)?;
        tucker_shape(&t, &a, &b)?;
        let [i, j, h, w] = t.as_slice() else {
            return Err(Error::Msg("ordered Tucker core shape".into()));
        };
        let i = (*i).max(a[0]);
        let j = (*j).max(b[0]);
        let p = a[1];
        let r = b[1];
        let hw = h
            .checked_mul(*w)
            .ok_or_else(|| Error::Msg("ordered Tucker spatial overflow".into()))?;
        let mul = |x: i32, y: i32| {
            x.checked_mul(y)
                .ok_or_else(|| Error::Msg("ordered Tucker contraction overflow".into()))
        };
        // Same three candidate contraction orders as the shared/native Tucker ledger.
        repeat_output(buffers, &[i, j, hw], 3);
        repeat_output(buffers, &[i, p], 2);
        repeat_output(buffers, &[j, r], 2);
        repeat_output(buffers, &[j, hw, p], 1);
        repeat_output(buffers, &[i, hw, r], 1);
        repeat_output(buffers, &[i, p, j, r], 2);
        repeat_output(buffers, &[p, r, hw], 1);
        matrix_product(work, 1, mul(j, hw)?, p, i)?;
        matrix_product(work, 1, mul(p, hw)?, r, j)?;
        matrix_product(work, 1, mul(i, hw)?, r, j)?;
        matrix_product(work, 1, mul(r, hw)?, p, i)?;
        matrix_product(work, 1, mul(p, r)?, hw, mul(i, j)?)?;
    } else if a.len() == 2 && b.len() == 2 {
        matrix_product(work, 1, a[0], b[1], a[1])?;
    }
    Ok(())
}

fn additive_graph(
    kind: AdapterWeightKind,
    factors: &HeaderFactors<'_>,
    base: &TensorFacts,
    target: &ResolvedAdapterTarget,
    buffers: &mut Vec<TensorFacts>,
    work: &mut Vec<AdapterWork>,
) -> Result<()> {
    for fact in header_factor_work(factors)?.values() {
        cast_f32(buffers, fact);
    }
    let mut preparation = Vec::new();
    let output = match kind {
        AdapterWeightKind::Lokr => {
            factor_products(
                factors,
                "lokr_w1",
                "lokr_w1_a",
                "lokr_w1_b",
                None,
                buffers,
                work,
            )?;
            factor_products(
                factors,
                "lokr_w2",
                "lokr_w2_a",
                "lokr_w2_b",
                Some("lokr_t2"),
                buffers,
                work,
            )?;
            let (one, two) = prepared_kron(factors, &mut preparation)?;
            let mut left = one;
            left.resize(left.len().max(two.len()), 1);
            let rank = left.len();
            let mut right = vec![1; rank - two.len()];
            right.extend(two);
            left.into_iter()
                .zip(right)
                .map(|(a, b)| {
                    a.checked_mul(b)
                        .ok_or_else(|| Error::Msg("ordered LoKr output overflow".into()))
                })
                .collect::<Result<Vec<_>>>()?
        }
        AdapterWeightKind::Loha => {
            let tucker = factors.contains_key("hada_t1") && factors.contains_key("hada_t2");
            factor_products(
                factors,
                "hada_w1",
                "hada_w1_a",
                "hada_w1_b",
                tucker.then_some("hada_t1"),
                buffers,
                work,
            )?;
            factor_products(
                factors,
                "hada_w2",
                "hada_w2_a",
                "hada_w2_b",
                tucker.then_some("hada_t2"),
                buffers,
                work,
            )?;
            let a = prepared_factor(
                factors,
                "hada_w1",
                "hada_w1_a",
                "hada_w1_b",
                tucker.then_some("hada_t1"),
                &mut preparation,
            )?;
            let b = prepared_factor(
                factors,
                "hada_w2",
                "hada_w2_a",
                "hada_w2_b",
                tucker.then_some("hada_t2"),
                &mut preparation,
            )?;
            broadcast_shape(&a.shape, &b.shape)?
        }
        _ => return Err(Error::Msg("unexpected ordered additive kind".into())),
    };
    for work in preparation {
        if let AdapterWork::Preparation(facts) = work {
            for fact in facts {
                buffers.push(f32_fact(&fact.shape));
            }
        }
    }
    repeat_output(buffers, &output, 2); // reconstruct/scale in f32
    let selected = selected_rows(&f32_fact(&output), target)?;
    if selected.elements() != base.elements() {
        return Err(Error::Msg(
            "ordered LoKr/LoHa delta does not fit target".into(),
        ));
    }
    buffers.push(f32_fact(&base.shape)); // sliced/reshaped delta
    cast_f32(buffers, base);
    repeat_output(buffers, &base.shape, 2); // apply configured strength and add
    if base.dtype != Dtype::Float32 {
        buffers.push(base.clone());
    }
    repeat_output(buffers, &[], 2);
    Ok(())
}

fn record_group(
    group: &Group<'_>,
    kind: AdapterWeightKind,
    scale: f32,
    targets: &mut BTreeMap<String, HeaderTarget>,
    work: &mut Vec<AdapterWork>,
) -> Result<usize> {
    let mut bases = Vec::new();
    for route in &group.targets {
        let base = targets
            .get(&route.canonical_module)
            .ok_or_else(|| Error::Msg("ordered adapter target missing".into()))?;
        if base.source_packed_bits.is_some() {
            return Err(Error::Msg(
                "ordered dense adapter cannot fold onto packed base".into(),
            ));
        }
        bases.push(target_weight_fact(base));
    }
    let shape = if kind == AdapterWeightKind::Bora {
        fused_shape(&group.targets, targets)?
    } else {
        bases[0].shape.clone()
    };
    let base = output_fact(shape, bases[0].dtype);
    let roles: Vec<_> = group.roles.iter().collect();
    let mut picks = vec![0; roles.len()];
    let mut complete = false;
    let mut first_error = None;
    loop {
        let factors: HeaderFactors<'_> = roles
            .iter()
            .zip(&picks)
            .map(|((role, headers), index)| ((*role).clone(), headers[*index]))
            .collect();
        let mut buffers = Vec::new();
        let mut products = Vec::new();
        if group.targets.len() > 1 {
            buffers.push(base.clone());
        } // concatenate complete source before rotation
        let priced = match kind {
            AdapterWeightKind::Bora => {
                bora_graph(&factors, &base, scale, &mut buffers, &mut products)
            }
            AdapterWeightKind::Lora | AdapterWeightKind::Dora => lora_graph(
                &factors,
                &base,
                &group.targets[0],
                scale,
                &mut buffers,
                &mut products,
            ),
            AdapterWeightKind::Lokr | AdapterWeightKind::Loha => additive_graph(
                kind,
                &factors,
                &base,
                &group.targets[0],
                &mut buffers,
                &mut products,
            ),
            AdapterWeightKind::DiffPatch => {
                unreachable!("diff patches use their own weight/bias channels")
            }
        };
        // Lazy folds keep operands from earlier modules/files alive. The union of the
        // possible role choices also covers native unordered winners and refusal prefixes.
        work.extend(products);
        work.push(AdapterWork::Preparation(buffers));
        match priced {
            Ok(()) => complete = true,
            Err(error) => {
                first_error.get_or_insert(error);
            }
        }
        let mut advance = false;
        for index in (0..picks.len()).rev() {
            picks[index] += 1;
            if picks[index] < roles[index].1.len() {
                advance = true;
                break;
            }
            picks[index] = 0;
        }
        if !advance {
            break;
        }
    }
    if !complete {
        return Err(first_error.unwrap_or_else(|| {
            Error::Msg("ordered adapter has no compatible factor selection".into())
        }));
    }
    for (route, base) in group.targets.iter().zip(bases) {
        let target = targets
            .get_mut(&route.canonical_module)
            .expect("selected ordered target");
        let parents = vec![base.clone()];
        let unread = if target.unread {
            mlx_gen::ios_quantum::allocated_bytes(base.bytes())
        } else {
            0
        };
        let storage = if target.linear {
            AdapterInstallStorage::DenseLinear
        } else {
            AdapterInstallStorage::DenseConv
        };
        let mut install =
            AdapterInstallWork::from_facts(storage, unread, parents).at(&route.canonical_module);
        install.installed = vec![base];
        target.unread = false;
        work.push(AdapterWork::GuardAttempt(install.clone()));
        work.push(AdapterWork::Install(install));
    }
    Ok(group.targets.len())
}

fn header_diff_bias(
    path: &str,
    rows: i32,
    headers: &[SafetensorsTensorHeader],
) -> Result<Option<TensorFacts>> {
    // Source aliases match the actual U-Net constructor (linear1/2 are halves of the
    // fused GEGLU projection's bias, and linear3 comes from net.2).
    let source = if let Some(prefix) = path
        .strip_suffix(".ff.linear1")
        .or_else(|| path.strip_suffix(".ff.linear2"))
    {
        format!("{prefix}.ff.net.0.proj")
    } else if let Some(prefix) = path.strip_suffix(".ff.linear3") {
        format!("{prefix}.ff.net.2")
    } else {
        path.to_owned()
    };
    let bias_name = format!("{source}.bias");
    let bias_base = headers
        .iter()
        .find(|h| h.name == bias_name)
        .map(|h| crate::quant::loaded_header_dtype(headers, h))
        .transpose()?
        .map(|dtype| output_fact(vec![rows], dtype));
    Ok(bias_base)
}

fn record_diff(
    group: &Group<'_>,
    scale: f32,
    bias_base: Option<TensorFacts>,
    targets: &mut BTreeMap<String, HeaderTarget>,
    work: &mut Vec<AdapterWork>,
) -> Result<usize> {
    let path = &group.targets[0].canonical_module;
    let Some(target) = targets.get_mut(path) else {
        return Ok(0);
    };
    if !target.linear {
        return Ok(0);
    }
    let base = target_weight_fact(target);
    let weight = group.roles.get("diff");
    let bias = group.roles.get("diff_b");
    let mut matched = 0;
    if let Some(candidates) = weight {
        let mut valid = false;
        for candidate in candidates {
            let delta = header_tensor_fact(candidate)?;
            if delta.shape != base.shape || target.source_packed_bits.is_some() {
                continue;
            }
            valid = true;
            if scale != 0.0 {
                let mut buffers = Vec::new();
                cast_f32(&mut buffers, &delta);
                repeat_output(&mut buffers, &delta.shape, 1);
                repeat_output(&mut buffers, &[], 1);
                if base.dtype != Dtype::Float32 {
                    buffers.push(base.clone());
                }
                work.push(AdapterWork::Preparation(buffers));
                let unread = if target.unread {
                    mlx_gen::ios_quantum::allocated_bytes(base.bytes())
                } else {
                    0
                };
                let mut install = AdapterInstallWork::from_facts(
                    AdapterInstallStorage::DenseLinear,
                    unread,
                    vec![base.clone()],
                )
                .at(path);
                install.installed = vec![base.clone()];
                work.push(AdapterWork::GuardAttempt(install.clone()));
                work.push(AdapterWork::Install(install));
                target.unread = false;
            }
        }
        if !valid {
            return Ok(0);
        }
        matched += 1;
    }
    if let (Some(candidates), Some(base)) = (bias, bias_base) {
        let mut valid = false;
        for candidate in candidates {
            let delta = header_tensor_fact(candidate)?;
            if delta.shape != base.shape {
                continue;
            }
            valid = true;
            if scale != 0.0 {
                let mut buffers = Vec::new();
                cast_f32(&mut buffers, &delta);
                repeat_output(&mut buffers, &delta.shape, 1);
                repeat_output(&mut buffers, &[], 1);
                buffers.extend([base.clone(), base.clone(), base.clone()]);
                work.push(AdapterWork::Preparation(buffers));
            }
        }
        matched += usize::from(valid);
    }
    Ok(matched)
}

type OrderedGroups<'a> = BTreeMap<(Vec<String>, String), Group<'a>>;
type DiffGroups<'a> = BTreeMap<String, Group<'a>>;

fn group_file<'a>(
    headers: &'a [SafetensorsTensorHeader],
    kind: AdapterWeightKind,
    router: &CanonicalAdapterRouter,
    paths: &std::collections::BTreeSet<String>,
    targets: &BTreeMap<String, HeaderTarget>,
    work: &mut Vec<AdapterWork>,
    unmatched: &mut bool,
) -> Result<(OrderedGroups<'a>, DiffGroups<'a>)> {
    let mut groups = BTreeMap::<(Vec<String>, String), Group<'_>>::new();
    let mut diff = BTreeMap::<String, Group<'_>>::new();
    for header in headers {
        // The shared diff-patch loader reopens the file and resolves plain dotted stems.
        if let Some((stem, role)) = header
            .name
            .strip_suffix(".diff_b")
            .map(|s| (s, "diff_b"))
            .or_else(|| header.name.strip_suffix(".diff").map(|s| (s, "diff")))
        {
            if matches!(kind, AdapterWeightKind::DiffPatch | AdapterWeightKind::Lora) {
                let stem = mlx_gen::adapters::loader::strip_common_lora_prefix(stem);
                if paths.contains(stem) && targets.contains_key(stem) {
                    let route = ResolvedAdapterTarget::direct(stem);
                    diff.entry(stem.to_owned())
                        .or_insert_with(|| Group {
                            targets: vec![route],
                            roles: BTreeMap::new(),
                        })
                        .roles
                        .entry(role.into())
                        .or_default()
                        .push(header);
                }
            }
            continue;
        }
        let Some((role, resolution)) = router.resolve_key(&header.name) else {
            continue;
        };
        if kind == AdapterWeightKind::DiffPatch
            || (kind == AdapterWeightKind::Lora
                && !matches!(
                    role,
                    AdapterFactorRole::Down | AdapterFactorRole::Up | AdapterFactorRole::Alpha
                ))
            || (kind == AdapterWeightKind::Lokr
                && !matches!(
                    role,
                    AdapterFactorRole::LokrFactor(_) | AdapterFactorRole::Alpha
                ))
            || (kind == AdapterWeightKind::Loha
                && !matches!(
                    role,
                    AdapterFactorRole::LohaFactor(_) | AdapterFactorRole::Alpha
                ))
        {
            continue;
        }
        let role = role_name(role);
        if matches!(role, "alpha" | "bora_scale") {
            let fact = header_tensor_fact(header)?;
            work.push(AdapterWork::AlphaRead {
                key: header.name.clone(),
                scratch: if fact.dtype == Dtype::Float32 {
                    0
                } else {
                    mlx_gen::ios_quantum::allocated_bytes(fact.elements().saturating_mul(4))
                },
            });
        }
        let resolved = match resolution {
            AdapterResolution::Matched(value) => value,
            AdapterResolution::Foreign => continue,
            AdapterResolution::Unmatched => {
                *unmatched = true;
                continue;
            }
        };
        let groups_for_key = if kind == AdapterWeightKind::Bora
            && resolved.iter().any(|target| target.up_slice.is_some())
        {
            vec![resolved]
        } else {
            resolved.into_iter().map(|target| vec![target]).collect()
        };
        for destinations in groups_for_key {
            let names = destinations
                .iter()
                .map(|target| target.canonical_module.clone())
                .collect();
            let raw = if matches!(kind, AdapterWeightKind::Lokr | AdapterWeightKind::Loha) {
                mlx_gen::gen_core::adapter_routing::split_adapter_key(&header.name)
                    .map_or(String::new(), |(stem, _)| stem.to_owned())
            } else {
                String::new()
            };
            groups
                .entry((names, raw))
                .or_insert_with(|| Group {
                    targets: destinations,
                    roles: BTreeMap::new(),
                })
                .roles
                .entry(role.to_owned())
                .or_default()
                .push(header);
        }
    }
    Ok((groups, diff))
}

/// Price the very same source groups the header exporter accounts for, using the live model's
/// selected base geometry. Each runtime quantum covers that group's reconstruction, source reads,
/// and final evaluation. The whole-file ledger retains these upper bounds for admission.
pub(super) fn runtime_fold_prices(
    host: &mut SdxlOrderedHost<'_>,
    path: &std::path::Path,
    kind: AdapterWeightKind,
    scale: f32,
    router: &CanonicalAdapterRouter,
) -> Result<BTreeMap<(String, bool), u64>> {
    let headers = mlx_gen::ios_pricing::inventory::HeaderInventory::read_raw(path)?;
    let paths = host.paths.clone();
    let mut targets = BTreeMap::new();
    let mut biases = BTreeMap::new();
    for path in &paths {
        let segs: Vec<_> = path.split('.').collect();
        let (fact, linear, unread) = if let Some(linear) = host.adaptable_mut(&segs) {
            let Some((weight, bias)) = linear.dense_weight() else {
                continue;
            };
            if let Some(bias) = bias {
                biases.insert(path.clone(), TensorFacts::of(bias));
            }
            (TensorFacts::of(weight), true, unread(weight) != 0)
        } else if let Some(conv) = host.adaptable_conv_mut(&segs) {
            (
                TensorFacts::of(conv.weight()),
                false,
                unread(conv.weight()) != 0,
            )
        } else {
            continue;
        };
        let mut shape = fact.shape;
        if !linear {
            shape = vec![shape[0], shape[3], shape[1], shape[2]];
        }
        targets.insert(
            path.clone(),
            HeaderTarget {
                shape,
                linear,
                source_packed_bits: None,
                weight_dtype: fact.dtype,
                scales_dtype: None,
                affine_biases_dtype: None,
                unread,
                packing: serde_json::Value::Null,
            },
        );
    }
    let (groups, diff) = group_file(
        &headers,
        kind,
        router,
        &paths,
        &targets,
        &mut Vec::new(),
        &mut false,
    )?;
    let mut prices = BTreeMap::<(String, bool), u64>::new();
    for (diff_patch, group) in groups
        .into_values()
        .map(|group| (false, group))
        .chain(diff.into_values().map(|group| (true, group)))
    {
        if !group
            .targets
            .iter()
            .all(|target| targets.contains_key(&target.canonical_module))
        {
            continue;
        }
        if kind == AdapterWeightKind::Lora
            && !diff_patch
            && !(group.roles.contains_key("down") && group.roles.contains_key("up"))
        {
            continue;
        }
        let path = group.targets[0].canonical_module.clone();
        let mut work = vec![AdapterWork::Selected(InstallKind::OrderedDense)];
        // File payload was checked before loading; count all of this group's possible raw parents
        // while the runtime fold can still read its lazy source arrays.
        work.insert(
            0,
            AdapterWork::FileMaterialized(
                group
                    .roles
                    .values()
                    .flatten()
                    .map(|header| Ok((header.name.clone(), header_tensor_fact(header)?)))
                    .collect::<Result<_>>()?,
            ),
        );
        if diff_patch {
            record_diff(
                &group,
                scale,
                biases.get(&path).cloned(),
                &mut targets,
                &mut work,
            )?;
        } else {
            record_group(&group, kind, scale, &mut targets, &mut work)?;
        }
        let ledger = crate::quantum_pricing::AdapterLoadLedger::from_work_checked(&work, 0)?;
        let scratch = ledger
            .quanta
            .iter()
            .map(|q| q.resident.saturating_add(q.scratch))
            .max()
            .unwrap_or(0)
            .max(ledger.retained_upper());
        for target in group.targets {
            let price = prices
                .entry((target.canonical_module, diff_patch))
                .or_default();
            *price = price.saturating_add(scratch);
        }
    }
    Ok(prices)
}

pub(super) fn visit(
    spec: &mlx_gen::gen_core::LoadSpec,
    unet_headers: &[SafetensorsTensorHeader],
    config: &crate::config::UNetConfig,
    mut surface: mlx_gen::gen_core::AdapterSurface,
    plan: AdapterInstallPlan,
    mut visit: impl FnMut(AdapterOutcome<'_>) -> Result<()>,
) -> Result<()> {
    let coverage = configured_lora_coverage();
    let (vendored, complete, convs) =
        crate::unet::adapter_target_paths_from_headers(config, unet_headers);
    let paths = match coverage {
        LoraCoverage::Vendored => vendored,
        LoraCoverage::Complete => complete.into_iter().chain(convs).collect(),
    };
    let paths = ordered_host_paths(&mut surface, paths)?;
    let routing = surface.routing.as_ref().expect("ordered SDXL routing");
    let router = CanonicalAdapterRouter::new(
        CanonicalAdapterSurface::from_module_paths(
            "sdxl",
            routing.target_component.as_str(),
            paths.iter().cloned(),
            false,
        ),
        routing.alias_table.clone(),
        false,
    );
    let (mut targets, _, _) = header_targets(unet_headers, config, spec)?;
    let mut work = Vec::new();
    let mut semantic = Vec::new();
    let mut matched = 0usize;
    let mut unmatched = false;
    let result = (|| -> Result<()> {
        for step in plan.ordered_fold.steps {
            let adapter = &spec.adapters[step.request_slot];
            let headers =
                mlx_gen::ios_pricing::inventory::HeaderInventory::read_raw(&adapter.path)?;
            work.push(AdapterWork::FileMaterialized(
                headers
                    .iter()
                    .map(|h| Ok((h.name.clone(), header_tensor_fact(h)?)))
                    .collect::<Result<_>>()?,
            ));
            work.push(AdapterWork::Selected(InstallKind::OrderedDense));
            let (groups, diff) = group_file(
                &headers,
                step.weight_kind,
                &router,
                &paths,
                &targets,
                &mut work,
                &mut unmatched,
            )?;
            let mut installed = Vec::new();
            for (_, group) in groups {
                if step.weight_kind == AdapterWeightKind::DiffPatch {
                    continue;
                }
                if step.weight_kind == AdapterWeightKind::Lora
                    && !(group.roles.contains_key("down") && group.roles.contains_key("up"))
                {
                    continue;
                }
                matched += record_group(
                    &group,
                    step.weight_kind,
                    step.scale,
                    &mut targets,
                    &mut work,
                )?;
                installed.extend(group.targets.iter().map(|target| json!({"target":target.canonical_module,"kind":format!("{:?}",step.weight_kind)})));
            }
            if step.weight_kind == AdapterWeightKind::DiffPatch
                || (step.weight_kind == AdapterWeightKind::Lora
                    && mlx_gen::adapters::loader::has_diff_patch_key_names(
                        headers.iter().map(|h| h.name.as_str()),
                    ))
            {
                work.push(AdapterWork::FileMaterialized(
                    headers
                        .iter()
                        .map(|h| Ok((h.name.clone(), header_tensor_fact(h)?)))
                        .collect::<Result<_>>()?,
                ));
                work.push(AdapterWork::Selected(InstallKind::OrderedDense));
                for (_, group) in diff {
                    let path = &group.targets[0].canonical_module;
                    let bias = header_diff_bias(path, targets[path].shape[0], unet_headers)?;
                    matched += record_diff(&group, step.scale, bias, &mut targets, &mut work)?;
                }
            }
            let layouts = headers.iter().map(|header| json!({"key":header.name,"shape":header.shape,"dtype":format!("{:?}",header.dtype)})).collect::<Vec<_>>();
            semantic.push(json!({"kind":format!("{:?}",step.weight_kind),"read_layouts":layouts,"metadata":mlx_gen::gen_core::weightsmeta::safetensors_file_metadata(&adapter.path).map_err(|error| Error::Msg(error.to_string()))?,"ordered_installs":installed}));
            work.push(AdapterWork::FileScopeEnd);
        }
        Ok(())
    })();
    let refusal = result.err().map(|error| error.to_string()).or_else(|| {
        if unmatched {
            Some("sdxl: ordered adapter target did not match a module".into())
        } else {
            (matched == 0).then(|| "sdxl: no ordered adapter target modules matched".into())
        }
    });
    let target_facts: BTreeMap<_,_> = targets.iter().map(|(name,target)| (name,json!({"shape":target.shape,"weight_dtype":format!("{:?}",target.weight_dtype),"kind":if target.linear {"linear"}else{"conv"}}))).collect();
    visit(AdapterOutcome {
        work: &work,
        refusal,
        facts: json!({"coverage":format!("{coverage:?}"),"targets":target_facts,"adapters":semantic,"outcome_authority":"ordered_source_geometry_upper"}),
    })
}
