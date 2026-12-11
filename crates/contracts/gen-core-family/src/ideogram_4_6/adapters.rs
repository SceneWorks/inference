//! Ideogram 4.6 Dev's split Diffusers LoRA interchange. A converted 4.0 adapter
//! can have identical tensor names and shapes; admission also requires a base identity.
use super::MODEL_ID;
use gen_core::license::components::IDEOGRAM_4_6_DEV;
use gen_core::weightsmeta::{self, SafetensorsTensorHeader};
use gen_core::{Error, Result};
use serde::Deserialize;
use std::{collections::BTreeMap, ops::Range, path::Path};

pub const FAMILY: &str = "ideogram-4-6-dev";
pub const HUB_BASE: &str = "ideogram-ai/Ideogram-4.6-dev";
pub const LAYERS: usize = 34;
pub const HIDDEN: usize = 4608;
pub const DEFAULT_LEAVES: [&str; 7] = [
    "attention.to_q",
    "attention.to_k",
    "attention.to_v",
    "attention.to_out.0",
    "feed_forward.w1",
    "feed_forward.w2",
    "feed_forward.w3",
];

fn invalid(message: impl std::fmt::Display) -> Error {
    Error::Unsupported(format!("{FAMILY} LoRA: {message}"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Target {
    /// Native 4.6 host path. The file prepends `transformer.` to this name.
    pub path: String,
    pub input: usize,
    pub output: usize,
}

impl Target {
    /// Host stem in the alternate fused checkpoint layout. On a shared QKV weight the
    /// three independent residuals use `fused_qkv_rows`; only the output projection is renamed.
    pub fn fused_host_path(&self) -> std::borrow::Cow<'_, str> {
        if let Some((prefix, leaf)) = self.path.rsplit_once(".attention.") {
            match leaf {
                "to_q" | "to_k" | "to_v" => return format!("{prefix}.attention.qkv").into(),
                "to_out.0" => return format!("{prefix}.attention.o").into(),
                _ => {}
            }
        }
        self.path.as_str().into()
    }

    /// A fused-base implementation must apply each split residual (including its own A and
    /// scale) to just this output span of the fused QKV projection. Keep its split PEFT key
    /// when saving. Joining three B matrices against one shared A changes the learned function.
    pub fn fused_qkv_rows(&self) -> Option<Range<usize>> {
        let (_, leaf) = self.path.rsplit_once(".attention.")?;
        let index = ["to_q", "to_k", "to_v"].iter().position(|&v| v == leaf)?;
        Some(index * HIDDEN..(index + 1) * HIDDEN)
    }
}

/// All linear transformer modules, including the optional AdaLN and input/output projections.
/// Embeddings, normalization, VAE, and Qwen text weights are outside this surface.
fn surface() -> Vec<Target> {
    let mut paths = Vec::new();
    let mut add = |path, output, input| {
        paths.push(Target {
            path,
            input,
            output,
        })
    };
    for layer in 0..LAYERS {
        for leaf in DEFAULT_LEAVES.into_iter().chain(["adaln_modulation"]) {
            let (out, input) = match leaf {
                "feed_forward.w1" | "feed_forward.w3" => (12288, HIDDEN),
                "feed_forward.w2" => (HIDDEN, 12288),
                "adaln_modulation" => (18432, 512),
                _ => (HIDDEN, HIDDEN),
            };
            add(format!("layers.{layer}.{leaf}"), out, input);
        }
    }
    for (path, out, input) in [
        ("adaln_proj", 512, HIDDEN),
        ("input_proj", HIDDEN, 128),
        ("llm_cond_proj", HIDDEN, 53248),
        ("ref_latent_proj", HIDDEN, 512),
        ("t_embedding.mlp_in", HIDDEN, HIDDEN),
        ("t_embedding.mlp_out", HIDDEN, HIDDEN),
        ("final_layer.adaln_modulation", HIDDEN, 512),
        ("final_layer.linear", 128, HIDDEN),
    ] {
        add(path.to_owned(), out, input);
    }
    paths
}

/// Pinned Diffusers uses PEFT's list of exact names or dot-delimited suffixes.
pub fn resolve_targets(requested: &[String]) -> Result<Vec<Target>> {
    let paths = surface();
    let filters: Vec<_> = if requested.is_empty() {
        DEFAULT_LEAVES.to_vec()
    } else {
        requested.iter().map(String::as_str).collect()
    };
    let mut selected = vec![false; paths.len()];
    for filter in filters {
        let suffix = format!(".{filter}");
        let mut matched = false;
        for (target, select) in paths.iter().zip(&mut selected) {
            if target.path == filter || target.path.ends_with(&suffix) {
                *select = true;
                matched = true;
            }
        }
        if !matched {
            return Err(invalid(format!(
                "unknown transformer training target {filter:?}"
            )));
        }
    }
    Ok(paths
        .into_iter()
        .zip(selected)
        .filter_map(|(p, on)| on.then_some(p))
        .collect())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainingMode {
    Captioned,
    Edit,
}

impl TrainingMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Captioned => "captioned",
            Self::Edit => "edit",
        }
    }
}

/// Extra file metadata passed to the provider's PEFT saver for uniform-rank learned factors.
pub fn export_metadata(
    mode: TrainingMode,
    rank: u32,
    alpha: f32,
    targets: &[Target],
) -> Result<BTreeMap<String, String>> {
    if targets.is_empty() || rank == 0 || !alpha.is_finite() {
        return Err(invalid("export needs positive rank and finite alpha"));
    }
    let known: BTreeMap<_, _> = surface()
        .into_iter()
        .map(|target| (target.path.clone(), target))
        .collect();
    let mut seen = std::collections::BTreeSet::new();
    for target in targets {
        if known.get(&target.path) != Some(target) || !seen.insert(&target.path) {
            return Err(invalid(format!(
                "unknown, mismatched, or repeated export target {}",
                target.path
            )));
        }
    }
    let config = serde_json::json!({
        "transformer.peft_type": "LORA", "transformer.r": rank, "transformer.lora_alpha": alpha,
        "transformer.rank_pattern": {}, "transformer.alpha_pattern": {},
        "transformer.use_rslora": false, "transformer.use_dora": false,
        "transformer.base_model_name_or_path": null, "transformer.bias": "none",
        "transformer.lora_dropout": 0.0, "transformer.init_lora_weights": "gaussian",
        "transformer.target_modules": targets.iter().map(|t| &t.path).collect::<Vec<_>>()
    });
    Ok([
        ("family", FAMILY.to_owned()),
        ("baseModel", MODEL_ID.to_owned()),
        ("trainingMode", mode.as_str().to_owned()),
        ("format", "pt".to_owned()),
        ("license", IDEOGRAM_4_6_DEV.declared.to_owned()),
        ("modelspec.license", IDEOGRAM_4_6_DEV.declared.to_owned()),
        (
            "licenseNotice",
            IDEOGRAM_4_6_DEV.attribution.unwrap_or_default().to_owned(),
        ),
        ("networkType", "lora".to_owned()),
        ("rank", rank.to_string()),
        ("alpha", alpha.to_string()),
        (weightsmeta::LORA_ADAPTER_METADATA_KEY, config.to_string()),
    ]
    .into_iter()
    .map(|(key, value)| (key.into(), value))
    .collect())
}

/// Save exactly the A and B factors of each requested projection. The pinned Diffusers
/// loader requires every tensor name to contain "lora", so alpha belongs in the metadata.
/// The callback supplies a single FP32 little-endian tensor in row-major order, keyed by
/// its native projection and factor; it can offload/release that tensor before the next.
/// A failed checkpoint leaves the previous destination intact.
pub fn save_adapter(
    path: &Path,
    mode: TrainingMode,
    rank: u32,
    alpha: f32,
    targets: &[Target],
    mut read: impl FnMut(&str, Factor) -> Result<(Vec<usize>, Vec<u8>)>,
) -> Result<()> {
    use gen_core::safetensors_stream::{PlannedTensor, SafetensorsStreamWriter};
    let meta = export_metadata(mode, rank, alpha, targets)?;
    let mut planned = Vec::with_capacity(2 * targets.len());
    let mut sources = BTreeMap::new();
    for t in targets {
        for (factor, shape) in [
            (Factor::A, [rank as usize, t.input]),
            (Factor::B, [t.output, rank as usize]),
        ] {
            let name = format!("transformer.{}.{}.weight", t.path, factor.key());
            sources.insert(name.clone(), (t, factor, shape));
            planned.push(PlannedTensor {
                name,
                dtype: "F32".to_owned(),
                shape: shape.to_vec(),
            });
        }
    }
    let directory = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temp = tempfile::NamedTempFile::new_in(directory)?;
    let mut writer =
        SafetensorsStreamWriter::from_empty_file(temp.as_file().try_clone()?, planned, &meta)?;
    for (name, (target, factor, expected)) in sources {
        let (shape, bytes) = read(&target.path, factor)?;
        if shape != expected {
            return Err(invalid(format!(
                "{name}: expected {expected:?}, got {shape:?}"
            )));
        }
        writer.write(&name, &bytes)?;
    }
    writer.finish()?;
    temp.persist(path).map_err(|e| e.error)?;
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Factor {
    A,
    B,
}
impl Factor {
    pub fn key(self) -> &'static str {
        match self {
            Self::A => "lora_A",
            Self::B => "lora_B",
        }
    }
}

// PEFT evaluates each pattern dictionary independently, in insertion order. Serializing
// through serde_json::Value would sort its keys and could change overlapping overrides.
#[derive(Debug, Default)]
struct Patterns(Vec<(regex::Regex, f32)>);

impl<'de> Deserialize<'de> for Patterns {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct Visitor;
        impl<'de> serde::de::Visitor<'de> for Visitor {
            type Value = Patterns;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("PEFT pattern dictionary")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> std::result::Result<Patterns, A::Error> {
                let mut result = Vec::new();
                while let Some((pattern, value)) = map.next_entry::<String, f32>()? {
                    // PEFT get_pattern_key uses re.match(r"(.*\.)?(<pattern>)$", key).
                    let re = regex::Regex::new(&format!(r"^(.*\.)?({pattern})$"))
                        .map_err(serde::de::Error::custom)?;
                    if !value.is_finite() {
                        return Err(serde::de::Error::custom("nonfinite PEFT override"));
                    }
                    result.push((re, value));
                }
                Ok(Patterns(result))
            }
        }
        d.deserialize_map(Visitor)
    }
}

impl Patterns {
    fn get(&self, path: &str) -> Option<f32> {
        self.0
            .iter()
            .find(|(re, _)| re.is_match(path))
            .map(|(_, v)| *v)
    }
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct Peft {
    #[serde(alias = "transformer.r")]
    r: Option<u32>,
    #[serde(alias = "transformer.lora_alpha")]
    lora_alpha: Option<f32>,
    #[serde(alias = "transformer.rank_pattern")]
    rank_pattern: Patterns,
    #[serde(alias = "transformer.alpha_pattern")]
    alpha_pattern: Patterns,
    #[serde(alias = "transformer.peft_type")]
    peft_type: Option<String>,
    #[serde(alias = "transformer.base_model_name_or_path")]
    base_model_name_or_path: Option<String>,
    #[serde(alias = "transformer.use_rslora")]
    use_rslora: bool,
    #[serde(alias = "transformer.use_dora")]
    use_dora: bool,
    #[serde(alias = "transformer.fan_in_fan_out")]
    fan_in_fan_out: bool,
    #[serde(alias = "transformer.lora_bias")]
    lora_bias: bool,
    #[serde(alias = "transformer.bias")]
    bias: Option<String>,
    #[serde(flatten)]
    extra: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug)]
pub struct Projection {
    pub target: Target,
    pub rank: usize,
    /// Exact scale of B(A(x)). Multiply by the user's strength once at install.
    pub scale: f32,
}

/// Admit the metadata and validated tensor headers belonging to the same open adapter.
/// A trusted base is an independently recorded base assignment, never the currently selected
/// generator. The scalar callback reads only the optional per-target alpha from that same file.
pub fn inspect<'a>(
    meta: &BTreeMap<String, String>,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorHeader>,
    trusted_base: Option<&str>,
    mut read_alpha: impl FnMut(&str) -> Result<f32>,
) -> Result<Vec<Projection>> {
    let config: Peft = match meta.get(weightsmeta::LORA_ADAPTER_METADATA_KEY) {
        Some(blob) => serde_json::from_str(blob)
            .map_err(|e| invalid(format!("invalid PEFT metadata: {e}")))?,
        None => Peft::default(),
    };
    if meta
        .get("trainingMode")
        .is_some_and(|mode| !matches!(mode.as_str(), "captioned" | "edit"))
    {
        return Err(invalid("unknown declared training mode"));
    }
    let mut identified = false;
    for value in [
        meta.get("family").map(String::as_str),
        meta.get("baseModel").map(String::as_str),
        meta.get("ss_base_model_version").map(String::as_str),
        config.base_model_name_or_path.as_deref(),
        trusted_base,
    ]
    .into_iter()
    .flatten()
    {
        if ![FAMILY, MODEL_ID, HUB_BASE].contains(&value) {
            return Err(invalid(format!("conflicting base declaration {value:?}")));
        }
        identified = true;
    }
    if !identified {
        return Err(invalid(
            "ambiguous 4.0/4.6 target layout; supply a trusted base assignment",
        ));
    }
    if let Some(key) = config
        .extra
        .keys()
        .find(|k| k.contains('.') && !k.starts_with("transformer."))
    {
        return Err(invalid(format!("unexpected PEFT component field {key:?}")));
    }
    if config.use_dora
        || config.fan_in_fan_out
        || config.lora_bias
        || config.bias.as_deref().is_some_and(|value| value != "none")
        || [
            config.peft_type.as_deref(),
            meta.get("networkType").map(String::as_str),
        ]
        .into_iter()
        .flatten()
        .any(|kind| !kind.eq_ignore_ascii_case("lora"))
    {
        return Err(invalid("expected additive linear LoRA factors"));
    }
    let parse_meta = |key| {
        meta.get(key)
            .map(|s| {
                s.parse::<f32>()
                    .map_err(|_| invalid(format!("invalid {key}: {s}")))
            })
            .transpose()
    };
    let global_alpha = agree("global alpha", config.lora_alpha, parse_meta("alpha")?)?;
    let global_rank = agree(
        "global rank",
        config.r.map(|r| r as f32),
        parse_meta("rank")?,
    )?;
    let mut groups: BTreeMap<&str, [Option<&SafetensorsTensorHeader>; 3]> = BTreeMap::new();
    for h in headers {
        if !h.is_float() {
            return Err(invalid(format!("non-floating factor {}", h.name)));
        }
        // Native writers may omit the Diffusers component prefix.
        let key = h.name.strip_prefix("transformer.").unwrap_or(&h.name);
        let (stem, role) = [".lora_A.weight", ".lora_B.weight", ".alpha"]
            .iter()
            .enumerate()
            .find_map(|(i, suffix)| key.strip_suffix(suffix).map(|stem| (stem, i)))
            .ok_or_else(|| invalid(format!("unknown tensor {}", h.name)))?;
        if groups.entry(stem).or_default()[role].replace(h).is_some() {
            return Err(invalid(format!("duplicate factor {}", h.name)));
        }
    }
    if groups.is_empty() {
        return Err(invalid("empty adapter"));
    }
    let mut projections = Vec::with_capacity(groups.len());
    for target in surface() {
        let Some([a, b, scalar]) = groups.remove(target.path.as_str()) else {
            continue;
        };
        let (Some(a), Some(b)) = (a, b) else {
            return Err(invalid(format!("incomplete pair {}", target.path)));
        };
        let rank = a.shape.first().copied().unwrap_or(0);
        if rank == 0 || a.shape != [rank, target.input] || b.shape != [target.output, rank] {
            return Err(invalid(format!(
                "invalid A/B shapes {:?}/{:?} for {}",
                a.shape, b.shape, target.path
            )));
        }
        if config
            .rank_pattern
            .get(&target.path)
            .or(global_rank)
            .is_some_and(|r| r != rank as f32)
        {
            return Err(invalid(format!(
                "rank declaration disagrees with factors for {}",
                target.path
            )));
        }
        let scalar = scalar
            .map(|h| {
                if !h.shape.is_empty() && h.shape != [1] {
                    return Err(invalid(format!("expected scalar {}", h.name)));
                }
                read_alpha(&h.name)
            })
            .transpose()?;
        let alpha = agree(
            &target.path,
            config.alpha_pattern.get(&target.path).or(global_alpha),
            scalar,
        )?
        .unwrap_or(rank as f32);
        let divisor = if config.use_rslora {
            (rank as f32).sqrt()
        } else {
            rank as f32
        };
        projections.push(Projection {
            target,
            rank,
            scale: alpha / divisor,
        });
    }
    if let Some(key) = groups.keys().next() {
        return Err(invalid(format!("unknown transformer target {key}")));
    }
    Ok(projections)
}

/// A recipe-bound receipt additionally requires every requested module. External imports can
/// carry any verified subset; their identity, sizes, and pairs are still checked by `inspect`.
pub fn verify_targets(projections: &[Projection], expected: &[Target]) -> Result<()> {
    let got: std::collections::BTreeSet<_> =
        projections.iter().map(|p| p.target.path.as_str()).collect();
    if got.len() != expected.len() || expected.iter().any(|t| !got.contains(t.path.as_str())) {
        return Err(invalid(
            "adapter target set differs from the requested training recipe",
        ));
    }
    Ok(())
}

fn agree(label: &str, first: Option<f32>, second: Option<f32>) -> Result<Option<f32>> {
    if [first, second]
        .into_iter()
        .flatten()
        .any(|v| !v.is_finite())
        || matches!((first,second),(Some(a),Some(b)) if a != b)
    {
        return Err(invalid(format!(
            "nonfinite or conflicting alpha/rank for {label}"
        )));
    }
    Ok(first.or(second))
}

/// Inspect an already-validated safetensors file layout before allocating device tensors.
pub fn inspect_layout(
    path: &Path,
    layout: &weightsmeta::SafetensorsFileLayout,
    trusted_base: Option<&str>,
    read_alpha: impl FnMut(&str) -> Result<f32>,
) -> Result<Vec<Projection>> {
    let meta = weightsmeta::safetensors_metadata_from_json(path, &layout.header_json)?;
    inspect(
        &meta,
        layout.tensors.iter().map(|t| &t.header),
        trusted_base,
        read_alpha,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use weightsmeta::Dtype;

    fn pair(path: &str, input: usize, output: usize, rank: usize) -> Vec<SafetensorsTensorHeader> {
        [
            ("lora_A.weight", vec![rank, input]),
            ("lora_B.weight", vec![output, rank]),
        ]
        .into_iter()
        .map(|(suffix, shape)| SafetensorsTensorHeader {
            name: format!("transformer.{path}.{suffix}"),
            data_bytes: (shape.iter().product::<usize>() * 2) as u64,
            shape,
            dtype: Dtype::BF16,
        })
        .collect()
    }

    #[test]
    fn converted_legacy_requires_exact_identity_even_with_every_default_slot() {
        let targets = resolve_targets(&[]).unwrap();
        assert_eq!(targets.len(), 238);
        let headers: Vec<_> = targets
            .iter()
            .flat_map(|t| pair(&t.path, t.input, t.output, 256))
            .collect();
        assert_eq!(
            headers.iter().map(|t| t.data_bytes / 2).sum::<u64>(),
            762_052_608
        );
        let no_scalar = |_: &str| unreachable!();
        let mut meta = BTreeMap::new();
        assert!(inspect(&meta, &headers, None, no_scalar).is_err());
        assert_eq!(
            inspect(&meta, &headers, Some(HUB_BASE), no_scalar)
                .unwrap()
                .len(),
            238
        );
        meta.insert("baseModel".into(), "ideogram_4".into());
        assert!(inspect(&meta, &headers, Some(MODEL_ID), no_scalar).is_err());
        let stamped = export_metadata(TrainingMode::Edit, 256, 128., &targets).unwrap();
        let found = inspect(&stamped, &headers, None, no_scalar).unwrap();
        verify_targets(&found, &targets).unwrap();
        assert!(verify_targets(&found[..237], &targets).is_err());
        assert!(found.iter().all(|p| p.scale == 0.5));
        assert_eq!(stamped["trainingMode"], "edit");
        assert!(inspect(&stamped, &headers[..475], None, no_scalar).is_err());
        assert!(inspect(
            &stamped,
            pair("layers.0.self_attn.q_proj", HIDDEN, HIDDEN, 256).iter(),
            None,
            no_scalar
        )
        .is_err());
        assert!(inspect(
            &stamped,
            pair("layers.0.attention.to_q", 1024, HIDDEN, 256).iter(),
            None,
            no_scalar
        )
        .is_err());
    }

    #[test]
    fn independent_rank_and_alpha_patterns_preserve_three_fused_projection_residuals() {
        let headers: Vec<_> = [("to_q", 1), ("to_k", 2), ("to_v", 1)]
            .into_iter()
            .flat_map(|(leaf, r)| pair(&format!("layers.0.attention.{leaf}"), HIDDEN, HIDDEN, r))
            .collect();
        let meta = BTreeMap::from([(
            weightsmeta::LORA_ADAPTER_METADATA_KEY.into(),
            r#"{
            "transformer.peft_type":"LORA","transformer.r":1,"transformer.lora_alpha":2,
            "transformer.rank_pattern":{"attention.to_k":2},
            "transformer.alpha_pattern":{"to_k":1,"to_v":4,"attention.to_.*":2},
            "transformer.use_rslora":false,"transformer.use_dora":false,
            "transformer.base_model_name_or_path":null}"#
                .into(),
        )]);
        let projections = inspect(&meta, &headers, Some(FAMILY), |_| unreachable!()).unwrap();
        let spans: Vec<_> = projections
            .iter()
            .map(|p| (p.target.fused_qkv_rows().unwrap(), p.rank, p.scale))
            .collect();
        assert_eq!(
            spans,
            vec![(0..4608, 1, 2.), (4608..9216, 2, 0.5), (9216..13824, 1, 4.)]
        );
    }

    #[test]
    fn portable_file_uses_only_prefixed_factors_and_replaces_after_complete_write() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("out.safetensors");
        let target = resolve_targets(&["layers.1.feed_forward.w2".into()]).unwrap();
        save_adapter(
            &path,
            TrainingMode::Edit,
            1,
            0.5,
            &target,
            |stem, factor| {
                assert_eq!(stem, target[0].path);
                let shape = match factor {
                    Factor::A => vec![1, 12288],
                    Factor::B => vec![4608, 1],
                };
                let bytes = vec![0; 4 * shape.iter().product::<usize>()];
                Ok((shape, bytes))
            },
        )
        .unwrap();
        let layout = weightsmeta::safetensors_file_tensor_locations(&path).unwrap();
        assert_eq!(layout.tensors.len(), 2);
        assert!(
            layout
                .tensors
                .iter()
                .all(|t| t.header.name.starts_with("transformer.")
                    && t.header.name.contains(".lora_"))
        );
        let parsed = inspect_layout(&path, &layout, None, |_| unreachable!()).unwrap();
        assert_eq!(parsed[0].scale, 0.5);
        let meta = weightsmeta::safetensors_metadata_from_json(&path, &layout.header_json).unwrap();
        let peft: serde_json::Value =
            serde_json::from_str(&meta[weightsmeta::LORA_ADAPTER_METADATA_KEY]).unwrap();
        assert_eq!(peft["transformer.target_modules"][0], target[0].path);
        assert_eq!(meta["licenseNotice"], IDEOGRAM_4_6_DEV.attribution.unwrap());
        let before = std::fs::read(&path).unwrap();
        assert!(
            save_adapter(&path, TrainingMode::Edit, 1, 1., &target, |_, _| Ok((
                vec![1],
                vec![0; 4]
            )))
            .is_err()
        );
        assert_eq!(before, std::fs::read(&path).unwrap());
    }

    #[test]
    fn validates_native_scalar_and_component_metadata() {
        let mut hs = pair("layers.0.attention.to_q", HIDDEN, HIDDEN, 2);
        hs.push(SafetensorsTensorHeader {
            name: "transformer.layers.0.attention.to_q.alpha".into(),
            dtype: Dtype::F32,
            shape: vec![1],
            data_bytes: 4,
        });
        let meta = export_metadata(
            TrainingMode::Captioned,
            2,
            3.,
            &resolve_targets(&["layers.0.attention.to_q".into()]).unwrap(),
        )
        .unwrap();
        assert_eq!(inspect(&meta, &hs, None, |_| Ok(3.)).unwrap()[0].scale, 1.5);
        assert!(inspect(&meta, &hs, None, |_| Ok(2.)).is_err());
        assert_eq!(
            resolve_targets(&["adaln_modulation".into()]).unwrap().len(),
            35
        );
        assert!(resolve_targets(&["to_q".into(), "attn_typo".into()]).is_err());
    }
}
