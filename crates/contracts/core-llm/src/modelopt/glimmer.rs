//! Execution contract for the official Glimmer NVFP4 serving package.
//! The static W4A4 activation multiplier comes from the checkpoint, not
//! the dynamic per-token QAT recipe. The default KV cache stays BF16.

use crate::adapter::glimmer::{Base, Variant};
use crate::glimmer::{Config, Tier, NUM_LAYERS};
use crate::{Error, Result};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Format {
    W4A4 { global: f32, input: f32 },
    W4A16 { global: f32 },
    MxFp8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    format: Format,
    embedding: bool,
    biased: bool,
    allow_zero_block_scales: bool,
}

impl Matrix {
    pub fn dims(self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    pub fn format(self) -> Format {
        self.format
    }
    pub fn embedding(self) -> bool {
        self.embedding
    }
    pub fn biased(self) -> bool {
        self.biased
    }
    /// The draft's pinned W4A16 format allows a zero block scale for zero-valued
    /// weights. Keep the target's stricter text-scale validation unchanged.
    pub fn allow_zero_block_scales(self) -> bool {
        self.allow_zero_block_scales
    }
    pub fn format_id(self) -> &'static str {
        match self.format {
            Format::W4A4 { .. } => "glimmer-nvfp4-w4a4-static",
            Format::W4A16 { .. } if self.embedding => "glimmer-nvfp4-embedding",
            Format::W4A16 { .. } => "glimmer-nvfp4-w4a16",
            Format::MxFp8 => "mxfp8-v1",
        }
    }
}

#[derive(Debug)]
pub struct Plan(BTreeMap<String, Matrix>);

impl Plan {
    /// Supply all original shard headers before any dtype conversion.
    /// Read the four-byte scalars from the same sealed shards and retain
    /// the base for a final ensure_unchanged() after loading the weights.
    pub fn new<'a>(
        base: &Base,
        config: &Value,
        entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
        read_scalar: impl FnMut(&str) -> Result<[u8; 4]>,
    ) -> Result<Self> {
        if base.variant() != Variant::Nvfp4
            || base.repository() != Tier::Nvfp4.repository()
            || base.revision() != Tier::Nvfp4.revision()
        {
            return Err(Error::Unsupported(
                "Glimmer requires the official NVFP4 base".into(),
            ));
        }
        base.ensure_unchanged()?;
        Self::from_headers(config, entries, read_scalar)
    }

    /// The assistant has independent W4A16 scalar globals and no static
    /// activation scales, embedding, vision or fused target projection groups.
    pub fn from_draft(
        draft: &crate::glimmer::draft::VerifiedDraft,
        read_scalar: impl FnMut(&str) -> Result<[u8; 4]>,
    ) -> Result<Self> {
        draft.ensure_unchanged()?;
        let plan = Self::from_draft_plan(draft.plan(), read_scalar)?;
        draft.ensure_unchanged()?;
        Ok(plan)
    }

    fn from_draft_plan(
        plan: &crate::glimmer::draft::DraftPlan,
        mut read_scalar: impl FnMut(&str) -> Result<[u8; 4]>,
    ) -> Result<Self> {
        if plan.tier() != crate::glimmer::draft::DraftTier::Nvfp4 {
            return Err(Error::Unsupported("official NVFP4 draft required".into()));
        }
        let mut matrices = BTreeMap::new();
        for (name, (rows, cols)) in plan.packed_matrices() {
            let scalar_name = format!("{name}{}", super::WEIGHT_SCALE_2);
            let global = checked_scale(&scalar_name, read_scalar(&scalar_name)?)?;
            matrices.insert(
                name,
                Matrix {
                    rows,
                    cols,
                    format: Format::W4A16 { global },
                    embedding: false,
                    biased: false,
                    allow_zero_block_scales: true,
                },
            );
        }
        Ok(Self(matrices))
    }

    fn from_headers<'a>(
        config: &Value,
        entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
        mut read_scalar: impl FnMut(&str) -> Result<[u8; 4]>,
    ) -> Result<Self> {
        // Config::parse compares the complete per-layer map, group sizes,
        // exclusions and KV mode. validate_tensors also rejects duplicates,
        // unexpected companions and even [] vs [1] substitutions.
        let cfg = Config::parse(config)?;
        if cfg.tier() != Tier::Nvfp4 {
            return Err(Error::Unsupported("expected Glimmer NVFP4 config".into()));
        }
        cfg.validate_tensors(entries)?;
        let headers = cfg.tensors();
        let mut matrices = BTreeMap::new();
        let mut scalar = |name: &str| -> Result<f32> { checked_scale(name, read_scalar(name)?) };
        for (name, spec) in config["quantization_config"]["quantized_layers"]
            .as_object()
            .expect("validated layer map")
        {
            let format = match spec["quant_algo"].as_str() {
                Some("MXFP8") => Format::MxFp8,
                Some("W4A16_NVFP4") => Format::W4A16 {
                    global: scalar(&format!("{name}{}", super::WEIGHT_SCALE_2))?,
                },
                Some("NVFP4") => {
                    let global = scalar(&format!("{name}{}", super::WEIGHT_SCALE_2))?;
                    let input = scalar(&format!("{name}{}", super::INPUT_SCALE))?;
                    if !(global * input).is_normal() {
                        return Err(Error::Load(format!(
                            "invalid Glimmer GEMM alpha for {name}"
                        )));
                    }
                    Format::W4A4 { global, input }
                }
                _ => {
                    return Err(Error::Unsupported(format!(
                        "unknown Glimmer algorithm for {name}"
                    )))
                }
            };
            let (dtype, shape) = &headers[&format!("{name}.weight")];
            let rows = shape[0];
            let cols = if format == Format::MxFp8 {
                shape[1]
            } else {
                shape[1] * 2
            };
            let (codes, scale, scale_type, block) = if format == Format::MxFp8 {
                ("F8_E4M3", "weight_scale_inv", "U8", 32)
            } else {
                ("U8", "weight_scale", "F8_E4M3", super::GROUP_SIZE)
            };
            let (sd, ss) = &headers[&format!("{name}.{scale}")];
            if dtype != codes || sd != scale_type || ss != &[rows, cols / block] {
                return Err(Error::Load(format!("inconsistent Glimmer matrix {name}")));
            }
            matrices.insert(
                name.clone(),
                Matrix {
                    rows,
                    cols,
                    format,
                    embedding: name == "model.language_model.embed_tokens",
                    biased: headers.contains_key(&format!("{name}.bias")),
                    allow_zero_block_scales: headers.contains_key(&format!("{name}.bias")),
                },
            );
        }
        // The serving-package scale specification requires one weight
        // multiplier per fused group. All 52 gate/up pairs in the five
        // pinned shards also share their calibrated input scale.
        for layer in 0..NUM_LAYERS {
            for (module, siblings) in [
                ("self_attn", &["q", "k", "v", "gate"][..]),
                ("mlp", &["gate", "up"][..]),
            ] {
                let prefix = format!("model.language_model.layers.{layer}.{module}");
                let format = |part: &str| matrices[&format!("{prefix}.{part}_proj")].format;
                let first = format(siblings[0]);
                if siblings[1..].iter().any(|part| format(part) != first) {
                    return Err(Error::Load(format!(
                        "mismatched Glimmer fused scales: {prefix}"
                    )));
                }
            }
        }
        Ok(Self(matrices))
    }

    pub fn matrix(&self, module: &str) -> Option<Matrix> {
        self.0.get(module).copied()
    }
    pub fn matrices(&self) -> impl Iterator<Item = (&str, Matrix)> {
        self.0.iter().map(|(name, m)| (name.as_str(), *m))
    }
}

fn checked_scale(name: &str, raw: [u8; 4]) -> Result<f32> {
    let value = f32::from_le_bytes(raw);
    if !(value > 0. && value.is_finite() && value.recip().is_normal()) {
        return Err(Error::Load(format!("invalid Glimmer scale {name}")));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn config() -> Value {
        let mut fixture: Value = serde_json::from_str(include_str!(
            "../../../../llm/testdata/glimmer/geometry.json"
        ))
        .unwrap();
        fixture["publisher"]["nvfp4"]["config"].take()
    }

    #[test]
    fn assistant_plan_reads_36_independent_weight_only_globals() {
        use crate::glimmer::draft::{DraftPlan, DraftTier};
        let config = serde_json::from_str(include_str!("../glimmer/draft/nvfp4.json")).unwrap();
        let draft = DraftPlan::new(
            Variant::Nvfp4,
            crate::DecodeBackend::CandleCuda,
            DraftTier::Nvfp4,
            &config,
        )
        .unwrap();
        let mut read_names = std::collections::BTreeSet::new();
        let plan = Plan::from_draft_plan(&draft, |name| {
            assert!(name.ends_with(".weight_scale_2"));
            assert!(read_names.insert(name.to_owned()));
            Ok((read_names.len() as f32 / 16.).to_le_bytes())
        })
        .unwrap();
        assert_eq!(read_names.len(), 36);
        assert_eq!(plan.matrices().count(), 36);
        for (name, matrix) in plan.matrices() {
            assert!(matches!(matrix.format(), Format::W4A16 { global } if global > 0.));
            assert!(!matrix.embedding() && !matrix.biased());
            assert!(matrix.allow_zero_block_scales());
            assert_eq!(
                draft.tensors()[&format!("{name}.weight")].1,
                [matrix.dims().0, matrix.dims().1 / 2]
            );
            assert!(matrix.dims().0.is_multiple_of(128));
            assert!((matrix.dims().1 / 16).is_multiple_of(4));
        }
        for value in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            assert!(Plan::from_draft_plan(&draft, |_| Ok(value.to_le_bytes())).is_err());
        }
        let config = serde_json::from_str(include_str!("../glimmer/draft/bf16.json")).unwrap();
        let dense = DraftPlan::new(
            Variant::Bf16,
            crate::DecodeBackend::CandleCuda,
            DraftTier::Bf16,
            &config,
        )
        .unwrap();
        assert!(Plan::from_draft_plan(&dense, |_| panic!("no scalar reads")).is_err());
    }

    #[test]
    fn exact_per_layer_map_and_scalar_reads() {
        let cfg = config();
        assert!(super::super::modelopt_nvfp4(&cfg).is_err());
        let headers = Config::parse(&cfg).unwrap().tensors();
        let mut reads = std::collections::BTreeSet::new();
        let plan = Plan::from_headers(
            &cfg,
            headers
                .iter()
                .map(|(n, (d, s))| (n.as_str(), d.as_str(), s.as_slice())),
            |name| {
                assert_eq!(headers[name].0, "F32");
                assert!(reads.insert(name.to_string()));
                Ok(if name.ends_with(".input_scale") {
                    0.125f32
                } else {
                    0.25f32
                }
                .to_le_bytes())
            },
        )
        .unwrap();
        assert_eq!(reads.len(), 624);
        let mut count = [0; 3];
        for (_, m) in plan.matrices() {
            assert_eq!(m.dims().0 % 16, 0);
            assert_eq!(m.dims().1 % 32, 0);
            match m.format() {
                Format::W4A4 { global, input } => {
                    assert_eq!((global, input), (0.25, 0.125));
                    assert!(!m.biased());
                    count[0] += 1
                }
                Format::W4A16 { global } => {
                    assert_eq!(global, 0.25);
                    count[1] += 1
                }
                Format::MxFp8 => {
                    assert!(m.biased());
                    count[2] += 1
                }
            }
        }
        assert_eq!(count, [156, 312, 250]);
        let embed = plan.matrix("model.language_model.embed_tokens").unwrap();
        assert!(embed.embedding());
        assert_eq!(embed.dims(), (202048, 6656));
        assert!(!plan.matrix("lm_head").unwrap().embedding());
        assert!(plan.matrix("model.vision_projection").is_none());
        assert_eq!(plan.matrices().filter(|(_, m)| m.biased()).count(), 300);
    }

    #[test]
    fn refuses_damaged_recipes_headers_and_fused_scales() {
        let mut cfg = config();
        let headers = Config::parse(&cfg).unwrap().tensors();
        let entries = || {
            headers
                .iter()
                .map(|(n, (d, s))| (n.as_str(), d.as_str(), s.as_slice()))
        };
        let unit = |_: &str| Ok(1f32.to_le_bytes());
        assert!(Plan::from_headers(&cfg, entries().skip(1), unit).is_err());
        assert!(Plan::from_headers(&cfg, entries().chain(entries().take(1)), unit).is_err());
        assert!(Plan::from_headers(
            &cfg,
            entries().map(|(n, d, s)| if n == "lm_head.weight_scale_2" {
                (n, d, &[][..])
            } else {
                (n, d, s)
            }),
            unit
        )
        .is_err());
        for (target, value) in [
            ("lm_head.weight_scale_2", 0.),
            ("lm_head.weight_scale_2", f32::NAN),
            ("lm_head.weight_scale_2", -0.01),
            (
                "model.language_model.layers.0.mlp.down_proj.input_scale",
                f32::INFINITY,
            ),
            (
                "model.language_model.layers.0.mlp.down_proj.input_scale",
                f32::from_bits(1),
            ),
            (
                "model.language_model.layers.0.self_attn.gate_proj.weight_scale_2",
                2.,
            ),
            (
                "model.language_model.layers.0.mlp.up_proj.weight_scale_2",
                2.,
            ),
            ("model.language_model.layers.0.mlp.up_proj.input_scale", 2.),
        ] {
            assert!(
                Plan::from_headers(&cfg, entries(), |n| if n == target {
                    Ok(value.to_le_bytes())
                } else {
                    unit(n)
                })
                .is_err(),
                "{target}"
            );
        }
        cfg["quantization_config"]["quantized_layers"]["lm_head"]["quant_algo"] = json!("NVFP4");
        assert!(Plan::from_headers(&cfg, entries(), unit).is_err());
    }
}
