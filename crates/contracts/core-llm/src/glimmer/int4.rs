//! Pinned Glimmer INT4 QAT recipe and on-disk layout. See [super::Tier::sidecars].
//!
//! The packed operators use bounded BF16 weight tiles. W4A8 transforms
//! normalized language-model inputs (also gated attention and SwiGLU
//! outputs and final norm) to per-token signed codes and FP16 scales.
//! Both backends multiply integer-valued activations by weights in FP32
//! and scale the accumulator before rounding the output to BF16. This
//! describes quantizer semantics, without requiring an integer GEMM.
//!
//! No serving route is enabled here. Providers must refuse unqualified
//! execution modes explicitly. A Q4 global cache requires a tile-aware
//! attention consumer. A dense update cannot read this representation
//! and the existing across-token K quantizer has a different layout.

pub const KV_GROUP: usize = 32;
/// Smallest positive binary16 subnormal.
pub const MIN_SCALE: f32 = 1.0 / 16_777_216.0;
/// Positions of a global cache that are packed at once. A decoded attention tile may be larger.
pub const KV_TILE: usize = 256;
/// FP16 scales and offsets per head and token, for K and V together.
pub const KV_METADATA: usize = 4 * super::HEAD_DIM / KV_GROUP;
/// Packed global K and V bytes per layer per token across all KV heads.
pub const KV_BYTES: usize = super::KV_HEADS * (super::HEAD_DIM + KV_METADATA * 2);

use super::{Config, Tier};
use crate::adapter::glimmer::{Base, Variant};
use crate::{Error, Result};
use std::{collections::BTreeMap, ops::Range};

/// Select the language-model arithmetic explicitly. The embedding and
/// vision tower never quantize their inputs. Neither mode implies a KV mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Execution {
    W4A8,
    W4A16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    FractionalQ4,
    AffineQ4,
    SignedQ8,
}

impl Format {
    pub const fn group(self) -> usize {
        match self {
            Self::FractionalQ4 => 256,
            Self::AffineQ4 | Self::SignedQ8 => 32,
        }
    }

    pub const fn codes(self) -> &'static str {
        match self {
            Self::SignedQ8 => "weight",
            _ => "weight_packed",
        }
    }

    pub const fn shift(self) -> Option<&'static str> {
        match self {
            Self::FractionalQ4 => Some("weight_offset"),
            Self::AffineQ4 => Some("weight_min"),
            Self::SignedQ8 => None,
        }
    }
}

/// Unfused, in publisher order throughout. Q/K rows (including any
/// sidecars and vision bias) stay half-split for rotate_half.
#[derive(Clone, Copy, Debug)]
pub struct Matrix {
    format: Format,
    rows: usize,
    cols: usize,
    embedding: bool,
    execution: Execution,
}

impl Matrix {
    /// A language projection without a verified plan, for synthetic operands.
    #[cfg(any(test, feature = "test-matrix", feature = "model-inference-proof"))]
    pub fn synthetic([rows, cols]: [usize; 2], execution: Execution) -> Self {
        let format = Format::FractionalQ4;
        assert!(rows > 0 && cols > 0 && cols % format.group() == 0);
        Self {
            format,
            rows,
            cols,
            embedding: false,
            execution,
        }
    }
    pub fn format(self) -> Format {
        self.format
    }
    pub fn dims(self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    pub fn embedding(self) -> bool {
        self.embedding
    }
    pub fn biased(self) -> bool {
        self.format != Format::FractionalQ4
    }
    pub fn dynamic_input(self) -> bool {
        !self.embedding && !self.biased() && self.execution == Execution::W4A8
    }
    pub fn format_id(self) -> &'static str {
        match self.format {
            Format::FractionalQ4 if self.embedding => "glimmer-int4-embedding",
            Format::FractionalQ4 if self.dynamic_input() => "glimmer-int4-w4a8",
            Format::FractionalQ4 => "glimmer-int4-w4a16",
            Format::AffineQ4 => "glimmer-int4-vision-q4",
            Format::SignedQ8 => "glimmer-int4-vision-q8",
        }
    }
    /// Only the original weights and quantization parameters. The
    /// optional vision bias is accounted for by the owning linear.
    pub fn packed_bytes(self) -> u64 {
        let params = if self.format.shift().is_some() { 4 } else { 2 };
        (self.rows * (self.code_width() + params * self.groups())) as u64
    }
    pub fn code_width(self) -> usize {
        if self.format == Format::SignedQ8 {
            self.cols
        } else {
            self.cols / 2
        }
    }
    pub fn groups(self) -> usize {
        self.cols / self.format.group()
    }

    /// Bound each FP32 temporary to 16 MiB. Tile output rows only, so
    /// GEMM never splits the reduction dimension. A gather can request
    /// an arbitrary number of rows without decoding the rest of the table.
    pub fn tiles(self, count: usize) -> impl Iterator<Item = Range<usize>> {
        let stride = 4 * 1024 * 1024 / self.cols;
        (0..count)
            .step_by(stride)
            .map(move |i| i..i.saturating_add(stride).min(count))
    }
}

/// Construct once after source verification. The same validated map
/// drives MLX source binding and Candle imports, including vision.
#[derive(Debug)]
pub struct Plan(BTreeMap<String, Matrix>);

impl Plan {
    /// Pass the actual headers across all four sealed shards, without
    /// deduplicating. Retain the Base and check it again after data reads.
    pub fn new<'a>(
        base: &Base,
        config: Config,
        execution: Execution,
        entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
    ) -> Result<Self> {
        if base.variant() != Variant::Int4
            || base.repository() != Tier::Int4.repository()
            || base.revision() != Tier::Int4.revision()
        {
            return Err(Error::Unsupported(
                "Glimmer INT4 requires the official INT4 base".into(),
            ));
        }
        base.ensure_unchanged()?;
        Self::from_headers(config, execution, entries)
    }

    /// The pinned assistant has only fractional-Q4 W4A16 projections. Its
    /// verified header plan covers all 36 packed matrices and BF16 tensors.
    pub fn from_draft(draft: &super::draft::VerifiedDraft) -> Result<Self> {
        draft.ensure_unchanged()?;
        Self::from_draft_plan(draft.plan())
    }

    fn from_draft_plan(plan: &super::draft::DraftPlan) -> Result<Self> {
        if plan.tier() != super::draft::DraftTier::Int4 {
            return Err(Error::Unsupported("official INT4 draft required".into()));
        }
        Ok(Self(
            plan.packed_matrices()
                .into_iter()
                .map(|(name, (rows, cols))| {
                    (
                        name,
                        Matrix {
                            format: Format::FractionalQ4,
                            rows,
                            cols,
                            embedding: false,
                            execution: Execution::W4A16,
                        },
                    )
                })
                .collect(),
        ))
    }

    fn from_headers<'a>(
        config: Config,
        execution: Execution,
        entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
    ) -> Result<Self> {
        if config.tier() != Tier::Int4 {
            return Err(Error::Unsupported("Glimmer INT4 config required".into()));
        }
        let entries: Vec<_> = entries.into_iter().collect();
        config.validate_tensors(entries.iter().copied())?;
        let headers: BTreeMap<_, _> = entries
            .into_iter()
            .map(|(name, dtype, shape)| (name, (dtype, shape)))
            .collect();
        let mut matrices = BTreeMap::new();
        for (&key, &(_, shape)) in &headers {
            let Some(name) = key.strip_suffix(".weight_scale") else {
                continue;
            };
            let format = if headers.contains_key(format!("{name}.weight_offset").as_str()) {
                Format::FractionalQ4
            } else if headers.contains_key(format!("{name}.weight_min").as_str()) {
                Format::AffineQ4
            } else {
                Format::SignedQ8
            };
            let matrix = Matrix {
                format,
                rows: shape[0],
                cols: shape[1] * format.group(),
                embedding: name == "model.language_model.embed_tokens",
                execution,
            };
            let dtype = if format == Format::SignedQ8 {
                "I8"
            } else {
                "U8"
            };
            if headers[format!("{name}.{}", format.codes()).as_str()]
                != (dtype, &[matrix.rows, matrix.code_width()])
                || format
                    .shift()
                    .is_some_and(|s| headers[format!("{name}.{s}").as_str()] != ("F16", shape))
                || matrix.biased() != headers.contains_key(format!("{name}.bias").as_str())
            {
                return Err(Error::Load(format!(
                    "invalid Glimmer INT4 operand geometry for {name}"
                )));
            }
            matrices.insert(name.to_string(), matrix);
        }
        Ok(Self(matrices))
    }

    /// Keyed by the exact HF module name, without a tensor suffix.
    pub fn matrix(&self, name: &str) -> Option<Matrix> {
        self.0.get(name).copied()
    }
    pub fn matrices(&self) -> impl Iterator<Item = (&str, Matrix)> {
        self.0.iter().map(|(name, m)| (name.as_str(), *m))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    fn config() -> Config {
        let mut value: serde_json::Value =
            serde_json::from_str(include_str!("config.json")).unwrap();
        value["quantization_config"] =
            serde_json::from_str(include_str!("int4_quant.json")).unwrap();
        Config::parse(&value).unwrap()
    }

    #[test]
    fn assistant_plan_uses_only_the_36_pinned_fractional_w4a16_matrices() {
        use crate::glimmer::draft::{DraftPlan, DraftTier};
        let config = serde_json::from_str(include_str!("draft/int4.json")).unwrap();
        let draft = DraftPlan::new(
            Variant::Int4,
            crate::DecodeBackend::Mlx,
            DraftTier::Int4,
            &config,
        )
        .unwrap();
        let plan = Plan::from_draft_plan(&draft).unwrap();
        assert_eq!(plan.matrices().count(), 36);
        for (name, matrix) in plan.matrices() {
            assert_eq!(matrix.format(), Format::FractionalQ4);
            assert_eq!(matrix.format_id(), "glimmer-int4-w4a16");
            assert!(!matrix.embedding() && !matrix.biased() && !matrix.dynamic_input());
            assert_eq!(
                draft.tensors()[&format!("{name}.weight_packed")].1,
                [matrix.dims().0, matrix.dims().1 / 2]
            );
        }
        assert_eq!(plan.matrix("fc").unwrap().dims(), (6656, 33280));
        let config = serde_json::from_str(include_str!("draft/bf16.json")).unwrap();
        let dense = DraftPlan::new(
            Variant::Bf16,
            crate::DecodeBackend::Mlx,
            DraftTier::Bf16,
            &config,
        )
        .unwrap();
        assert!(Plan::from_draft_plan(&dense).is_err());
    }

    #[test]
    fn matches_all_published_int4_shard_headers() {
        let config = config();
        let tensors = config.tensors();
        // Independent digest from the actual four shard headers at Tier::Int4.revision().
        // Sorted UTF-8 lines: tensor key, dtype and dimensions separated by spaces.
        let mut digest = Sha256::new();
        let mut bytes = 0u64;
        for (name, (dtype, shape)) in &tensors {
            digest.update(format!("{name} {dtype}"));
            for d in shape {
                digest.update(format!(" {d}"));
            }
            digest.update(b"\n");
            bytes += shape.iter().product::<usize>() as u64
                * if matches!(dtype.as_str(), "U8" | "I8") {
                    1
                } else {
                    2
                };
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            "44addd7626a2dfa9d91c354e86378203bb56269154635df815c4b14524d858dc"
        );
        assert_eq!((tensors.len(), bytes), (2772, 16_019_885_056));
        let headers = || {
            tensors
                .iter()
                .map(|(k, (d, s))| (k.as_str(), d.as_str(), s.as_slice()))
        };
        for execution in [Execution::W4A8, Execution::W4A16] {
            let plan = Plan::from_headers(config, execution, headers()).unwrap();
            let mut counts = [0; 3];
            let mut dynamic = 0;
            let mut dense = tensors.len();
            let mut total = 0;
            for (name, m) in plan.matrices() {
                counts[m.format() as usize] += 1;
                dynamic += usize::from(m.dynamic_input());
                dense -= 2 + usize::from(m.format().shift().is_some());
                total += m.packed_bytes();
                let (rows, cols) = m.dims();
                if let Some((_, suffix)) = name
                    .strip_prefix("model.language_model.layers.")
                    .and_then(|n| n.split_once('.'))
                {
                    let expected = crate::adapter::glimmer::Projection::ALL
                        .into_iter()
                        .find(|p| p.peft_suffix() == suffix)
                        .unwrap();
                    assert_eq!(expected.shape(), (rows, cols));
                }
                let mut start = 0;
                for tile in m.tiles(rows) {
                    assert_eq!(tile.start, start);
                    assert!(tile.len() * cols <= 4 * 1024 * 1024);
                    start = tile.end;
                }
                assert_eq!(start, rows);
            }
            assert_eq!(counts, [418, 200, 100]);
            assert_eq!(dense, 718);
            assert_eq!(dynamic, if execution == Execution::W4A8 { 417 } else { 0 });
            let dense_bytes = tensors
                .values()
                .filter(|(d, _)| d == "BF16")
                .map(|(_, s)| s.iter().product::<usize>() as u64 * 2)
                .sum::<u64>();
            assert_eq!(total + dense_bytes, bytes);
            assert!(plan
                .matrix("model.language_model.embed_tokens")
                .unwrap()
                .embedding());
            assert!(plan.matrix("model.vision_projection").is_none());
        }
    }

    #[test]
    fn refuses_mutated_and_duplicate_headers() {
        let config = config();
        let tensors = config.tensors();
        let entries: Vec<_> = tensors
            .iter()
            .map(|(k, (d, s))| (k.as_str(), d.as_str(), s.as_slice()))
            .collect();
        for (key, dtype, shape) in [
            ("lm_head.weight_offset", "BF16", &[202048, 26][..]),
            ("lm_head.weight_packed", "U8", &[202048, 6656]),
            (
                "model.vision_tower.layers.1.attn.v_proj.weight",
                "U8",
                &[1536, 1536],
            ),
            (
                "model.vision_tower.layers.0.attn.q_proj.weight_min",
                "F16",
                &[1536, 24],
            ),
        ] {
            let mut bad = entries.clone();
            let index = entries.iter().position(|e| e.0 == key).unwrap();
            bad[index] = (key, dtype, shape);
            assert!(Plan::from_headers(config, Execution::W4A8, bad).is_err());
        }
        let mut bad = entries.clone();
        bad.push(entries[0]);
        assert!(Plan::from_headers(config, Execution::W4A8, bad).is_err());
    }
}
