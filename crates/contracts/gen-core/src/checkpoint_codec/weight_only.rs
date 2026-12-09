//! Weight-only publisher layouts. The caller supplies the dialect from its artifact selection.
//! FP8R and an affine Q4 pack have different activation and scale contracts.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WeightOnlyDialect {
    RowScaledE4m3,
    BitsAndBytesNf4,
}

impl WeightOnlyDialect {
    pub const fn encoding(self) -> WeightEncoding {
        match self {
            Self::RowScaledE4m3 => WeightEncoding::RowScaledW8A16,
            Self::BitsAndBytesNf4 => WeightEncoding::BnbNf4,
        }
    }
    pub const fn id(self) -> &'static str {
        match self {
            Self::RowScaledE4m3 => "fp8-e4m3-rowwise-w8a16-v1",
            Self::BitsAndBytesNf4 => "bitsandbytes-nf4-block64-v1",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
pub enum Nf4SourceDtype {
    #[serde(rename = "float32")]
    F32,
    #[serde(rename = "bfloat16")]
    Bf16,
    #[serde(rename = "float16")]
    F16,
}

/// Exact F32 table serialized by bitsandbytes. Preserve the publisher's high-nibble-first order.
pub const NF4_CODEBOOK_BITS: [u32; 16] = [
    0xbf800000, 0xbf3239b1, 0xbf066b30, 0xbeca32a0, 0xbe91a24d, 0xbe3d353f, 0xbdba7871, 0x00000000,
    0x3da2faff, 0x3e24cae3, 0x3e7c04dd, 0x3ead033a, 0x3ee1a4b8, 0x3f1007ab, 0x3f3913b3, 0x3f800000,
];

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Nf4Descriptor {
    quant_type: String,
    blocksize: usize,
    dtype: Nf4SourceDtype,
    shape: [usize; 2],
}

/// Compile only the selected component's packed matrices. Ordinary floating tensors use their
/// original mapped source. Metadata and codebooks are bounded reads. Code/scale payloads remain
/// mapped until the consumer binds the projection.
pub fn plan_weight_only_projections(
    dialect: WeightOnlyDialect,
    registry: &CheckpointCodecRegistry,
    headers: &BTreeMap<String, SafetensorsTensorHeader>,
    selected: impl Fn(&str) -> bool,
    mut small_payload: impl FnMut(&str) -> crate::Result<Vec<u8>>,
) -> crate::Result<LogicalWeightPlan> {
    let codec = registry
        .for_encoding(dialect.encoding())
        .filter(|r| r.codec_id == dialect.id())
        .ok_or_else(|| {
            crate::Error::Unsupported(format!(
                "{} is unavailable in this checkpoint registry",
                dialect.id()
            ))
        })?;
    let mut plan = LogicalWeightPlan {
        mapping_id: dialect.id(),
        tensors: Vec::new(),
        companions: Vec::new(),
        source_bytes: 0,
    };
    let mut consumed = BTreeSet::new();
    for h in headers
        .values()
        .filter(|h| selected(&h.name) && h.name.ends_with(".weight"))
    {
        let key = &h.name;
        let base = key.strip_suffix(".weight").expect("filtered weight key");
        if matches!(h.dtype, Dtype::BF16 | Dtype::F16 | Dtype::F32) {
            continue;
        }
        let require =
            |name: &str, dtype, shape: &[usize]| -> crate::Result<&SafetensorsTensorHeader> {
                let header = headers
                    .get(name)
                    .ok_or_else(|| crate::Error::Msg(format!("{key}: missing {name}")))?;
                if header.dtype != dtype
                    || header.shape != shape
                    || header.materialized_bytes(header.dtype.size() as u64)? != header.data_bytes
                {
                    return Err(format!(
                        "{name}: expected {dtype:?} {shape:?}, found {:?} {:?}",
                        header.dtype, header.shape
                    )
                    .into());
                }
                Ok(header)
            };
        let mut companion = |h: &SafetensorsTensorHeader, role, resident| {
            consumed.insert(h.name.clone());
            plan.source_bytes += h.data_bytes;
            plan.companions.push(CompanionTensorPlan {
                physical_key: h.name.clone(),
                role,
                owner_physical_key: key.clone(),
                source_bytes: h.data_bytes,
                resident_bytes: if resident { h.data_bytes } else { 0 },
            });
        };
        let (shape, spec) = match dialect {
            WeightOnlyDialect::RowScaledE4m3 => {
                let [n, k] = h.shape.as_slice() else {
                    return Err(format!("{key}: expected FP8 matrix").into());
                };
                if h.dtype != Dtype::F8_E4M3 || *n == 0 || *k == 0 {
                    return Err(format!("{key}: expected nonempty E4M3FN weight").into());
                }
                require(key, Dtype::F8_E4M3, &[*n, *k])?;
                let scale = format!("{base}.weight_scale");
                companion(
                    require(&scale, Dtype::F32, &[*n])?,
                    CompanionRole::WeightScale,
                    true,
                );
                (
                    [*n, *k],
                    TensorCodecSpec::WeightOnly {
                        scale,
                        nf4_source: None,
                    },
                )
            }
            WeightOnlyDialect::BitsAndBytesNf4 => {
                let dk = format!("{key}.quant_state.bitsandbytes__nf4");
                let desc = headers
                    .get(&dk)
                    .ok_or_else(|| crate::Error::Msg(format!("{key}: missing {dk}")))?;
                if desc.dtype != Dtype::U8
                    || !(1..=4096).contains(&desc.data_bytes)
                    || desc.shape != [desc.data_bytes as usize]
                {
                    return Err(format!("{dk}: expected bounded U8 JSON").into());
                }
                let payload = small_payload(&dk)?;
                if payload.len() as u64 != desc.data_bytes {
                    return Err(
                        format!("{dk}: descriptor payload length differs from header").into(),
                    );
                }
                let state: Nf4Descriptor = serde_json::from_slice(&payload)
                    .map_err(|e| crate::Error::Msg(format!("{dk}: {e}")))?;
                let [n, k] = state.shape;
                if state.quant_type != "nf4"
                    || state.blocksize != 64
                    || n == 0
                    || k == 0
                    || !k.is_multiple_of(64)
                {
                    return Err(format!("{dk}: expected row-aligned block-64 NF4").into());
                }
                let elems = n
                    .checked_mul(k)
                    .ok_or_else(|| crate::Error::Msg(format!("{key}: matrix size overflow")))?;
                require(key, Dtype::U8, &[elems / 2, 1])?;
                companion(desc, CompanionRole::QuantState, false);
                let table = format!("{key}.quant_map");
                companion(
                    require(&table, Dtype::F32, &[16])?,
                    CompanionRole::Codebook,
                    true,
                );
                if small_payload(&table)? != NF4_CODEBOOK_BITS.map(u32::to_le_bytes).concat() {
                    return Err(format!("{table}: unexpected NF4 codebook").into());
                }
                let scale = format!("{key}.absmax");
                companion(
                    require(&scale, Dtype::F32, &[elems / 64])?,
                    CompanionRole::WeightScale,
                    true,
                );
                (
                    state.shape,
                    TensorCodecSpec::WeightOnly {
                        scale,
                        nf4_source: Some(state.dtype),
                    },
                )
            }
        };
        plan.source_bytes += h.data_bytes;
        plan.tensors.push(LogicalTensorPlan {
            logical_key: key.clone(),
            physical_key: key.clone(),
            encoding: dialect.encoding(),
            shape: shape.to_vec(),
            source_bytes: h.data_bytes,
            codec_id: dialect.id(),
            resident_encoding: codec.resident_encoding,
            codec: spec,
            residency: PlannedResidency {
                mode: ResidencyMode::Packed,
                resident_bytes: h.data_bytes,
            },
            transform: None,
        });
    }
    for h in headers.values() {
        let name = h.name.as_str();
        let owner = name
            .split_once(".weight.")
            .map(|(base, _)| base)
            .or_else(|| projection_companion_base(name));
        if let Some(base) = owner {
            if selected(&format!("{base}.weight")) && !consumed.contains(name) {
                return Err(format!(
                    "{name}: unexpected or orphaned companion for {}",
                    dialect.id()
                )
                .into());
            }
        }
    }
    if plan.tensors.is_empty() {
        return Err(format!("selected component has no {} weights", dialect.id()).into());
    }
    plan.companions
        .sort_by(|a, b| a.physical_key.cmp(&b.physical_key));
    Ok(plan)
}
