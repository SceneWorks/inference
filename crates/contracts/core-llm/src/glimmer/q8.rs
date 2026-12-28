//! Exact, prepared Glimmer Q8 layouts. The serving providers still choose which
//! builds are qualified. A generic load-time quantizer cannot select this path.
use super::{Config, Tier};
use crate::adapter::glimmer::{Base, Projection, Variant};
use crate::{Error, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, path::Path};

/// Tensor payloads, excluding headers and sidecars. Candle v4 packs only
/// the two MLP expansion projections in each decoder layer.
pub const CANDLE_PAYLOAD_BYTES: u64 = 46_594_820_096;
/// Native affine group width for the exact MLX v3 source.
pub const MLX_GROUP_SIZE: usize = 32;
pub const MLX_PAYLOAD_BYTES: u64 = 40_852_170_752;

/// Only the two decoder residual writers retain the original BF16 weight in
/// MLX v3. Match an exact, in-range projection stem without the weight suffix.
pub fn mlx_retained_projection(stem: &str) -> Option<Projection> {
    let (index, suffix) = stem
        .strip_prefix("model.language_model.layers.")?
        .split_once('.')?;
    let layer = index.parse::<usize>().ok()?;
    if layer >= super::NUM_LAYERS
        || index.starts_with('+')
        || (index.starts_with('0') && index.len() != 1)
    {
        return None;
    }
    [Projection::SelfAttnOProj, Projection::MlpDownProj]
        .into_iter()
        .find(|target| target.peft_suffix() == suffix)
}

// SHA-256 of the converter's canonical PRECISION.json and index, computed
// from the BF16 precision map and pinned 12-shard assignment. Independent
// of the eventual repository revision, producer build slot and file seals.
struct Recipe {
    backend: &'static str,
    descriptor: Value,
    precision: &'static str,
    index: &'static str,
    payload: u64,
}

fn recipe(variant: Variant) -> Result<Recipe> {
    match variant {
        Variant::CandleQ8 => Ok(Recipe {
            backend: "candle",
            descriptor: json!({"bits":8, "storage":"ggml"}),
            precision: "d61c3adac93b40c6a2d9b9184f61a0d6280e18f9610836699db01d8a31db2c83",
            index: "f034daca9d4331473f116d2c626f93f7fac2bb6fe63c60debfed8703d9cb02e5",
            payload: CANDLE_PAYLOAD_BYTES,
        }),
        Variant::MlxQ8 => Ok(Recipe {
            backend: "mlx",
            descriptor: json!({"bits":8, "group_size":MLX_GROUP_SIZE}),
            precision: "1364ee18042986e3da21b8fa2723eeddb3507ff1a7bec4331b04982f0db2d933",
            index: "29d74bd8fdc44e467063ed821607df84013bceec825a465993e4b04af28f8367",
            payload: MLX_PAYLOAD_BYTES,
        }),
        _ => Err(invalid("variant")),
    }
}

fn invalid(field: &str) -> Error {
    Error::Load(format!("invalid Glimmer Q8 {field}"))
}

pub use super::source::Header;

/// One packed matrix with its logical shape. A vision projection has an
/// additive BF16 bias separate from the affine zero points in MLX.
#[derive(Debug)]
pub struct Matrix {
    name: String,
    variant: Variant,
    rows: usize,
    cols: usize,
}

impl Matrix {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn variant(&self) -> Variant {
        self.variant
    }
    pub fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }
    pub fn embedding(&self) -> bool {
        self.name == "model.language_model.embed_tokens"
    }
    pub fn biased(&self) -> bool {
        self.name.starts_with("model.vision_tower.layers.")
    }
    pub fn packed_bytes(&self) -> u64 {
        let values = (self.rows * self.cols) as u64;
        if self.variant == Variant::MlxQ8 {
            values + values / MLX_GROUP_SIZE as u64 * 4
        } else {
            values / 32 * 34
        }
    }
}

#[derive(Debug)]
pub struct Plan {
    base: Base,
    config: Config,
    matrices: BTreeMap<String, Matrix>,
}

impl Plan {
    /// Call after verify_base and before allocation. Pass every entry from
    /// base.shards(), without deduplicating. Keep the plan and recheck the
    /// base after loading, including after a staged read.
    pub fn new<'a>(
        base: &Base,
        expected: Variant,
        headers: impl IntoIterator<Item = Header<'a>>,
    ) -> Result<Self> {
        let spec = recipe(expected)?;
        if base.variant() != expected {
            return Err(invalid("backend"));
        }
        base.ensure_unchanged()?;
        if base
            .sidecar("PRECISION.json")?
            .require_content_sha256_hex()?
            != spec.precision
            || base
                .sidecar("model.safetensors.index.json")?
                .require_content_sha256_hex()?
                != spec.index
        {
            return Err(invalid("precision or index digest"));
        }
        let record = base.metadata("SOURCE_REVISION.json")?;
        let config = spec.config(base.metadata("config.json")?, &record)?;
        let matrices = Layout::derive(config, expected)?.validate(
            &spec,
            &record["recipe"],
            &base.shards().collect::<Vec<_>>(),
            headers,
        )?;
        base.ensure_unchanged()?;
        Ok(Self {
            base: base.clone(),
            config,
            matrices,
        })
    }

    pub fn base(&self) -> &Base {
        &self.base
    }
    /// Architecture inherited from the BF16 source. The actual storage
    /// variant remains on the sealed base and on each matrix.
    pub fn config(&self) -> Config {
        self.config
    }
    pub fn matrix(&self, name: &str) -> Option<&Matrix> {
        self.matrices.get(name)
    }
    pub fn matrices(&self) -> impl Iterator<Item = &Matrix> {
        self.matrices.values()
    }
}

impl Recipe {
    fn config(&self, config: Value, record: &Value) -> Result<Config> {
        // Base already verified the BF16 repo, revision, config and index
        // digests and backend. Require the exact native descriptor as well.
        if record["schema_version"] != 1 || record["build"] != format!("{}_q8", self.backend) {
            return Err(invalid("metadata"));
        }
        self.architecture(config)
    }

    fn architecture(&self, mut config: Value) -> Result<Config> {
        if config
            .as_object_mut()
            .and_then(|obj| obj.remove("quantization"))
            .as_ref()
            != Some(&self.descriptor)
        {
            return Err(invalid("descriptor"));
        }
        let config = Config::parse(&config)?;
        if config.tier() != Tier::Bf16 {
            return Err(invalid("source config"));
        }
        Ok(config)
    }
}

pub(super) fn classify(config: &Value) -> Result<(Variant, Config)> {
    for variant in [Variant::CandleQ8, Variant::MlxQ8] {
        let spec = recipe(variant)?;
        if config["quantization"] == spec.descriptor {
            return Ok((variant, spec.architecture(config.clone())?));
        }
    }
    Err(invalid("descriptor"))
}

type Form = (String, Vec<usize>);

#[derive(serde::Serialize)]
struct Record {
    // Keep fields in canonical sorted-key order, as in glimmer_q8.py.
    retained: bool,
    source: Form,
    stored: BTreeMap<String, Form>,
}

struct Layout {
    tensors: BTreeMap<String, Record>,
    matrices: BTreeMap<String, Matrix>,
}

impl Layout {
    fn derive(config: Config, variant: Variant) -> Result<Self> {
        let mut tensors = BTreeMap::new();
        let mut matrices = BTreeMap::new();
        for (key, source) in config.tensors() {
            let mut stored = BTreeMap::new();
            let vocabulary = matches!(
                key.as_str(),
                "lm_head.weight" | "model.language_model.embed_tokens.weight"
            );
            let layer = key.starts_with("model.language_model.layers.");
            let packed = if variant == Variant::MlxQ8 {
                vocabulary
                    || (layer
                        && key
                            .strip_suffix(".weight")
                            .and_then(mlx_retained_projection)
                            .is_none())
                    || key.starts_with("model.vision_tower.layers.")
            } else {
                layer
                    && (key.ends_with(".mlp.gate_proj.weight")
                        || key.ends_with(".mlp.up_proj.weight"))
            };
            let retained = source.1.len() != 2 || !packed;
            if retained {
                stored.insert(key.clone(), source.clone());
            } else {
                let [rows, cols] = source.1[..] else {
                    return Err(invalid(&key));
                };
                let name = key.strip_suffix(".weight").ok_or_else(|| invalid(&key))?;
                if !cols.is_multiple_of(64) {
                    return Err(invalid(&key));
                }
                if variant == Variant::MlxQ8 {
                    stored.insert(key.clone(), ("U32".into(), vec![rows, cols / 4]));
                    for suffix in ["scales", "biases"] {
                        stored.insert(
                            format!("{name}.{suffix}"),
                            ("BF16".into(), vec![rows, cols / MLX_GROUP_SIZE]),
                        );
                    }
                } else {
                    stored.insert(key.clone(), ("U8".into(), vec![rows, cols / 32, 34]));
                }
                matrices.insert(
                    name.to_owned(),
                    Matrix {
                        name: name.into(),
                        variant,
                        rows,
                        cols,
                    },
                );
            }
            tensors.insert(
                key,
                Record {
                    retained,
                    source,
                    stored,
                },
            );
        }
        Ok(Self { tensors, matrices })
    }

    fn validate<'a>(
        self,
        spec: &Recipe,
        recipe: &Value,
        shards: &[&Path],
        headers: impl IntoIterator<Item = Header<'a>>,
    ) -> Result<BTreeMap<String, Matrix>> {
        // Compare against the sealed canonical bytes, including the exact
        // recipe in SOURCE_REVISION. No second parse or hash of the shards.
        let mut values = [0u64; 2];
        for row in self.tensors.values() {
            values[usize::from(row.retained)] += row.source.1.iter().product::<usize>() as u64;
        }
        let precision = json!({
            "backend":spec.backend, "packed":self.matrices.len(), "packed_values":values[0],
            "recipe":recipe, "retained":self.tensors.len() - self.matrices.len(),
            "retained_values":values[1], "tensors":self.tensors
        });
        let mut encoded = serde_json::to_vec(&precision).map_err(|_| invalid("precision"))?;
        encoded.push(b'\n');
        if format!("{:x}", Sha256::digest(encoded)) != spec.precision {
            return Err(invalid("precision recipe or geometry"));
        }
        let mut parts = self
            .tensors
            .into_values()
            .flat_map(|row| row.stored)
            .collect::<BTreeMap<_, _>>();
        let mut weight_map = BTreeMap::new();
        let mut bytes = 0u64;
        for h in headers {
            let (dtype, shape) = parts.remove(h.name).ok_or_else(|| invalid(h.name))?;
            if !shards.contains(&h.shard)
                || h.dtype != dtype
                || h.shape != shape
                || h.bytes != super::config::tensor_bytes(&dtype, &shape)
            {
                return Err(invalid(h.name));
            }
            bytes += h.bytes;
            weight_map.insert(
                h.name,
                h.shard
                    .file_name()
                    .and_then(|s| s.to_str())
                    .ok_or_else(|| invalid("shard"))?,
            );
        }
        let index = json!({"metadata":{"total_size":bytes}, "weight_map":weight_map});
        let encoded = serde_json::to_vec_pretty(&index).map_err(|_| invalid("index"))?;
        if !parts.is_empty()
            || bytes != spec.payload
            || shards.len() != 12
            || format!("{:x}", Sha256::digest(encoded)) != spec.index
        {
            return Err(invalid("index or tensor census"));
        }
        Ok(self.matrices)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    // Run lengths of (file number, keys) in sorted BF16 weight_map order,
    // from the official 4f2dfe74… index. No shard payloads are needed.
    const RUNS: &[(usize, usize)] = &[
        (1, 1),
        (2, 25),
        (4, 36),
        (5, 1),
        (4, 1),
        (5, 58),
        (6, 1),
        (5, 2),
        (6, 21),
        (3, 1),
        (2, 2),
        (3, 9),
        (6, 48),
        (7, 60),
        (8, 1),
        (7, 1),
        (8, 10),
        (3, 12),
        (8, 48),
        (9, 1),
        (8, 2),
        (9, 69),
        (3, 12),
        (10, 60),
        (11, 1),
        (10, 1),
        (11, 58),
        (3, 12),
        (12, 1),
        (11, 2),
        (12, 21),
        (3, 24),
        (4, 24),
        (2, 1),
        (12, 809),
    ];

    #[test]
    fn glimmer_q8_cross_checks_the_preparers_and_rejects_bad_inventory() {
        let candle = concat!(
            "Candle CPU Q8_0 v4. Pack only the decoder MLP gate and up projections in all 52 layers. ",
            "Keep all attention and MLP down projections, the entire vision tower, ",
            "untied token embedding and output head in BF16. ",
            "Each packed row block of 32 values stores a little-endian FP16 scale ",
            "followed by 32 signed bytes. Compute d=max(abs(x))/127 in FP32. Round x*(1/d) ",
            "to nearest, ties away from zero. Use inverse zero for d=0."
        );
        let mlx = concat!(
            "MLX CPU affine Q8 v3. Retain the original BF16 attention output and MLP down ",
            "projection weights in all 52 decoder layers. Pack every other v2 packed matrix ",
            "on the same affine grid. Each row group of 32 uses FP32 intermediates. Set ",
            "s=max((max-min)/255,1e-7). If abs(min)>abs(max), edge=min, else edge=max ",
            "and negate s. For q=RNE(edge/s), if q is nonzero set s=edge/q and b=edge, ",
            "else b=0. Store clamp(RNE((x-b)/s),0,255) low byte first in U32, four codes ",
            "per word, then BF16 scales s and biases b. RNE rounds to nearest with ties to even."
        );
        for (variant, count, text) in [
            (Variant::CandleQ8, 1436, candle),
            (Variant::MlxQ8, 2664, mlx),
        ] {
            let spec = recipe(variant).unwrap();
            let mut config: Value = serde_json::from_str(include_str!("config.json")).unwrap();
            let record = json!({"schema_version":1,"build":variant,"recipe":text});
            assert!(spec.config(config.clone(), &record).is_err());
            config["quantization"] = spec.descriptor.clone();
            let cfg = spec.config(config.clone(), &record).unwrap();
            let manifest: Value = serde_json::from_str(include_str!(
                "../../../../../release/glimmer-official-manifest.json"
            ))
            .unwrap();
            let row = manifest["builds"]
                .as_array()
                .unwrap()
                .iter()
                .find(|r| r["build"] == record["build"])
                .unwrap();
            let digest = |name: &str| {
                row["files"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|f| f["path"] == name)
                    .unwrap()["sha256"]
                    .as_str()
                    .unwrap()
            };
            assert_eq!(digest("PRECISION.json"), spec.precision);
            assert_eq!(digest("model.safetensors.index.json"), spec.index);
            // Keep the publisher's exact floating-point literals. Insert the
            // descriptor in sorted order, as the Python converter writes it.
            let encoded = include_str!("config.json")
                .split_whitespace()
                .collect::<String>()
                .replacen(
                    r#""text_config":"#,
                    &format!(r#""quantization":{},"text_config":"#, spec.descriptor),
                    1,
                )
                + "\n";
            assert_eq!(serde_json::from_str::<Value>(&encoded).unwrap(), config);
            assert_eq!(
                digest("config.json"),
                format!("{:x}", Sha256::digest(encoded))
            );
            config["quantization"]["bits"] = json!(4);
            assert!(spec.config(config, &record).is_err());
            let layout = Layout::derive(cfg, variant).unwrap();
            let matrices = &layout.matrices;
            let mlx = variant == Variant::MlxQ8;
            assert_eq!(matrices.len(), if mlx { 614 } else { 104 });
            assert_eq!(
                matrices.values().filter(|m| m.biased()).count(),
                if mlx { 300 } else { 0 }
            );
            assert_eq!(
                matrices.values().map(Matrix::packed_bytes).sum::<u64>(),
                if mlx { 24_044_249_088 } else { 14_686_224_384 }
            );
            if mlx {
                assert_eq!(matrices["lm_head"].dims(), (202048, 6656));
                assert!(!matrices["lm_head"].embedding());
                assert!(matrices["model.language_model.embed_tokens"].embedding());
            } else {
                for stem in ["lm_head", "model.language_model.embed_tokens"] {
                    assert!(!matrices.contains_key(stem));
                    let key = format!("{stem}.weight");
                    assert_eq!(
                        layout.tensors[&key].stored[&key],
                        ("BF16".into(), vec![202048, 6656])
                    );
                }
            }
            assert_eq!(
                matrices.contains_key("model.language_model.layers.51.self_attn.gate_proj"),
                mlx
            );
            for i in 0..crate::glimmer::NUM_LAYERS {
                for t in [Projection::SelfAttnOProj, Projection::MlpDownProj] {
                    let stem = format!("model.language_model.layers.{i}.{}", t.peft_suffix());
                    assert_eq!(mlx_retained_projection(&stem), Some(t));
                    assert!(!matrices.contains_key(&stem));
                    let key = format!("{stem}.weight");
                    let record = &layout.tensors[&key];
                    let (n, k) = t.shape();
                    assert!(record.retained);
                    assert_eq!(record.stored.len(), 1);
                    assert_eq!(record.stored[&key], ("BF16".into(), vec![n, k]));
                }
            }
            for i in ["52", "00", "+1", "-1"] {
                assert!(mlx_retained_projection(&format!(
                    "model.language_model.layers.{i}.mlp.down_proj"
                ))
                .is_none());
            }
            for key in ["gate_proj", "up_proj"] {
                assert!(matrices.contains_key(&format!("model.language_model.layers.51.mlp.{key}")));
            }
            assert!(!matrices.contains_key("model.vision_projection"));

            let paths = (1..=12)
                .map(|i| PathBuf::from(format!("model-{i:05}-of-00012.safetensors")))
                .collect::<Vec<_>>();
            let shards = paths.iter().map(PathBuf::as_path).collect::<Vec<_>>();
            let files = RUNS
                .iter()
                .flat_map(|&(i, n)| std::iter::repeat_n(shards[i - 1], n));
            let mut entries = Vec::new();
            for (row, shard) in layout.tensors.values().zip(files) {
                for (name, (dtype, shape)) in &row.stored {
                    let width = match dtype.as_str() {
                        "U8" => 1,
                        "U32" => 4,
                        "BF16" => 2,
                        _ => panic!(),
                    };
                    entries.push(Header {
                        shard,
                        name,
                        dtype,
                        shape,
                        bytes: shape.iter().product::<usize>() as u64 * width,
                    });
                }
            }
            assert_eq!(entries.len(), count);
            let check = |headers: &[Header<'_>], recipe: &Value| {
                Layout::derive(cfg, variant).unwrap().validate(
                    &spec,
                    recipe,
                    &shards,
                    headers.iter().copied(),
                )
            };
            let recipe = &record["recipe"];
            check(&entries, recipe).unwrap();
            let bytes = crate::glimmer::source::Layout::checked(&entries).unwrap();
            assert_eq!(bytes.payload_bytes(), spec.payload);
            assert_eq!(bytes.fixed, if mlx { 3_025_884_160 } else { 5_379_339_264 });
            assert_eq!(
                bytes.vision,
                if mlx { 2_226_590_720 } else { 3_843_691_520 }
            );
            let layer = if mlx { 684_609_536 } else { 718_688_256 };
            assert_eq!(bytes.layers, [layer; crate::glimmer::NUM_LAYERS]);
            assert!(check(&entries, &json!("wrong rounding")).is_err());
            assert!(check(&entries[1..], recipe).is_err());
            if mlx {
                let mut v2 = entries.clone();
                let prior = v2
                    .iter_mut()
                    .find(|h| h.name == "model.language_model.layers.0.self_attn.o_proj.weight")
                    .unwrap();
                assert_eq!((prior.dtype, prior.shape), ("BF16", &[6656, 4096][..]));
                prior.dtype = "U32";
                prior.shape = &[6656, 1024];
                prior.bytes = 6656 * 1024 * 4;
                assert!(check(&v2, recipe).is_err());
                let mut v1 = entries.clone();
                let scales = v1.iter_mut().find(|h| h.name == "lm_head.scales").unwrap();
                assert_eq!(scales.shape, &[202048, 208]);
                scales.shape = &[202048, 104];
                scales.bytes /= 2;
                assert!(check(&v1, recipe).is_err());
            } else {
                let mut v3 = entries.clone();
                let prior = v3
                    .iter_mut()
                    .find(|h| h.name == "model.language_model.layers.0.self_attn.gate_proj.weight")
                    .unwrap();
                assert_eq!(prior.dtype, "BF16");
                prior.dtype = "U8";
                prior.shape = &[4096, 208, 34];
                prior.bytes = 4096 * 208 * 34;
                assert!(check(&v3, recipe).is_err());
                let mut v2 = entries.clone();
                let vision = v2
                    .iter_mut()
                    .find(|h| h.name == "model.vision_tower.layers.0.attn.q_proj.weight")
                    .unwrap();
                assert_eq!((vision.dtype, vision.shape), ("BF16", &[1536, 1536][..]));
                vision.dtype = "U8";
                vision.shape = &[1536, 48, 34];
                vision.bytes = 1536 * 48 * 34;
                assert!(check(&v2, recipe).is_err());
                let mut v1 = entries.clone();
                for h in &mut v1 {
                    if matches!(
                        h.name,
                        "lm_head.weight" | "model.language_model.embed_tokens.weight"
                    ) {
                        h.dtype = "U8";
                        h.shape = &[202048, 208, 34];
                        h.bytes = 202048 * 208 * 34;
                    }
                }
                assert!(check(&v1, recipe).is_err());
            }
            let first = entries[0];
            entries.push(first);
            assert!(check(&entries, recipe).is_err());
            entries.pop();
            for bad in [
                Header {
                    shard: shards[2],
                    ..first
                },
                Header {
                    shard: Path::new("foreign.safetensors"),
                    ..first
                },
                Header {
                    dtype: "F32",
                    ..first
                },
                Header {
                    shape: &[1, 1],
                    ..first
                },
                Header { bytes: 1, ..first },
            ] {
                entries[0] = bad;
                assert!(check(&entries, recipe).is_err());
            }
        }
        for dense in [Variant::Bf16, Variant::Int4, Variant::Nvfp4] {
            assert!(recipe(dense).is_err());
        }
    }
}
