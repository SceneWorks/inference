use crate::{Error, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::ops::Range;

pub const MODEL_TYPE: &str = "muse_glimmer";
pub const MAX_POSITION_EMBEDDINGS: usize = 1_048_576;
pub const SLIDING_WINDOW: usize = 2048;
pub const NUM_LAYERS: usize = 52;
pub const HIDDEN_SIZE: usize = 6656;
pub const INTERMEDIATE_SIZE: usize = 19968;
pub const VOCAB_SIZE: usize = 202048;
pub const HEAD_DIM: usize = 128;
pub const NUM_HEADS: usize = 32;
pub const KV_HEADS: usize = 2;
pub const RMS_NORM_EPS: f64 = 1e-5;
pub const POST_NORM_EPS: f64 = 1e-8;
pub const ROPE_THETA: f64 = 500000.;
pub const QK_SCALE_FACTOR: f64 = 3.87;
pub const OUTPUT_MULTIPLIER: f64 = 0.19611613513818404;
pub const FINAL_LOGIT_SOFTCAPPING: f64 = 20.;
pub const VISION_LAYERS: usize = 50;
pub const VISION_HIDDEN_SIZE: usize = 1536;
pub const VISION_HEADS: usize = 16;
pub const VISION_INTERMEDIATE_SIZE: usize = 8960;
pub const VISION_ROPE_THETA: f64 = 10000.;
pub const VISION_NORM_EPS: f64 = 1e-5;
pub const PROJECTOR_HIDDEN_SIZE: usize = 4096;
pub const PROJECTOR_INPUT_SIZE: usize = 6144;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tier {
    Bf16,
    Int4,
    Nvfp4,
}

impl Tier {
    pub const fn repository(self) -> &'static str {
        match self {
            Self::Bf16 => "meta-models/Muse-Glimmer-1.5-30B",
            Self::Int4 => "meta-models/Muse-Glimmer-1.5-30B-INT4",
            Self::Nvfp4 => "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
        }
    }

    pub const fn revision(self) -> &'static str {
        match self {
            Self::Bf16 => "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa",
            Self::Int4 => "a40eef960bfbb0afd41ced4ba1fc168f46d968bf",
            Self::Nvfp4 => "10be8b0abc62ea899ac715f7d9ad29517b203604",
        }
    }

    /// Additional layout and QAT descriptions from the pinned publisher revision.
    pub const fn sidecars(self) -> &'static [(&'static str, &'static str)] {
        match self {
            Self::Bf16 => &[],
            Self::Int4 => &[
                (
                    "packed_quant_config.json",
                    "063f279b034c50326929bfde66c07a1ca3303e14388c5ba735f97a87d63bf791",
                ),
                (
                    "qat_quantization_spec.json",
                    "2b69af0930bc4a62cf8756f9c9e586fe32a20131d05e2e65ce07030e583fd87a",
                ),
            ],
            Self::Nvfp4 => &[
                (
                    "hf_quant_config.json",
                    "40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8",
                ),
                (
                    "qat_quantization_spec.json",
                    "aac15dad631f6ffce224498f9621789baa22209c10be31049cac835bb39d32bf",
                ),
            ],
        }
    }
}

/// Local layers use half-split RoPE following per-head weightless Q/K RMSNorm.
/// Every fourth layer has global attention and no RoPE. Both project a sigmoid
/// gate from the pre-normalized layer input and multiply before the O projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Local,
    Global,
}

impl Attention {
    pub const fn rope_theta(self) -> Option<f64> {
        match self {
            Self::Local => Some(ROPE_THETA),
            Self::Global => None,
        }
    }

    /// Number of retained tokens, excluding any backend-specific rollback scratch.
    pub fn kv_capacity(self, context: usize) -> Result<usize> {
        check_positions(0, context)?;
        Ok(match self {
            Self::Local => context.min(SLIDING_WINDOW),
            Self::Global => context,
        })
    }

    /// Inclusive current token, absolute positions (also for chunked prefill).
    pub fn visible(self, position: usize) -> Result<Range<usize>> {
        check_positions(position, 1)?;
        let end = position + 1;
        Ok(end - self.kv_capacity(end)?..end)
    }
}

pub fn check_positions(offset: usize, count: usize) -> Result<()> {
    if offset >= MAX_POSITION_EMBEDDINGS || count > MAX_POSITION_EMBEDDINGS - offset {
        return Err(Error::InvalidRequest(format!(
            "Glimmer positions {offset}+{count} exceed {MAX_POSITION_EMBEDDINGS}"
        )));
    }
    Ok(())
}

/// The three models share a frozen architecture. Reject changed fields before
/// interpreting weights. Layer templates were collapsed only after checking
/// every shard header agrees on each layer's names, dtypes and shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config(Tier);

fn expand<T: Clone>(patterns: BTreeMap<String, T>) -> BTreeMap<String, T> {
    let mut entries = BTreeMap::new();
    for (key, value) in patterns {
        if key.contains("{}") {
            let layers = if key.starts_with("model.language_model.") {
                NUM_LAYERS
            } else {
                VISION_LAYERS
            };
            for i in 0..layers {
                entries.insert(key.replace("{}", &i.to_string()), value.clone());
            }
        } else {
            entries.insert(key, value);
        }
    }
    entries
}

fn frozen(data: &str) -> Value {
    serde_json::from_str(data).expect("checked-in Glimmer metadata")
}

fn validate(actual: &Value, expected: &Value, path: &str) -> Result<()> {
    if let (Some(a), Some(b)) = (actual.as_object(), expected.as_object()) {
        for (key, v) in b {
            let field = format!("{path}.{key}");
            validate(
                a.get(key)
                    .ok_or_else(|| Error::Load(format!("Glimmer missing {field}")))?,
                v,
                &field,
            )?;
        }
        if let Some(extra) = a.keys().find(|k| !b.contains_key(*k)) {
            return Err(Error::Unsupported(format!(
                "Glimmer unknown {path}.{extra}"
            )));
        }
    } else if actual != expected {
        return Err(Error::Unsupported(format!("Glimmer inconsistent {path}")));
    }
    Ok(())
}

impl Config {
    /// Route damaged as well as intact publisher configs here. A recognized
    /// signature must never fall through to a generic decoder on parse error.
    pub fn recognizes(config: &Value) -> bool {
        config["model_type"] == MODEL_TYPE
            || config["text_config"]["model_type"] == "muse_glimmer_text"
            || config["vision_config"]["model_type"] == "muse_glimmer_vision"
            || config["architectures"].as_array().is_some_and(|names| {
                names
                    .iter()
                    .any(|n| n == "MuseGlimmerForConditionalGeneration")
            })
    }

    pub fn parse(config: &Value) -> Result<Self> {
        let mut expected = frozen(include_str!("config.json"));
        let tier = match config.get("quantization_config") {
            None => Tier::Bf16,
            Some(q) if q["quant_method"] == "fractional_q4" => {
                expected["quantization_config"] = frozen(include_str!("int4_quant.json"));
                Tier::Int4
            }
            Some(q) if q["quant_method"] == "modelopt" => {
                let mut spec = frozen(include_str!("nvfp4_quant.json"));
                let modules: BTreeMap<String, Value> =
                    serde_json::from_value(spec["quantized_layers"].take())
                        .expect("frozen modules");
                spec["quantized_layers"] = Value::Object(expand(modules).into_iter().collect());
                expected["quantization_config"] = spec;
                Tier::Nvfp4
            }
            Some(_) => {
                return Err(Error::Unsupported(
                    "Glimmer unknown quantization_config".into(),
                ))
            }
        };
        validate(config, &expected, "config")?;
        Ok(Self(tier))
    }

    pub const fn tier(&self) -> Tier {
        self.0
    }

    pub fn attention(&self, index: usize) -> Result<Attention> {
        if index >= NUM_LAYERS {
            return Err(Error::InvalidRequest(format!("Glimmer text layer {index}")));
        }
        Ok(if index % 4 == 3 {
            Attention::Global
        } else {
            Attention::Local
        })
    }

    pub fn vision_attention(&self, index: usize) -> Result<Attention> {
        if index >= VISION_LAYERS {
            return Err(Error::InvalidRequest(format!(
                "Glimmer vision layer {index}"
            )));
        }
        Ok(if index % 4 == 3 || index == VISION_LAYERS - 1 {
            Attention::Global
        } else {
            Attention::Local
        })
    }

    pub fn validate_processor(processor: &Value) -> Result<()> {
        validate(
            processor,
            &frozen(include_str!("processor_config.json")),
            "processor",
        )
    }

    pub fn validate_generation(generation: &Value) -> Result<()> {
        validate(
            generation,
            &frozen(include_str!("generation_config.json")),
            "generation",
        )
    }

    /// Key to safetensors dtype and on-disk shape, including scalar scales.
    pub fn tensors(&self) -> BTreeMap<String, (String, Vec<usize>)> {
        let data = match self.0 {
            Tier::Bf16 => include_str!("bf16.json"),
            Tier::Int4 => include_str!("int4.json"),
            Tier::Nvfp4 => include_str!("nvfp4.json"),
        };
        expand(serde_json::from_str(data).expect("frozen Glimmer tensor layouts"))
    }

    /// Supply every actual header entry, without collecting into a map first:
    /// this rejects duplicated names across shards as well as omissions.
    pub fn validate_tensors<'a>(
        &self,
        entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
    ) -> Result<()> {
        let mut expected = self.tensors();
        for (name, dtype, shape) in entries {
            let Some((d, s)) = expected.remove(name) else {
                return Err(Error::Load(format!(
                    "unexpected or duplicate Glimmer tensor {name}"
                )));
            };
            if dtype != d || shape != s {
                return Err(Error::Load(format!(
                    "Glimmer {name}: expected {d} {s:?}, got {dtype} {shape:?}"
                )));
            }
        }
        if let Some(name) = expected.keys().next() {
            return Err(Error::Load(format!("missing Glimmer tensor {name}")));
        }
        Ok(())
    }
}

/// Only for exact, frozen layouts or headers already checked against them.
pub(super) fn tensor_bytes(dtype: &str, shape: &[usize]) -> u64 {
    let bytes = match dtype {
        "BF16" | "F16" => 2,
        "F32" | "U32" => 4,
        "I8" | "U8" | "F8_E4M3" => 1,
        _ => unreachable!("expected Glimmer dtype"),
    };
    shape.iter().map(|&dim| dim as u64).product::<u64>() * bytes
}
