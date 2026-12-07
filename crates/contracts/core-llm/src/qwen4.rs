//! Qwen4 mixture-of-experts checkpoints (`model_type: qwen4_moe`, e.g. `Qwen/Qwen4-35B-A3B`): every
//! part of the model that needs no tensor library, shared by the MLX and Candle decoders.
//!
//! A Qwen4 decoder is the Qwen3.5 hybrid (Gated DeltaNet plus attention plus experts), so
//! [`Architecture::from_config`](crate::model_config::Architecture::from_config) resolves it to
//! [`Architecture::Qwen35`](crate::model_config::Architecture::Qwen35) and the backends read the
//! shared geometry the way they already do. This module holds what Qwen4 adds:
//!
//! - [`Qwen4Moe`]: the settings of its sparse attention, residual streams, n-gram lookup table and
//!   MTP head, refused by name when a config asks for something the reference does not define.
//! - [`NgramHasher`] and [`NgramHistory`]: which table rows a token reads.
//! - [`NgramTable`]: those rows, read from the checkpoint's own files with positioned reads.
//! - [`Qwen4ChatTemplate`] and [`load_tokenizer`]: the chat format, whose control tokens can only
//!   come from the format itself and never from a message.

use serde_json::Value;

mod chat;
mod ngram;
mod table;

pub use chat::{load_tokenizer, Qwen4ChatTemplate, DEFAULT_REASONING_EFFORT};
pub use ngram::{NgramHasher, NgramHistory};
pub use table::{
    is_table_tensor, table_read_totals, weight_shards, write_table, NgramTable, RowBlocks,
    WrittenTable,
};

/// The seed the reference derives the hash multipliers from when a config names none. Published
/// configs do not.
const DEFAULT_HASH_SEED: u64 = 1234;

/// The Qwen4 settings a `qwen4_moe` config adds to the Qwen3.5 hybrid family.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4Moe {
    pub sparse_attention: SparseAttention,
    pub residual_streams: ResidualStreams,
    pub ngram: NgramConfig,
    /// The multi-token-prediction head the config declares, if any.
    pub mtp: Option<Qwen4Mtp>,
    /// The activation of the Gated DeltaNet output gate.
    pub output_gate: OutputGate,
    /// How many video frames the vision encoder folds into one (`2` when the config has no vision
    /// tower). [`Qwen4ChatTemplate::new`] takes it.
    pub temporal_patch_size: usize,
}

/// Every attention layer picks the groups of earlier tokens it attends to with a small index, and
/// skips the rest (the reference's QSA indexer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseAttention {
    /// Query heads of the index. The index has exactly one key head.
    pub heads: usize,
    pub head_dim: usize,
    /// Consecutive tokens whose index keys are averaged into one selectable group.
    pub group_size: usize,
    /// Tokens selected from completed groups. The unfinished last group is always attended to, on
    /// top of this.
    pub budget_tokens: usize,
}

impl SparseAttention {
    /// Completed groups each query selects. A context with no more groups than this is attended to
    /// in full.
    pub const fn budget_groups(&self) -> usize {
        self.budget_tokens / self.group_size
    }
}

/// The decoder carries several residual streams and mixes them before each block and at the end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidualStreams {
    pub count: usize,
    /// Inner width of the low-rank mixer.
    pub low_rank: usize,
}

/// The hashed n-gram lookup table (the reference's per-layer embedding, PLE).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NgramConfig {
    /// Zero-based decoder layers that add a lookup, ascending. The config counts them from one.
    /// Each layer has its own table, hash constants and head sizes.
    pub layers: Vec<usize>,
    /// Width of one token's lookup: every row it reads, concatenated.
    pub embed_dim: usize,
    /// Kernel of the depthwise convolution applied to the lookup. Its dilation is
    /// [`ngram_size`](Self::ngram_size).
    pub conv_kernel: usize,
    /// Longest n-gram hashed; the shortest is a bigram.
    pub ngram_size: usize,
    /// Independent hashes per n-gram length.
    pub heads_per_ngram: usize,
    /// The head sizes are the primes starting here.
    pub head_size_base: u64,
    /// The table's row count is padded up to a multiple of this.
    pub row_multiple: u64,
    /// Tensors the checkpoint splits one table into.
    pub shards: usize,
    pub seed: u64,
    /// Ends an n-gram context, and stands in for tokens before its start.
    pub end_of_text: u32,
    /// The model's token vocabulary, which bounds the hash multipliers.
    pub vocab_size: u64,
}

impl NgramConfig {
    /// Table rows one token reads.
    pub const fn rows_per_token(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Values in one table row.
    pub const fn row_width(&self) -> usize {
        self.embed_dim / self.rows_per_token()
    }
}

/// The multi-token-prediction head. Its layers are sparse-attention layers of the same geometry and
/// RoPE as the decoder's, without a lookup table. Whether a backend can run the declared count and
/// embedding layout is [`native_mtp_plan`](crate::native_mtp_plan)'s decision, as for Qwen3.5.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4Mtp {
    pub layers: usize,
    pub dedicated_embeddings: bool,
}

/// The activation of the Gated DeltaNet output gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputGate {
    Sigmoid,
    Silu,
}

impl Qwen4Moe {
    /// The Qwen4 settings of `config` (a whole `config.json`), or `None` for any other model.
    /// A `qwen4_moe` config with a value the reference does not define is an error naming the field
    /// and the value.
    pub fn from_config(config: &Value) -> Result<Option<Self>, String> {
        let text = config.get("text_config").unwrap_or(config);
        let named = |cfg: &Value| {
            matches!(
                cfg["model_type"].as_str(),
                Some("qwen4_moe" | "qwen4_moe_text")
            ) || cfg["architectures"].as_array().is_some_and(|names| {
                names
                    .iter()
                    .any(|name| name.as_str().is_some_and(|s| s.starts_with("Qwen4Moe")))
            })
        };
        if !named(config) && !named(text) {
            return Ok(None);
        }
        Fields(text).read(config).map(Some)
    }
}

/// Reads the language model's section of a `qwen4_moe` config.
struct Fields<'a>(&'a Value);

impl Fields<'_> {
    fn read(&self, config: &Value) -> Result<Qwen4Moe, String> {
        self.only("hidden_act", "silu")?;
        self.only("attention_bias", false)?;
        // The router's weights are always normalised over the chosen experts.
        self.only("norm_topk_prob", true)?;
        let hidden = self.positive("hidden_size")?;
        let layers = self.positive("num_hidden_layers")?;
        let attention_layers = self.attention_layers(layers)?;

        let head_dim = self.positive("head_dim")?;
        let rope = Fields(&self.0["rope_parameters"]);
        rope.only("rope_type", "default")?;
        rope.only("mrope_interleaved", true)?;
        let rotary = rope.0["partial_rotary_factor"]
            .as_f64()
            .ok_or_else(|| missing("rope_parameters.partial_rotary_factor"))?;
        let rotary_dim = (head_dim as f64 * rotary) as usize;

        let residual_streams = ResidualStreams {
            count: self.positive("hc_count")?,
            low_rank: self.positive("hc_lowrank")?,
        };
        if residual_streams.count < 2 {
            return Err(unsupported("hc_count", &self.0["hc_count"], "at least 2"));
        }

        Ok(Qwen4Moe {
            sparse_attention: self.sparse_attention(rotary_dim)?,
            residual_streams,
            ngram: self.ngram(hidden, &attention_layers)?,
            mtp: self.mtp()?,
            output_gate: self.output_gate()?,
            temporal_patch_size: vision_temporal_patch(config, hidden)?,
        })
    }

    fn output_gate(&self) -> Result<OutputGate, String> {
        match &self.0["output_gate_type"] {
            // The reference falls back to `hidden_act`, which is always `silu`.
            Value::Null => Ok(OutputGate::Silu),
            gate if gate == "silu" => Ok(OutputGate::Silu),
            gate if gate == "sigmoid" => Ok(OutputGate::Sigmoid),
            gate => Err(unsupported(
                "output_gate_type",
                gate,
                "\"sigmoid\" or \"silu\"",
            )),
        }
    }

    /// Which layers are attention layers. The backends place them by `full_attention_interval`, so
    /// an explicit list must say the same thing.
    fn attention_layers(&self, layers: usize) -> Result<Vec<bool>, String> {
        let interval = match &self.0["full_attention_interval"] {
            Value::Null => 4,
            _ => self.positive("full_attention_interval")?,
        };
        let expected: Vec<bool> = (1..=layers).map(|layer| layer % interval == 0).collect();
        if let Some(listed) = self.0.get("layer_types").filter(|v| !v.is_null()) {
            let listed = layer_kinds("layer_types", listed)?;
            if listed != expected {
                return Err(format!(
                    "qwen4_moe: layer_types does not place an attention layer after every {} of \
                     the {layers} layers, as full_attention_interval {interval} says",
                    interval - 1
                ));
            }
        }
        Ok(expected)
    }

    fn sparse_attention(&self, rotary_dim: usize) -> Result<SparseAttention, String> {
        let kv_heads = self.positive("indexer_kv_heads")?;
        if kv_heads != 1 {
            return Err(unsupported(
                "indexer_kv_heads",
                &self.0["indexer_kv_heads"],
                "1",
            ));
        }
        let sparse = SparseAttention {
            heads: self.positive("indexer_n_heads")?,
            head_dim: self.positive("indexer_head_dim")?,
            group_size: self.positive("indexer_compress_ratio")?,
            budget_tokens: self.positive("indexer_budget")?,
        };
        if !sparse.budget_tokens.is_multiple_of(sparse.group_size) {
            return Err(unsupported(
                "indexer_budget",
                &self.0["indexer_budget"],
                &format!("a multiple of indexer_compress_ratio {}", sparse.group_size),
            ));
        }
        if rotary_dim > sparse.head_dim {
            return Err(unsupported(
                "indexer_head_dim",
                &self.0["indexer_head_dim"],
                &format!("at least the {rotary_dim} rotary dimensions of an attention head"),
            ));
        }
        Ok(sparse)
    }

    fn ngram(&self, hidden: usize, attention_layers: &[bool]) -> Result<NgramConfig, String> {
        let end_of_text = match &self.0["eos_token_id"] {
            Value::Array(ids) => ids.first().unwrap_or(&Value::Null),
            id => id,
        };
        let ngram = NgramConfig {
            layers: self.lookup_layers(attention_layers)?,
            embed_dim: match &self.0["ple_embed_dim"] {
                Value::Null => hidden,
                _ => self.positive("ple_embed_dim")?,
            },
            conv_kernel: self.positive("ple_conv_kernel_size")?,
            ngram_size: self.positive("ngram_size")?,
            heads_per_ngram: self.positive("heads_per_ngram")?,
            head_size_base: self.positive("ngram_vocab_size_base")? as u64,
            row_multiple: self.positive("make_ngram_vocab_size_divisible_by")? as u64,
            shards: self.positive("split_ngram_parts")?,
            seed: match &self.0["seed"] {
                Value::Null => DEFAULT_HASH_SEED,
                seed => seed
                    .as_u64()
                    .ok_or_else(|| unsupported("seed", seed, "a non-negative integer"))?,
            },
            end_of_text: end_of_text
                .as_u64()
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| {
                    unsupported("eos_token_id", &self.0["eos_token_id"], "a token id")
                })?,
            vocab_size: self.positive("vocab_size")? as u64,
        };
        if ngram.ngram_size < 2 {
            return Err(unsupported(
                "ngram_size",
                &self.0["ngram_size"],
                "at least 2",
            ));
        }
        if !ngram.embed_dim.is_multiple_of(ngram.rows_per_token()) {
            return Err(unsupported(
                "ple_embed_dim",
                &Value::from(ngram.embed_dim),
                &format!("a multiple of the {} n-gram heads", ngram.rows_per_token()),
            ));
        }
        Ok(ngram)
    }

    fn lookup_layers(&self, attention_layers: &[bool]) -> Result<Vec<usize>, String> {
        let field = &self.0["ple_layer_ids"];
        let refuse = |wanted: &str| unsupported("ple_layer_ids", field, wanted);
        let ids = field
            .as_array()
            .filter(|ids| !ids.is_empty())
            .ok_or_else(|| refuse("a list of layers counted from 1"))?;
        let mut layers = Vec::with_capacity(ids.len());
        for id in ids {
            let layer = id
                .as_u64()
                .and_then(|id| usize::try_from(id).ok()?.checked_sub(1))
                .filter(|&layer| layer < attention_layers.len())
                .ok_or_else(|| {
                    refuse(&format!(
                        "layers counted from 1 to {}",
                        attention_layers.len()
                    ))
                })?;
            if attention_layers[layer] {
                return Err(refuse("linear_attention layers only"));
            }
            layers.push(layer);
        }
        layers.sort_unstable();
        layers.dedup();
        Ok(layers)
    }

    fn mtp(&self) -> Result<Option<Qwen4Mtp>, String> {
        // Transformers renames both fields when it saves a checkpoint, and drops the `mtp` object.
        let count = match &self.0["mtp_num_hidden_layers"] {
            Value::Null => &self.0["num_mtp_layers"],
            count => count,
        };
        let layers = match count {
            Value::Null => 0,
            count => count
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| unsupported("mtp_num_hidden_layers", count, "a layer count"))?,
        };
        if layers == 0 {
            return Ok(None);
        }
        let mtp = &self.0["mtp"];
        let head = Fields(mtp);
        head.only("num_hidden_layers", layers)?;
        // The head is built from the decoder's own layers and shares their RoPE.
        if mtp["rope_theta"].as_f64() != self.0["rope_parameters"]["rope_theta"].as_f64() {
            head.only(
                "rope_theta",
                self.0["rope_parameters"]["rope_theta"].clone(),
            )?;
        }
        if !mtp["mtp_use_hidden_state_from_layer"].is_null() {
            return Err(unsupported(
                "mtp_use_hidden_state_from_layer",
                &mtp["mtp_use_hidden_state_from_layer"],
                "null, which takes the decoder's last layer",
            ));
        }
        let kinds = match &mtp["layer_types"] {
            Value::Null => &self.0["mtp_layer_types"],
            kinds => kinds,
        };
        if !kinds.is_null() && layer_kinds("mtp.layer_types", kinds)? != vec![true; layers] {
            return Err(unsupported(
                "mtp.layer_types",
                kinds,
                "full_attention for every head layer",
            ));
        }
        Ok(Some(Qwen4Mtp {
            layers,
            dedicated_embeddings: self.0["mtp_use_dedicated_embeddings"] == true,
        }))
    }

    /// `name` must be `expected` or absent.
    fn only(&self, name: &str, expected: impl Into<Value>) -> Result<(), String> {
        let expected = expected.into();
        match &self.0[name] {
            Value::Null => Ok(()),
            value if *value == expected => Ok(()),
            value => Err(unsupported(name, value, &expected.to_string())),
        }
    }

    fn positive(&self, name: &str) -> Result<usize, String> {
        match &self.0[name] {
            Value::Null => Err(missing(name)),
            value => value
                .as_u64()
                .filter(|n| *n > 0)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| unsupported(name, value, "a positive integer")),
        }
    }
}

/// Which of the listed layers are attention layers. Transformers writes the same layers as
/// `indexed_attention` when it saves the model.
fn layer_kinds(name: &str, listed: &Value) -> Result<Vec<bool>, String> {
    listed
        .as_array()
        .ok_or_else(|| missing(name))?
        .iter()
        .map(|kind| match kind.as_str() {
            Some("linear_attention") => Ok(false),
            Some("full_attention" | "indexed_attention") => Ok(true),
            _ => Err(unsupported(
                name,
                kind,
                "linear_attention or full_attention",
            )),
        })
        .collect()
}

fn vision_temporal_patch(config: &Value, hidden: usize) -> Result<usize, String> {
    let Some(vision) = config.get("vision_config").filter(|v| v.is_object()) else {
        return Ok(2);
    };
    let layers = &vision["deepstack_visual_indexes"];
    if layers.as_array().is_some_and(|layers| !layers.is_empty()) {
        return Err(unsupported(
            "vision_config.deepstack_visual_indexes",
            layers,
            "an empty list",
        ));
    }
    if vision["out_hidden_size"].as_u64() != Some(hidden as u64) {
        return Err(unsupported(
            "vision_config.out_hidden_size",
            &vision["out_hidden_size"],
            &format!("the decoder's hidden_size {hidden}"),
        ));
    }
    Fields(vision).positive("temporal_patch_size")
}

fn unsupported(name: &str, value: &Value, wanted: &str) -> String {
    format!("qwen4_moe: unsupported {name} {value} (expected {wanted})")
}

fn missing(name: &str) -> String {
    format!("qwen4_moe: config.json is missing {name}")
}

#[cfg(test)]
mod tests;
