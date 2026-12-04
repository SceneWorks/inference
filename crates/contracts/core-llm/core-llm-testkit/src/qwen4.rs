//! The tensors of a Qwen4 checkpoint, made from its config: snapshots of the published sizes whose
//! files are all header, for tests of what a backend charges for a checkpoint nobody can download
//! in a test.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::Path;

use core_llm::qwen4::{NgramHasher, Qwen4Moe};
use serde_json::{json, Value};

/// The safetensors dtype and shape of every tensor, by name.
pub type TensorShapes = BTreeMap<String, (&'static str, Vec<usize>)>;

/// The tensors of the checkpoint `config` describes, in the published layout.
pub fn tensor_shapes(config: &Value) -> TensorShapes {
    let qwen4 = Qwen4Moe::from_config(config).unwrap().unwrap();
    let text = &config["text_config"];
    let field = |section: &Value, name: &str| -> usize {
        let value = section[name].as_u64();
        value.unwrap_or_else(|| panic!("{name} in the config")) as usize
    };
    let dim = |name| field(text, name);
    let (hidden, streams) = (dim("hidden_size"), dim("hc_count"));
    let wide = hidden * streams;
    let mut all = TensorShapes::new();
    let mut put = |name: String, shape: &[usize]| {
        // The lookup's hash constants are the only integers.
        let constant = name.contains(".ple_embedding.") && !name.ends_with(".weight");
        let dtype = if constant { "I64" } else { "BF16" };
        all.insert(name, (dtype, shape.to_vec()));
    };

    let mixer = |put: &mut dyn FnMut(String, &[usize]), stem: &str, injects: bool| {
        let rank = dim("hc_lowrank");
        put(format!("{stem}.hc_norm.weight"), &[wide]);
        put(
            format!("{stem}.input_mix_weight_down.weight"),
            &[rank, wide],
        );
        put(format!("{stem}.input_mix_weight_up.weight"), &[wide, rank]);
        if injects {
            put(
                format!("{stem}.block_inject_weight.weight"),
                &[streams, wide],
            );
        }
    };
    let layer = |put: &mut dyn FnMut(String, &[usize]), stem: &str, attends: bool| {
        if attends {
            let (heads, kv) = (dim("num_attention_heads"), dim("num_key_value_heads"));
            let head = dim("head_dim");
            let attn = format!("{stem}.self_attn");
            put(format!("{attn}.q_proj.weight"), &[2 * heads * head, hidden]);
            put(format!("{attn}.k_proj.weight"), &[kv * head, hidden]);
            put(format!("{attn}.v_proj.weight"), &[kv * head, hidden]);
            put(format!("{attn}.o_proj.weight"), &[hidden, heads * head]);
            put(format!("{attn}.q_norm.weight"), &[head]);
            put(format!("{attn}.k_norm.weight"), &[head]);
            let index = dim("indexer_head_dim");
            let index_heads = dim("indexer_n_heads") + dim("indexer_kv_heads");
            let indexer = format!("{attn}.indexer");
            put(
                format!("{indexer}.index_qk_proj.weight"),
                &[index_heads * index, hidden],
            );
            put(format!("{indexer}.q_layernorm.weight"), &[index]);
            put(format!("{indexer}.k_layernorm.weight"), &[index]);
        } else {
            let keys = dim("linear_num_key_heads") * dim("linear_key_head_dim");
            let heads = dim("linear_num_value_heads");
            let values = heads * dim("linear_value_head_dim");
            let attn = format!("{stem}.linear_attn");
            let mixed = 2 * keys + values;
            put(format!("{attn}.in_proj_qkv.weight"), &[mixed, hidden]);
            put(format!("{attn}.in_proj_z.weight"), &[values, hidden]);
            put(format!("{attn}.in_proj_a.weight"), &[heads, hidden]);
            put(format!("{attn}.in_proj_b.weight"), &[heads, hidden]);
            let kernel = dim("linear_conv_kernel_dim");
            put(format!("{attn}.conv1d.weight"), &[mixed, 1, kernel]);
            put(
                format!("{attn}.norm.weight"),
                &[dim("linear_value_head_dim")],
            );
            put(format!("{attn}.out_proj.weight"), &[hidden, values]);
            put(format!("{attn}.A_log"), &[heads]);
            put(format!("{attn}.dt_bias"), &[heads]);
        }
        mixer(put, &format!("{stem}.attn_hyper_connection"), true);
        mixer(put, &format!("{stem}.mlp_hyper_connection"), true);
        let (experts, inner) = (dim("num_experts"), dim("moe_intermediate_size"));
        let shared = dim("shared_expert_intermediate_size");
        let mlp = format!("{stem}.mlp");
        put(
            format!("{mlp}.experts.gate_up_proj"),
            &[experts, 2 * inner, hidden],
        );
        put(
            format!("{mlp}.experts.down_proj"),
            &[experts, hidden, inner],
        );
        put(format!("{mlp}.gate.weight"), &[experts, hidden]);
        put(format!("{mlp}.shared_expert_gate.weight"), &[1, hidden]);
        put(
            format!("{mlp}.shared_expert.gate_proj.weight"),
            &[shared, hidden],
        );
        put(
            format!("{mlp}.shared_expert.up_proj.weight"),
            &[shared, hidden],
        );
        put(
            format!("{mlp}.shared_expert.down_proj.weight"),
            &[hidden, shared],
        );
    };

    let model = "model.language_model";
    let vocab = [dim("vocab_size"), hidden];
    put("lm_head.weight".into(), &vocab);
    put(format!("{model}.embed_tokens.weight"), &vocab);
    mixer(&mut put, &format!("{model}.hyper_connection_mixer"), false);
    for (i, kind) in text["layer_types"].as_array().unwrap().iter().enumerate() {
        layer(
            &mut put,
            &format!("{model}.layers.{i}"),
            kind == "full_attention",
        );
    }
    put("mtp.fc_embedding.weight".into(), &[hidden, hidden]);
    put("mtp.fc_hidden.weight".into(), &[hidden, hidden]);
    put("mtp.pre_fc_norm_embedding.weight".into(), &[hidden]);
    put("mtp.pre_fc_norm_hidden.weight".into(), &[wide]);
    mixer(&mut put, "mtp.hyper_connection_mixer", false);
    layer(&mut put, "mtp.layers.0", true);

    let vision = &config["vision_config"];
    let eye = |name| field(vision, name);
    let (width, inner) = (eye("hidden_size"), eye("intermediate_size"));
    let merged = width * eye("spatial_merge_size").pow(2);
    let mut project = |stem: String, rows: usize, shape: &[usize]| {
        put(format!("model.visual.{stem}.weight"), shape);
        put(format!("model.visual.{stem}.bias"), &[rows]);
    };
    for i in 0..eye("depth") {
        let block = format!("blocks.{i}");
        project(format!("{block}.attn.qkv"), 3 * width, &[3 * width, width]);
        project(format!("{block}.attn.proj"), width, &[width, width]);
        project(format!("{block}.mlp.linear_fc1"), inner, &[inner, width]);
        project(format!("{block}.mlp.linear_fc2"), width, &[width, inner]);
        project(format!("{block}.norm1"), width, &[width]);
        project(format!("{block}.norm2"), width, &[width]);
    }
    let patch = eye("patch_size");
    let (channels, frames) = (eye("in_channels"), eye("temporal_patch_size"));
    let kernel = [width, channels, frames, patch, patch];
    project("patch_embed.proj".into(), width, &kernel);
    project("merger.norm".into(), width, &[width]);
    project("merger.linear_fc1".into(), merged, &[merged, merged]);
    let out = eye("out_hidden_size");
    project("merger.linear_fc2".into(), out, &[out, merged]);
    put(
        "model.visual.pos_embed.weight".into(),
        &[eye("num_position_embeddings"), width],
    );

    for (table, decoder_layer) in qwen4.ngram.layers.iter().enumerate() {
        let heads = qwen4.ngram.rows_per_token();
        let embedding = qwen4.ngram.embed_dim;
        let ple = format!("{model}.layers.{}.ple", decoder_layer);
        for norm in ["norm_conv", "norm_key", "norm_query"] {
            put(format!("{ple}.{norm}.weight"), &[wide]);
        }
        let kernel = dim("ple_conv_kernel_size");
        put(format!("{ple}.conv1d.weight"), &[wide, 1, kernel]);
        put(format!("{ple}.key_proj.weight"), &[wide, embedding]);
        put(format!("{ple}.value_proj.weight"), &[hidden, embedding]);
        let rows = NgramHasher::new(&qwen4, table).table_rows() as usize;
        let parts = qwen4.ngram.shards;
        let per_shard = rows.div_ceil(parts);
        for shard in 0..parts {
            let name = format!("{ple}.ple_embedding.ngram_embedding.shard_{shard}.weight");
            let rows = per_shard.min(rows - shard * per_shard);
            put(name, &[rows, qwen4.ngram.row_width()]);
        }
        for (name, count) in [
            ("layer_multipliers", dim("ngram_size")),
            ("ngram_heads_offsets", heads),
            ("ngram_heads_vocab_sizes", heads),
        ] {
            put(format!("{ple}.ple_embedding.{name}"), &[count]);
        }
    }
    all
}

/// Bytes of a tensor of this dtype and shape.
pub fn tensor_bytes(dtype: &str, shape: &[usize]) -> u64 {
    let width = match dtype {
        "U8" => 1,
        "BF16" | "F16" => 2,
        "F32" | "U32" => 4,
        "I64" => 8,
        other => panic!("{other} is not a checkpoint dtype"),
    };
    shape.iter().map(|&d| d as u64).product::<u64>() * width
}

/// Write `tensors` into `dir` as a snapshot of `config` whose files hold headers only: the data is
/// a hole of the right size. Files are cut at `file_bytes`.
pub fn write_headers(dir: &Path, config: &Value, tensors: &TensorShapes, file_bytes: u64) {
    let mut files: Vec<(serde_json::Map<String, Value>, u64)> = vec![Default::default()];
    for (name, (dtype, shape)) in tensors {
        let bytes = tensor_bytes(dtype, shape);
        if files.last().unwrap().1 + bytes > file_bytes && files.last().unwrap().1 > 0 {
            files.push(Default::default());
        }
        let (header, end) = files.last_mut().unwrap();
        let entry = json!({"dtype": dtype, "shape": shape, "data_offsets": [*end, *end + bytes]});
        header.insert(name.clone(), entry);
        *end += bytes;
    }
    let count = files.len();
    let mut weight_map = serde_json::Map::new();
    for (i, (header, bytes)) in files.into_iter().enumerate() {
        let file = format!("model-{:05}-of-{count:05}.safetensors", i + 1);
        weight_map.extend(
            header
                .keys()
                .map(|name| (name.clone(), json!(file.clone()))),
        );
        let mut header = Value::Object(header).to_string().into_bytes();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut out = std::fs::File::create(dir.join(file)).unwrap();
        out.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        out.write_all(&header).unwrap();
        out.set_len(8 + header.len() as u64 + bytes).unwrap();
    }
    let index = json!({"metadata": {}, "weight_map": weight_map});
    std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(name: &str) -> Value {
        let path = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../llm/testdata/qwen4"
        ));
        serde_json::from_slice(&std::fs::read(path.join(name)).unwrap()).unwrap()
    }

    /// The names, dtypes and shapes are those of the tiny checkpoint, which transformers wrote, and
    /// the bytes of the published config are the `total_size` of its index.
    #[test]
    fn the_shapes_are_those_of_real_checkpoints() {
        let mut stored = TensorShapes::new();
        for part in 1..=3 {
            let file = format!(
                "{}/../../../llm/testdata/qwen4/tiny/model-{part:05}-of-00003.safetensors",
                env!("CARGO_MANIFEST_DIR")
            );
            let bytes = std::fs::read(file).unwrap();
            let end = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            let header: serde_json::Map<String, Value> =
                serde_json::from_slice(&bytes[8..end]).unwrap();
            for (name, entry) in header {
                if name == "__metadata__" {
                    continue;
                }
                let dtype = match entry["dtype"].as_str().unwrap() {
                    "BF16" => "BF16",
                    "I64" => "I64",
                    other => panic!("{other}"),
                };
                let shape = serde_json::from_value(entry["shape"].clone()).unwrap();
                stored.insert(name, (dtype, shape));
            }
        }
        let made = tensor_shapes(&config("tiny/config.json"));
        for (name, shape) in &stored {
            assert_eq!(made.get(name), Some(shape), "{name}");
        }
        assert_eq!(made.len(), stored.len());

        let published = tensor_shapes(&config("config.json"));
        let total: u64 = published.values().map(|(d, s)| tensor_bytes(d, s)).sum();
        assert_eq!(published.len(), 1466);
        assert_eq!(total, 113_646_523_896);
    }
}
