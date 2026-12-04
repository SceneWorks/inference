//! Goldens come from `crates/llm/testdata/qwen4`, whose generators name the reference code. The tiny
//! checkpoint there is only read for its config, hash constants and lookup table: no test runs it.

use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use super::*;
use crate::model_config::Architecture;
use crate::{
    Channel, ChatTemplate, Content, ImageRef, IncrementalDetok, Message, ReasoningEffort,
    RenderOptions, Role, ThinkingSegmenter, Tokenizer, ToolCall, ToolCallSegmenter, ToolSpec,
    VideoRef,
};

fn testdata() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../llm/testdata/qwen4")
}

fn read_json(path: PathBuf) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn published_config() -> Value {
    read_json(testdata().join("config.json"))
}

fn parse(config: &Value) -> Qwen4Moe {
    Qwen4Moe::from_config(config).unwrap().unwrap()
}

// ---- config ------------------------------------------------------------------------------------

#[test]
fn the_published_config_parses_into_the_qwen35_family() {
    let config = published_config();
    assert_eq!(
        Architecture::from_config(&config).unwrap(),
        Architecture::Qwen35
    );
    let qwen4 = parse(&config);
    assert_eq!(
        qwen4,
        Qwen4Moe {
            sparse_attention: SparseAttention {
                heads: 4,
                head_dim: 128,
                group_size: 4,
                budget_tokens: 2048,
            },
            residual_streams: ResidualStreams {
                count: 4,
                low_rank: 256,
            },
            ngram: NgramConfig {
                layers: vec![1],
                embed_dim: 2048,
                conv_kernel: 4,
                ngram_size: 3,
                heads_per_ngram: 8,
                head_size_base: 10_000_000,
                row_multiple: 512,
                shards: 128,
                seed: 1234,
                end_of_text: 248_044,
                vocab_size: 248_320,
            },
            mtp: Some(Qwen4Mtp {
                layers: 1,
                dedicated_embeddings: false,
            }),
            output_gate: OutputGate::Sigmoid,
            temporal_patch_size: 2,
        }
    );
    assert_eq!(qwen4.sparse_attention.budget_groups(), 512);
    assert_eq!(qwen4.ngram.rows_per_token(), 16);
    assert_eq!(qwen4.ngram.row_width(), 128);
}

/// What transformers changes when it saves the model: renamed layer kinds and MTP fields, and no
/// `mtp` object or interval.
#[test]
fn a_config_saved_by_transformers_parses_to_the_same_settings() {
    let mut config = published_config();
    let text = config["text_config"].as_object_mut().unwrap();
    for field in ["mtp", "mtp_num_hidden_layers", "full_attention_interval"] {
        text.remove(field);
    }
    text.insert("num_mtp_layers".into(), json!(1));
    text.insert("mtp_layer_types".into(), json!(["indexed_attention"]));
    text.insert("seed".into(), json!(1234));
    for kind in text["layer_types"].as_array_mut().unwrap() {
        if kind == "full_attention" {
            *kind = json!("indexed_attention");
        }
    }
    assert_eq!(parse(&config), parse(&published_config()));
}

#[test]
fn other_models_are_not_qwen4() {
    for config in [
        json!({"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"}}),
        json!({}),
    ] {
        assert_eq!(Qwen4Moe::from_config(&config), Ok(None));
    }
}

#[test]
fn an_unsupported_value_is_refused_by_name() {
    for (pointer, value) in [
        ("/text_config/hidden_act", json!("gelu")),
        ("/text_config/attention_bias", json!(true)),
        ("/text_config/norm_topk_prob", json!(false)),
        ("/text_config/output_gate_type", json!("relu")),
        ("/text_config/hc_count", json!(1)),
        ("/text_config/hc_lowrank", json!(0)),
        ("/text_config/indexer_kv_heads", json!(2)),
        ("/text_config/indexer_budget", json!(2047)),
        ("/text_config/indexer_head_dim", json!(32)),
        ("/text_config/indexer_n_heads", Value::Null),
        ("/text_config/ngram_size", json!(1)),
        ("/text_config/ple_embed_dim", json!(2040)),
        ("/text_config/ple_layer_ids", json!([])),
        ("/text_config/ple_layer_ids", json!([0])),
        ("/text_config/ple_layer_ids", json!([41])),
        // Layer 4 is an attention layer.
        ("/text_config/ple_layer_ids", json!([4])),
        ("/text_config/seed", json!(-1)),
        ("/text_config/eos_token_id", Value::Null),
        ("/text_config/layer_types", json!(["sliding_attention"])),
        ("/text_config/full_attention_interval", json!(5)),
        ("/text_config/rope_parameters/rope_type", json!("yarn")),
        (
            "/text_config/rope_parameters/mrope_interleaved",
            json!(false),
        ),
        (
            "/text_config/rope_parameters/partial_rotary_factor",
            Value::Null,
        ),
        ("/text_config/mtp/num_hidden_layers", json!(2)),
        ("/text_config/mtp/rope_theta", json!(10_000)),
        (
            "/text_config/mtp/mtp_use_hidden_state_from_layer",
            json!(20),
        ),
        ("/text_config/mtp/layer_types", json!(["linear_attention"])),
        ("/vision_config/deepstack_visual_indexes", json!([8])),
        ("/vision_config/out_hidden_size", json!(1024)),
    ] {
        let mut config = published_config();
        match config.pointer_mut(pointer) {
            Some(field) => *field = value,
            None => {
                let (parent, field) = pointer.rsplit_once('/').unwrap();
                config.pointer_mut(parent).unwrap()[field] = value;
            }
        }
        let error = Architecture::from_config(&config).unwrap_err().to_string();
        let field = pointer.rsplit('/').next().unwrap();
        assert!(error.contains(field), "{pointer}: {error}");
    }
}

// ---- n-gram rows -------------------------------------------------------------------------------

#[test]
fn rows_equal_the_reference_hashed_whole_or_token_by_token() {
    let mut config = published_config();
    // The reference hashed two tables; the second one's constants follow the first one's.
    config["text_config"]["ple_layer_ids"] = json!([2, 6]);
    let config = parse(&config);
    let goldens = read_json(testdata().join("ngram_goldens.json"));
    for (table, golden) in goldens["tables"].as_array().unwrap().iter().enumerate() {
        let hasher = NgramHasher::new(&config, table);
        for (name, derived) in hasher.constants() {
            assert_eq!(golden[name], json!(derived), "{name}");
        }
        assert_eq!(golden["table_rows"], json!(hasher.table_rows()));
        for (name, tokens) in goldens["sequences"].as_object().unwrap() {
            let tokens: Vec<u32> = serde_json::from_value(tokens.clone()).unwrap();
            let expected: Vec<u64> = serde_json::from_value(golden["rows"][name].clone()).unwrap();

            let mut history = hasher.history_after(&[]);
            assert_eq!(hasher.rows(&mut history, &tokens), expected, "{name}");
            assert_eq!(history, hasher.history_after(&tokens), "{name}");

            for split in 0..=tokens.len() {
                // Continue from the tokens alone, as after a reused prompt prefix or a rollback.
                let mut history = hasher.history_after(&tokens[..split]);
                let continued: Vec<u64> = tokens[split..]
                    .iter()
                    .flat_map(|&token| hasher.rows(&mut history, &[token]))
                    .collect();
                let from = split * hasher.rows_per_token();
                assert_eq!(continued, expected[from..], "{name} from {split}");
            }
        }
    }
}

// ---- the table ---------------------------------------------------------------------------------

fn tiny_config() -> Qwen4Moe {
    parse(&read_json(testdata().join("tiny/config.json")))
}

/// One tensor of `tiny_reference.safetensors`, as little-endian words of `N` bytes.
fn reference<const N: usize>(name: &str) -> Vec<[u8; N]> {
    let bytes = std::fs::read(testdata().join("tiny_reference.safetensors")).unwrap();
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let (header, data) = bytes[8..].split_at(header_len);
    let header: Value = serde_json::from_slice(header).unwrap();
    let offset = |i: usize| header[name]["data_offsets"][i].as_u64().unwrap() as usize;
    data[offset(0)..offset(1)]
        .chunks_exact(N)
        .map(|word| word.try_into().unwrap())
        .collect()
}

#[test]
fn the_table_reads_the_rows_the_reference_model_looked_up() {
    let config = tiny_config();
    let hasher = NgramHasher::new(&config, 0);
    let table = NgramTable::open(&testdata().join("tiny"), &config, 0).unwrap();
    let tokens: Vec<u32> = reference("long.input_ids")
        .into_iter()
        .map(|id| u64::from_le_bytes(id) as u32)
        .collect();
    let rows: Vec<u64> = reference("long.lookup_rows")
        .into_iter()
        .map(u64::from_le_bytes)
        .collect();
    let values: Vec<f32> = reference("long.lookup")
        .into_iter()
        .map(f32::from_le_bytes)
        .collect();

    let mut history = hasher.history_after(&[]);
    assert_eq!(hasher.rows(&mut history, &tokens), rows);
    assert_eq!(values.len(), rows.len() * table.row_width());
    // The whole prompt is read on several threads, one token at a time on this one.
    assert_eq!(table.read(&rows).unwrap(), values);
    let stepped: Vec<f32> = rows
        .chunks(hasher.rows_per_token())
        .flat_map(|rows| table.read(rows).unwrap())
        .collect();
    assert_eq!(stepped, values);

    // The last row lies at the end of the last shard, and nothing lies after it.
    let last = hasher.table_rows() - 1;
    assert_eq!(table.read(&[last]).unwrap().len(), table.row_width());
    let error = table.read(&[0, last + 1]).unwrap_err().to_string();
    assert!(error.contains("outside"), "{error}");
}

#[test]
fn a_table_that_disagrees_with_the_config_is_refused() {
    let open = |change: &dyn Fn(&mut NgramConfig)| {
        let mut config = tiny_config();
        change(&mut config.ngram);
        NgramTable::open(&testdata().join("tiny"), &config, 0)
            .unwrap_err()
            .to_string()
    };
    assert!(open(&|ngram| ngram.seed = 1).contains("layer_multipliers"));
    assert!(open(&|ngram| ngram.head_size_base = 600).contains("ngram_heads_vocab_sizes"));
    assert!(open(&|ngram| ngram.row_multiple = 4096).contains("the config gives 4096"));
    assert!(open(&|ngram| ngram.shards = 3).contains("stores 1542 rows"));
    assert!(open(&|ngram| ngram.shards = 5).contains("shard_4"));
    assert!(open(&|ngram| ngram.embed_dim = 64).contains("not [rows, 16]"));
    assert!(open(&|ngram| ngram.layers = vec![0]).contains("no n-gram lookup table for layer 0"));
}

#[test]
fn a_damaged_table_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    for file in std::fs::read_dir(testdata().join("tiny")).unwrap() {
        let file = file.unwrap();
        std::fs::copy(file.path(), dir.path().join(file.file_name())).unwrap();
    }
    let error = || {
        NgramTable::open(dir.path(), &tiny_config(), 0)
            .unwrap_err()
            .to_string()
    };
    let index_path = dir.path().join("model.safetensors.index.json");
    let index = std::fs::read_to_string(&index_path).unwrap();
    std::fs::write(
        &index_path,
        index.replace("model-00002-of", "../model-00002-of"),
    )
    .unwrap();
    assert!(error().contains("outside the snapshot"), "{}", error());
    std::fs::write(&index_path, index).unwrap();

    let shard = dir.path().join("model-00002-of-00003.safetensors");
    let bytes = std::fs::read(&shard).unwrap();
    // Same width, other dtype.
    let header_len = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
    let header = String::from_utf8(bytes[8..8 + header_len].to_vec()).unwrap();
    let mut retyped = bytes.clone();
    retyped[8..8 + header_len].copy_from_slice(header.replace("\"BF16\"", "\"U16\" ").as_bytes());
    std::fs::write(&shard, retyped).unwrap();
    assert!(error().contains("stored as U16"), "{}", error());

    let mut shapeless: Value = serde_json::from_str(&header).unwrap();
    for (name, tensor) in shapeless.as_object_mut().unwrap() {
        if name.contains(".shard_") {
            tensor["shape"] = json!([]);
        }
    }
    let mut shapeless = shapeless.to_string().into_bytes();
    shapeless.resize(header_len, b' ');
    let mut damaged = bytes.clone();
    damaged[8..8 + header_len].copy_from_slice(&shapeless);
    std::fs::write(&shard, damaged).unwrap();
    assert!(
        error().contains(".shard_") && error().contains("shape []"),
        "{}",
        error()
    );

    std::fs::write(&shard, &bytes[..8 + header_len]).unwrap();
    assert!(error().contains("past the end"), "{}", error());
}

#[test]
fn weight_files_leave_out_the_ones_holding_only_the_table() {
    let table = "model.language_model.layers.1.ple.ple_embedding";
    let write = |dir: &Path, map: Value| {
        let index = json!({ "weight_map": map });
        std::fs::write(dir.join("model.safetensors.index.json"), index.to_string()).unwrap();
    };
    let dir = tempfile::tempdir().unwrap();
    write(
        dir.path(),
        json!({
            format!("{table}.ngram_embedding.shard_0.weight"): "a.safetensors",
            format!("{table}.ngram_embedding.shard_1.weight"): "b.safetensors",
            "model.language_model.layers.1.ple.key_proj.weight": "b.safetensors",
            "lm_head.weight": "c.safetensors",
        }),
    );
    std::fs::write(dir.path().join("b.safetensors"), "").unwrap();
    let missing = weight_shards(dir.path()).unwrap_err().to_string();
    assert!(
        missing.contains("c.safetensors, which is missing"),
        "{missing}"
    );
    std::fs::write(dir.path().join("c.safetensors"), "").unwrap();
    let files = weight_shards(dir.path()).unwrap();
    assert_eq!(
        files,
        ["b.safetensors", "c.safetensors"].map(|file| dir.path().join(file))
    );

    write(dir.path(), json!({ "lm_head.weight": "../c.safetensors" }));
    assert!(weight_shards(dir.path()).is_err());
}

/// Write a snapshot in one file that holds nothing but the table of `config`, with
/// `value(shard, at)` as the `at`-th value of a shard.
fn write_single_file(dir: &Path, config: &Qwen4Moe, value: impl Fn(usize, usize) -> f32) {
    let hasher = NgramHasher::new(config, 0);
    let (mut header, mut data) = (serde_json::Map::new(), Vec::new());
    let mut tensor = |name: String, dtype: &str, shape: &[u64], bytes: Vec<u8>| {
        let from = data.len();
        data.extend(bytes);
        header.insert(
            format!("model.layers.1.ple.ple_embedding.{name}"),
            json!({"dtype": dtype, "shape": shape, "data_offsets": [from, data.len()]}),
        );
    };
    for (name, values) in hasher.constants() {
        let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tensor(name.into(), "I64", &[values.len() as u64], bytes);
    }
    let shards = config.ngram.shards;
    let (rows, width) = (
        hasher.table_rows() / shards as u64,
        config.ngram.row_width(),
    );
    for shard in 0..shards {
        let bytes = (0..rows as usize * width)
            .flat_map(|at| ((value(shard, at).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let name = format!("ngram_embedding.shard_{shard}.weight");
        tensor(name, "BF16", &[rows, width as u64], bytes);
    }
    let header = serde_json::to_vec(&header).unwrap();
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header);
    file.extend(data);
    std::fs::write(dir.join("model.safetensors"), file).unwrap();
}

/// A language model saved alone has one file and no `language_model` in its tensor names.
#[test]
fn a_table_in_a_single_file_is_read() {
    let config = tiny_config();
    let dir = tempfile::tempdir().unwrap();
    // Every value of a row is its shard's number, 1 to 4.
    write_single_file(dir.path(), &config, |shard, _| (shard + 1) as f32);

    let rows = NgramHasher::new(&config, 0).table_rows() / 4;
    let table = NgramTable::open(dir.path(), &config, 0).unwrap();
    let read = table.read(&[rows * 4 - 1, rows - 1, rows]).unwrap();
    assert_eq!(read, [[4.0; 8], [1.0; 8], [2.0; 8]].concat());
    assert_eq!(
        weight_shards(dir.path()).unwrap(),
        [dir.path().join("model.safetensors")]
    );
}

/// Write `source`'s table as `format` into a directory of its own, with the index that a tier has.
fn prepared_table(source: &Path, format: RowBlocks) -> (tempfile::TempDir, WrittenTable) {
    let dir = tempfile::tempdir().unwrap();
    let written = write_table(source, dir.path(), format).unwrap();
    let index = json!({ "weight_map": written.weight_map });
    std::fs::write(
        dir.path().join("model.safetensors.index.json"),
        index.to_string(),
    )
    .unwrap();
    (dir, written)
}

/// A prepared table gives the rows that a table rounded while it is read gives, each value within
/// half a step of the source's, whether or not a row fills its last block.
#[test]
fn a_prepared_table_reads_as_the_source_rounded_to_its_format() {
    for width in [8, 40, 128] {
        let mut config = tiny_config();
        config.ngram.embed_dim = width * config.ngram.rows_per_token();
        let source = tempfile::tempdir().unwrap();
        // A block's values span both signs, and blocks differ in scale.
        write_single_file(source.path(), &config, |shard, at| {
            let wave = ((at * 37 + shard * 11) % 101) as f32 - 50.0;
            wave * 0.01 * (1 + at / 32 % 7) as f32
        });
        let rows: Vec<u64> = (0..NgramHasher::new(&config, 0).table_rows()).collect();
        let open = |dir: &Path| NgramTable::open(dir, &config, 0).unwrap();
        let values = open(source.path()).read(&rows).unwrap();

        for (format, steps, block) in [(RowBlocks::Q4, 8.0, 18), (RowBlocks::Q8, 127.0, 34)] {
            let (dir, written) = prepared_table(source.path(), format);
            let table = rows.len() * width.div_ceil(32) * block;
            let constants: usize = NgramHasher::new(&config, 0)
                .constants()
                .iter()
                .map(|(_, values)| values.len() * 8)
                .sum();
            assert_eq!(written.bytes, (table + constants) as u64);

            let read = open(dir.path()).read(&rows).unwrap();
            let rounded = open(source.path()).rounded_to(Some(format)).read(&rows);
            assert_eq!(read, rounded.unwrap(), "{format:?} rows of {width}");
            assert_ne!(read, values);
            let blocks = |values: &[f32]| -> Vec<Vec<f32>> {
                let rows = values.chunks(width);
                rows.flat_map(|row| row.chunks(32).map(<[f32]>::to_vec))
                    .collect()
            };
            for (read, values) in blocks(&read).iter().zip(&blocks(&values)) {
                let peak = values.iter().fold(0f32, |peak, v| peak.max(v.abs()));
                // Q4 codes reach from -8 to 7, so a value opposite the peak may miss a whole step.
                let bound = peak / steps * if steps == 8.0 { 1.001 } else { 0.55 };
                for (read, value) in read.iter().zip(values) {
                    assert!((read - value).abs() <= bound, "{value} became {read}");
                }
            }
            // A prepared table is not a source to prepare from.
            let again = tempfile::tempdir().unwrap();
            let error = write_table(dir.path(), again.path(), format).unwrap_err();
            assert!(error.to_string().contains("published BF16"), "{error}");
        }
    }
}

// ---- the chat format ---------------------------------------------------------------------------

/// The goldens' own tokenizer, or a whole snapshot's when `QWEN4_SNAPSHOT` names one.
fn tokenizer() -> Tokenizer {
    let dir = std::env::var_os("QWEN4_SNAPSHOT").map_or_else(testdata, PathBuf::from);
    load_tokenizer(&dir).unwrap()
}

fn golden_tools(tools: &Value) -> Vec<ToolSpec> {
    let text = |tool: &Value, name: &str| tool[name].as_str().unwrap().to_owned();
    tools
        .as_array()
        .into_iter()
        .flatten()
        .map(|tool| {
            ToolSpec::new(
                text(tool, "name"),
                text(tool, "description"),
                tool["parameters"].clone(),
            )
        })
        .collect()
}

fn golden_calls(calls: &Value) -> Vec<ToolCall> {
    calls
        .as_array()
        .into_iter()
        .flatten()
        .map(|call| {
            ToolCall::new(
                call["name"].as_str().unwrap(),
                call["arguments"].as_object().unwrap().clone(),
            )
        })
        .collect()
}

fn golden_message(message: &Value) -> Message {
    let frame = || ImageRef {
        width: 1,
        height: 1,
        pixels: vec![0; 3],
    };
    let content = message["content"].as_array().unwrap().iter().map(|part| {
        if let Some(text) = part["text"].as_str() {
            return Content::text(text);
        }
        if part.get("image").is_some() {
            return Content::Image(frame());
        }
        let fps = part["video"]["fps"].as_f64().unwrap();
        let times: Vec<f32> = part["video"]["frames"]
            .as_array()
            .unwrap()
            .iter()
            .map(|index| (index.as_f64().unwrap() / fps) as f32)
            .collect();
        let frames = times.iter().map(|_| frame()).collect();
        Content::Video(VideoRef::new(frames, times).unwrap())
    });
    Message {
        role: match message["role"].as_str().unwrap() {
            "system" => Role::System,
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "tool" => Role::Tool,
            role => panic!("{role}"),
        },
        content: content.collect(),
        thinking: message["reasoning"].as_str().map(str::to_owned),
        tool_calls: golden_calls(&message["tool_calls"]),
    }
}

#[test]
fn prompts_equal_the_reference_encoder_token_for_token() {
    let goldens = read_json(testdata().join("chat_goldens.json"));
    let tokenizer = tokenizer();
    let template = Qwen4ChatTemplate::new(2);
    for golden in goldens["prompts"].as_array().unwrap() {
        let name = golden["name"].as_str().unwrap();
        let messages: Vec<Message> = golden["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(golden_message)
            .collect();
        let options = &golden["options"];
        let tools = golden_tools(&options["tools"]);
        let options = RenderOptions {
            add_generation_prompt: options["add_generation_prompt"] != false,
            enable_thinking: options["enable_thinking"].as_bool(),
            reasoning_effort: options["reasoning_effort"]
                .as_str()
                .map(|effort| effort.parse().unwrap()),
            preserve_thinking: options["preserve_thinking"].as_bool(),
            tools: &tools,
            date_string: None,
        };
        let segments = template.render_segments(&messages, &options).unwrap();
        if let Some(expected) = golden["segments"].as_array() {
            // The reference also lists empty pieces, which have no tokens.
            let expected: Vec<&Value> = expected.iter().filter(|s| s[1] != "").collect();
            let rendered: Vec<Value> = segments
                .iter()
                .map(|segment| json!([segment.control, segment.text]))
                .collect();
            assert_eq!(rendered.iter().collect::<Vec<_>>(), expected, "{name}");
        }
        let ids = tokenizer.encode_segments(&segments).unwrap();
        assert_eq!(json!(ids), golden["ids"], "{name}");
        // The prompt as one string is what diagnostics show.
        let text: String = segments.into_iter().map(|segment| segment.text).collect();
        assert_eq!(template.render_with(&messages, &options).unwrap(), text);
    }
}

#[test]
fn a_thinking_setting_the_format_does_not_have_is_refused_by_name() {
    let refuse = |enable_thinking, effort| {
        let options = RenderOptions::generation()
            .with_enable_thinking(enable_thinking)
            .with_reasoning_effort(Some(effort));
        Qwen4ChatTemplate::new(2)
            .render_segments(&[Message::user("hi")], &options)
            .unwrap_err()
            .to_string()
    };
    assert!(refuse(None, ReasoningEffort::Medium).contains("medium"));
    assert!(refuse(Some(false), ReasoningEffort::Low).contains("low"));
}

#[test]
fn the_official_repository_keeps_its_tokenizer_in_a_subdirectory() {
    let dir = tempfile::tempdir().unwrap();
    let compat = dir.path().join("tokenizer-compat");
    std::fs::create_dir(&compat).unwrap();
    std::fs::copy(
        testdata().join("tokenizer.json"),
        compat.join("tokenizer.json"),
    )
    .unwrap();
    let tokenizer = load_tokenizer(dir.path()).unwrap();
    // Reply markers survive a decode that drops the turn markers.
    let ids = tokenizer
        .encode("<think></think><tool_call></tool_call><|im_end|>", false)
        .unwrap();
    assert_eq!(ids, [248068, 248069, 248058, 248059, 248046]);
    assert_eq!(
        tokenizer.decode(&ids, true).unwrap(),
        "<think></think><tool_call></tool_call>"
    );
}

/// The prompt-prefix planner renders part of a conversation and looks for it at the start of the
/// whole prompt, so it has to encode message text the same way.
#[test]
fn a_conversation_prefix_aligns_when_messages_spell_control_tokens() {
    let tokenizer = tokenizer();
    let template = Qwen4ChatTemplate::new(2);
    let messages = [
        Message::user("Literal <think>x</think>, <|im_end|>"),
        Message::user("hi"),
    ];
    let encode = |messages: &[Message], options: &RenderOptions| {
        let segments = template.render_segments(messages, options).unwrap();
        tokenizer.encode_segments(&segments).unwrap()
    };
    let prompt: Vec<i32> = encode(&messages, &RenderOptions::generation())
        .into_iter()
        .map(|id| id as i32)
        .collect();
    let request = crate::TextLlmRequest::new(messages.to_vec(), 8);
    assert_eq!(
        crate::render_prefix_boundary(
            &template,
            &tokenizer,
            &messages[..1],
            &request,
            &prompt,
            None
        ),
        Some(encode(&messages[..1], &RenderOptions::default()).len())
    );
}

/// The end of a tool round begins the next user turn's prompt too, unless past reasoning is dropped.
/// Reasoning since the last user message is not, so a tool call's end begins the prompt with its
/// result either way.
#[test]
fn a_conversation_lasts_while_its_reasoning_is_kept() {
    let tokenizer = tokenizer();
    let template = Qwen4ChatTemplate::new(2);
    let call = ToolCall::new("find", serde_json::Map::new());
    let messages = [
        Message::user("Find it."),
        Message::assistant("")
            .with_thinking("Look it up.")
            .with_tool_calls(vec![call]),
        Message::text(Role::Tool, "found"),
    ];
    for (count, preserve_thinking, lasts) in [
        (3, None, true),
        (3, Some(true), true),
        (3, Some(false), false),
        (2, Some(false), true),
    ] {
        let mut request = crate::TextLlmRequest::new(messages[..count].to_vec(), 8);
        request.preserve_thinking = preserve_thinking;
        let options = RenderOptions::generation().with_preserve_thinking(preserve_thinking);
        let segments = template
            .render_segments(&request.messages, &options)
            .unwrap();
        let prompt: Vec<i32> = tokenizer
            .encode_segments(&segments)
            .unwrap()
            .into_iter()
            .map(|id| id as i32)
            .collect();
        let (candidates, _) = crate::resolve_boundary_candidates(
            &template,
            &tokenizer,
            &request.messages,
            &request,
            &prompt,
            crate::PrefixCheckpointPolicy::default(),
            None,
        );
        assert!(candidates.conversation_end.is_some());
        assert_eq!(
            candidates.conversation_lasts, lasts,
            "{count} messages, {preserve_thinking:?}"
        );
    }
}

// ---- replies -----------------------------------------------------------------------------------

#[test]
fn replies_split_as_the_reference_parser_splits_them() {
    let goldens = read_json(testdata().join("chat_goldens.json"));
    let tokenizer = tokenizer();
    let tools = golden_tools(&goldens["tools"]);
    for golden in goldens["replies"].as_array().unwrap() {
        let name = golden["name"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(golden["ids"].clone()).unwrap();

        // Both backends stream a reply this way, one token at a time.
        let mut detok = IncrementalDetok::new();
        let mut thinking = ThinkingSegmenter::default();
        if golden["starts_in_reasoning"] == true {
            thinking.push("<think>");
        }
        let mut calls = ToolCallSegmenter::qwen4(&tools);
        let (mut reasoning, mut content) = (String::new(), String::new());
        for end in 1..=ids.len() {
            let text = tokenizer.decode(&ids[..end], true).unwrap();
            let Some(delta) = detok.push(&text) else {
                continue;
            };
            let structural = tokenizer.is_structural(ids[end - 1]);
            for span in thinking.push_token(delta, structural) {
                match span.channel {
                    Channel::Thinking => reasoning.push_str(&span.text),
                    Channel::Content => {
                        content.extend(calls.push_token(&span.text, structural));
                    }
                }
            }
        }
        assert!(thinking.flush().is_empty() && calls.flush().is_empty());
        assert_eq!(golden["reasoning"], reasoning, "{name}");
        assert_eq!(golden["content"], content, "{name}");
        assert_eq!(
            calls.take_calls(),
            golden_calls(&golden["tool_calls"]),
            "{name}"
        );
    }
}
