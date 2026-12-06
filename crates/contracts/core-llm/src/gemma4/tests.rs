use serde_json::{json, Map, Value};

use super::*;
use crate::capabilities::TextLlmCapabilities;
use crate::message::{Content, ImageRef, Message, Role, VideoRef};
use crate::model_config::Architecture;
use crate::request::{ReasoningEffort, TextLlmRequest};
use crate::template::{ChatTemplate, PromptSegment, RenderOptions};
use crate::tokenizer::Tokenizer;
use crate::tool::{ToolCall, ToolSpec};

const GOOGLE_31B_CONFIG: &str =
    include_str!("../../../../llm/testdata/gemma4/google_31b_config.json");
const GOOGLE_26B_CONFIG: &str =
    include_str!("../../../../llm/testdata/gemma4/google_26b_config.json");
const HUIHUI_31B_CONFIG: &str =
    include_str!("../../../../llm/testdata/gemma4/huihui_31b_config.json");
const HUIHUI_26B_CONFIG: &str =
    include_str!("../../../../llm/testdata/gemma4/huihui_26b_config.json");
const UNIFIED_12B_CONFIG: &str =
    include_str!("../../../../llm/testdata/gemma4/gemma4_unified_config.json");
const CHAT_GOLDENS: &str = include_str!("../../../../llm/testdata/gemma4/chat_goldens.json");
const REDUCED_TOKENIZER: &str =
    include_str!("../../../../llm/testdata/gemma4/tokenizer_reduced.json");
const TINY_31B_CONFIG: &str = include_str!("../../../../llm/testdata/gemma4/tiny_31b/config.json");
const TINY_26B_MOE_CONFIG: &str =
    include_str!("../../../../llm/testdata/gemma4/tiny_26b_moe/config.json");
const TINY_TOKENIZER: &str = include_str!("../../../../llm/testdata/gemma4/tiny_tokenizer.json");

#[test]
fn parses_all_four_published_gemma4_configs_into_one_descriptor() {
    for (name, raw, is_moe) in [
        ("google/gemma-4-31B-it", GOOGLE_31B_CONFIG, false),
        (
            "huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2",
            HUIHUI_31B_CONFIG,
            false,
        ),
        ("google/gemma-4-26B-A4B-it", GOOGLE_26B_CONFIG, true),
        (
            "huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated",
            HUIHUI_26B_CONFIG,
            true,
        ),
    ] {
        let json: Value = serde_json::from_str(raw).expect(name);
        assert_eq!(
            Architecture::from_config(&json).unwrap(),
            Architecture::Gemma4
        );

        let desc = Gemma4Descriptor::from_json(&json)
            .unwrap_or_else(|e| panic!("{name}: must parse: {e}"))
            .unwrap_or_else(|| panic!("{name}: expected Some(Gemma4Descriptor)"));

        assert_eq!(desc.decoder.vocab_size, 262_144, "{name}");
        assert_eq!(desc.decoder.max_position_embeddings, 262_144, "{name}");
        assert!(desc.decoder.tie_word_embeddings, "{name}");
        assert_eq!(desc.decoder.final_logit_softcapping, Some(30.0), "{name}");
        assert_eq!(desc.decoder.rms_norm_eps, 1e-6, "{name}");
        assert_eq!(desc.decoder.sliding.head_dim, 256, "{name}");
        assert_eq!(desc.decoder.sliding.rope_theta, 10_000.0, "{name}");
        assert_eq!(desc.decoder.sliding.rope_type, RopeType::Default, "{name}");
        assert_eq!(desc.decoder.sliding.sliding_window, Some(1024), "{name}");
        assert!(!desc.decoder.sliding.k_eq_v, "{name}");
        assert_eq!(desc.decoder.full.head_dim, 512, "{name}");
        assert_eq!(desc.decoder.full.rope_theta, 1_000_000.0, "{name}");
        assert_eq!(
            desc.decoder.full.rope_type,
            RopeType::Proportional,
            "{name}"
        );
        assert_eq!(desc.decoder.full.partial_rotary_factor, 0.25, "{name}");
        assert!(desc.decoder.full.k_eq_v, "{name}");
        assert_eq!(
            desc.decoder.bidirectional,
            Some(BidirectionalAttention::Vision),
            "{name}"
        );
        assert_eq!(desc.decoder.num_kv_shared_layers, 0, "{name}");
        assert!(!desc.decoder.use_double_wide_mlp, "{name}");

        if is_moe {
            assert_eq!(desc.decoder.hidden_size, 2816, "{name}");
            assert_eq!(desc.decoder.intermediate_size, 2112, "{name}");
            assert_eq!(desc.decoder.num_hidden_layers, 30, "{name}");
            assert_eq!(desc.decoder.num_attention_heads, 16, "{name}");
            assert_eq!(desc.decoder.sliding.num_kv_heads, 8, "{name}");
            assert_eq!(desc.decoder.full.num_kv_heads, 2, "{name}");
            assert_eq!(
                desc.moe,
                Some(Gemma4MoeConfig {
                    num_experts: 128,
                    top_k_experts: 8,
                    moe_intermediate_size: 704,
                }),
                "{name}"
            );
        } else {
            assert_eq!(desc.decoder.hidden_size, 5376, "{name}");
            assert_eq!(desc.decoder.intermediate_size, 21504, "{name}");
            assert_eq!(desc.decoder.num_hidden_layers, 60, "{name}");
            assert_eq!(desc.decoder.num_attention_heads, 32, "{name}");
            assert_eq!(desc.decoder.sliding.num_kv_heads, 16, "{name}");
            assert_eq!(desc.decoder.full.num_kv_heads, 4, "{name}");
            assert_eq!(desc.moe, None, "{name}");
        }

        let vision = desc.vision.as_ref().expect("gemma4_vision present");
        assert_eq!(vision.hidden_size, 1152, "{name}");
        assert_eq!(vision.intermediate_size, 4304, "{name}");
        assert_eq!(vision.num_hidden_layers, 27, "{name}");
        assert_eq!(vision.num_attention_heads, 16, "{name}");
        assert_eq!(vision.num_key_value_heads, 16, "{name}");
        assert_eq!(vision.head_dim, 72, "{name}");
        assert_eq!(vision.patch_size, 16, "{name}");
        assert_eq!(vision.pooling_kernel_size, 3, "{name}");
        assert_eq!(vision.patch_pixels(), 48, "{name}");
        assert_eq!(vision.position_embedding_size, 10240, "{name}");
        assert_eq!(
            vision.default_output_length,
            ImageSoftTokenBudget::B280,
            "{name}"
        );
        assert!(vision.standardize, "{name}");
        assert_eq!(vision.rope_type, Gemma4VisionRopeType::Default, "{name}");
        assert_eq!(vision.rope_theta, 100.0, "{name}");
        assert_eq!(
            vision.supported_budgets(),
            ImageSoftTokenBudget::SUPPORTED.to_vec(),
            "{name}"
        );

        assert_eq!(desc.tokens.boi_token_id, Some(255_999));
        assert_eq!(desc.tokens.image_token_id, Some(258_880));
        assert_eq!(desc.tokens.eoi_token_id, Some(258_882));
        assert_eq!(desc.tokens.video_token_id, Some(258_884));
        assert_eq!(desc.tokens.eos_token_ids, vec![1, 106]);

        let g4_cfg = desc.to_gemma4_config();
        assert_eq!(g4_cfg.moe, desc.moe);
        assert_eq!(g4_cfg.vision, desc.vision);
    }

    // Identical upstream vs abliterated configs yield equal descriptors.
    let g31 = Gemma4Descriptor::from_json(&serde_json::from_str(GOOGLE_31B_CONFIG).unwrap())
        .unwrap()
        .unwrap();
    let h31 = Gemma4Descriptor::from_json(&serde_json::from_str(HUIHUI_31B_CONFIG).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(g31, h31);

    let g26 = Gemma4Descriptor::from_json(&serde_json::from_str(GOOGLE_26B_CONFIG).unwrap())
        .unwrap()
        .unwrap();
    let h26 = Gemma4Descriptor::from_json(&serde_json::from_str(HUIHUI_26B_CONFIG).unwrap())
        .unwrap()
        .unwrap();
    assert_eq!(g26, h26);
}

#[test]
fn non_gemma4_and_unified_configs_return_none() {
    let unified: Value = serde_json::from_str(UNIFIED_12B_CONFIG).unwrap();
    assert_eq!(Gemma4Descriptor::from_json(&unified), Ok(None));
    assert_eq!(
        Gemma4Descriptor::from_json(&json!({ "model_type": "llama" })),
        Ok(None)
    );
}

#[test]
fn unsupported_config_values_are_refused_by_name() {
    let base_31b: Value = serde_json::from_str(GOOGLE_31B_CONFIG).unwrap();
    let base_26b: Value = serde_json::from_str(GOOGLE_26B_CONFIG).unwrap();

    type Mutation<'a> = (&'a str, &'a Value, Box<dyn Fn(&mut Value)>);
    let mutations: Vec<Mutation<'_>> = vec![
        (
            "hidden_size_per_layer_input",
            &base_31b,
            Box::new(|v| v["text_config"]["hidden_size_per_layer_input"] = json!(256)),
        ),
        (
            "audio_config",
            &base_31b,
            Box::new(|v| v["audio_config"] = json!({"model_type": "gemma4_audio"})),
        ),
        (
            "use_clipped_linears",
            &base_31b,
            Box::new(|v| v["vision_config"]["use_clipped_linears"] = json!(true)),
        ),
        (
            "vision_config.model_type",
            &base_31b,
            Box::new(|v| v["vision_config"]["model_type"] = json!("gemma4_unified_vision")),
        ),
        (
            "default_output_length",
            &base_31b,
            Box::new(|v| v["vision_config"]["default_output_length"] = json!(256)),
        ),
        (
            "vision_soft_tokens_per_image",
            &base_31b,
            Box::new(|v| v["vision_soft_tokens_per_image"] = json!(560)),
        ),
        (
            "position_embedding_size",
            &base_31b,
            Box::new(|v| v["vision_config"]["position_embedding_size"] = json!(1024)),
        ),
        (
            "vision_config.attention_bias",
            &base_31b,
            Box::new(|v| v["vision_config"]["attention_bias"] = json!(true)),
        ),
        (
            "vision_config.hidden_activation",
            &base_31b,
            Box::new(|v| v["vision_config"]["hidden_activation"] = json!("silu")),
        ),
        (
            "vision_config.global_head_dim",
            &base_31b,
            Box::new(|v| v["vision_config"]["global_head_dim"] = json!(64)),
        ),
        (
            "vision_config.rope_parameters.rope_type",
            &base_31b,
            Box::new(|v| {
                v["vision_config"]["rope_parameters"]["rope_type"] = json!("proportional")
            }),
        ),
        (
            "vision_config.rope_parameters.factor",
            &base_31b,
            Box::new(|v| v["vision_config"]["rope_parameters"]["factor"] = json!(2.0)),
        ),
        (
            "attention_bias",
            &base_31b,
            Box::new(|v| v["text_config"]["attention_bias"] = json!(true)),
        ),
        (
            "hidden_activation",
            &base_31b,
            Box::new(|v| v["text_config"]["hidden_activation"] = json!("silu")),
        ),
        (
            "attn_logit_softcapping",
            &base_31b,
            Box::new(|v| v["text_config"]["attn_logit_softcapping"] = json!(50.0)),
        ),
        (
            "use_bidirectional_attention",
            &base_31b,
            Box::new(|v| v["text_config"]["use_bidirectional_attention"] = json!("causal")),
        ),
        (
            "layer_types",
            &base_31b,
            Box::new(|v| v["text_config"]["layer_types"][0] = json!("linear_attention")),
        ),
        (
            "layer_types",
            &base_31b,
            Box::new(|v| v["text_config"]["layer_types"] = json!(["full_attention"])),
        ),
        (
            "num_kv_shared_layers",
            &base_31b,
            Box::new(|v| v["text_config"]["num_kv_shared_layers"] = json!(61)),
        ),
        (
            "rope_parameters.sliding_attention.rope_type",
            &base_31b,
            Box::new(|v| {
                v["text_config"]["rope_parameters"]["sliding_attention"]["rope_type"] =
                    json!("yarn")
            }),
        ),
        (
            "rope_parameters.sliding_attention.factor",
            &base_31b,
            Box::new(|v| {
                v["text_config"]["rope_parameters"]["sliding_attention"]["factor"] = json!(2.0)
            }),
        ),
        (
            "rope_parameters.full_attention.partial_rotary_factor",
            &base_31b,
            Box::new(|v| {
                v["text_config"]["rope_parameters"]["full_attention"]["partial_rotary_factor"] =
                    json!(1.5)
            }),
        ),
        (
            "enable_moe_block",
            &base_31b,
            Box::new(|v| v["text_config"]["enable_moe_block"] = json!("yes")),
        ),
        (
            "num_experts",
            &base_31b,
            Box::new(|v| v["text_config"]["num_experts"] = json!(16)),
        ),
        (
            "top_k_experts",
            &base_26b,
            Box::new(|v| v["text_config"]["top_k_experts"] = json!(256)),
        ),
        (
            "moe_intermediate_size",
            &base_26b,
            Box::new(|v| {
                v["text_config"]
                    .as_object_mut()
                    .unwrap()
                    .remove("moe_intermediate_size");
            }),
        ),
        (
            "num_experts_per_tok",
            &base_26b,
            Box::new(|v| v["text_config"]["num_experts_per_tok"] = json!(8)),
        ),
        (
            "video_token_id",
            &base_31b,
            Box::new(|v| {
                v.as_object_mut().unwrap().remove("video_token_id");
            }),
        ),
    ];

    for (expected_name, base, mutate) in mutations {
        let mut cfg = base.clone();
        mutate(&mut cfg);
        let err = Gemma4Descriptor::from_json(&cfg)
            .expect_err(&format!("mutation for `{expected_name}` must fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(expected_name),
            "refusal for `{expected_name}` must name the field, got: {msg}"
        );
    }
}

#[test]
fn image_soft_token_budget_accepts_only_reference_values() {
    for raw in [70, 140, 280, 560, 1120] {
        let b = ImageSoftTokenBudget::try_new(raw).unwrap();
        assert_eq!(b.tokens(), raw);
        assert_eq!(b.as_usize(), raw as usize);
        assert_eq!(raw.to_string().parse::<ImageSoftTokenBudget>().unwrap(), b);
        let roundtrip: ImageSoftTokenBudget =
            serde_json::from_str(&serde_json::to_string(&b).unwrap()).unwrap();
        assert_eq!(roundtrip, b);
    }
    for invalid in [0, 69, 100, 256, 281, 512, 1121] {
        let err = ImageSoftTokenBudget::try_new(invalid).unwrap_err();
        assert!(matches!(err, Error::InvalidRequest(_)));
        assert!(err.to_string().contains("image_soft_token_budget"));
        assert!(err.to_string().contains(&invalid.to_string()));
        assert!(serde_json::from_str::<ImageSoftTokenBudget>(&invalid.to_string()).is_err());
    }

    let mut caps = TextLlmCapabilities {
        supports_vision: true,
        image_soft_token_budgets: ImageSoftTokenBudget::SUPPORTED.to_vec(),
        ..Default::default()
    };
    for budget in ImageSoftTokenBudget::SUPPORTED {
        let req = TextLlmRequest {
            messages: vec![Message::user("hi")],
            max_new_tokens: 8,
            image_soft_token_budget: Some(budget),
            ..Default::default()
        };
        caps.validate_request("gemma4-test", &req).unwrap();
    }
    caps.image_soft_token_budgets = vec![ImageSoftTokenBudget::B280];
    let bad_req = TextLlmRequest {
        messages: vec![Message::user("hi")],
        max_new_tokens: 8,
        image_soft_token_budget: Some(ImageSoftTokenBudget::B1120),
        ..Default::default()
    };
    let err = caps.validate_request("gemma4-test", &bad_req).unwrap_err();
    assert!(matches!(err, Error::InvalidRequest(_)));
    assert!(err.to_string().contains("1120"));

    caps.image_soft_token_budgets.clear();
    let err = caps.validate_request("gemma4-test", &bad_req).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)));

    // Even if a descriptor still has budgets populated, `!supports_vision` refuses overrides.
    caps.supports_vision = false;
    caps.image_soft_token_budgets = ImageSoftTokenBudget::SUPPORTED.to_vec();
    let err = caps.validate_request("gemma4-test", &bad_req).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)));
}

fn parse_golden_tools(raw: &[Value]) -> Vec<ToolSpec> {
    raw.iter()
        .map(|entry| {
            let func = &entry["function"];
            ToolSpec::new(
                func["name"].as_str().unwrap(),
                func["description"].as_str().unwrap(),
                func["parameters"].clone(),
            )
        })
        .collect()
}

fn parse_golden_messages(raw: &[Value]) -> Vec<Message> {
    let dummy_img = || ImageRef::new(1, 1, vec![0, 0, 0]).unwrap();
    let dummy_vid = || VideoRef::new(vec![dummy_img()], vec![0.0]).unwrap();
    raw.iter()
        .map(|m| {
            let role = match m["role"].as_str().unwrap() {
                "system" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                "tool" => Role::Tool,
                other => panic!("unexpected golden role `{other}`"),
            };
            let content = match &m["content"] {
                Value::String(s) => vec![Content::text(s.as_str())],
                Value::Array(arr) => arr
                    .iter()
                    .map(|part| match part["type"].as_str().unwrap() {
                        "text" => Content::text(part["text"].as_str().unwrap()),
                        "image" => Content::Image(dummy_img()),
                        "video" => Content::Video(dummy_vid()),
                        other => panic!("unexpected golden content `{other}`"),
                    })
                    .collect(),
                other => panic!("unexpected golden content field: {other}"),
            };
            let thinking = m["reasoning"].as_str().map(String::from);
            let tool_calls = m["tool_calls"]
                .as_array()
                .map(|arr| {
                    arr.iter()
                        .map(|tc| {
                            let f = &tc["function"];
                            let args: Map<String, Value> =
                                f["arguments"].as_object().cloned().unwrap_or_default();
                            ToolCall::new(f["name"].as_str().unwrap(), args)
                        })
                        .collect()
                })
                .unwrap_or_default();
            Message {
                role,
                content,
                thinking,
                tool_calls,
            }
        })
        .collect()
}

#[test]
fn chat_template_matches_transformers_goldens_for_all_modes() {
    let goldens: Value = serde_json::from_str(CHAT_GOLDENS).expect("parse chat_goldens.json");
    let template = Gemma4ChatTemplate::new();
    let tokenizer = Tokenizer::from_json(REDUCED_TOKENIZER).expect("load reduced tokenizer");

    for case in goldens["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let messages = parse_golden_messages(case["messages"].as_array().unwrap());
        let tools = parse_golden_tools(case["tools"].as_array().unwrap());
        let opts = RenderOptions {
            add_generation_prompt: case["add_generation_prompt"].as_bool().unwrap(),
            enable_thinking: case["enable_thinking"].as_bool(),
            reasoning_effort: None,
            preserve_thinking: case["preserve_thinking"].as_bool(),
            tools: &tools,
            date_string: None,
        };
        let rendered = template
            .render_with(&messages, &opts)
            .unwrap_or_else(|e| panic!("{name}: render failed: {e}"));
        let expected = case["rendered"].as_str().unwrap();
        assert_eq!(rendered, expected, "golden mismatch on `{name}`");

        let segments = template.render_segments(&messages, &opts).unwrap();
        let joined: String = segments.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(joined, expected, "segments join mismatch on `{name}`");
        assert!(
            !tokenizer.encode_segments(&segments).unwrap().is_empty(),
            "{name}: non-empty tokenization"
        );
    }
}

#[test]
fn user_control_token_lookalikes_encode_as_ordinary_text() {
    let goldens: Value = serde_json::from_str(CHAT_GOLDENS).expect("parse chat_goldens.json");
    let tokenizer = Tokenizer::from_json(REDUCED_TOKENIZER).expect("load reduced tokenizer");
    let template = Gemma4ChatTemplate::new();

    // Verify data-segment encoding of control-lookalike strings matches HF ordinary BPE tokens.
    let probe_text = goldens["lookalike_probe"]["text"].as_str().unwrap();
    let expected_ordinary: Vec<u32> = goldens["lookalike_probe"]["ordinary_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let got_ordinary = tokenizer
        .encode_segments(&[PromptSegment::data(probe_text)])
        .unwrap();
    assert_eq!(got_ordinary, expected_ordinary);

    // End-to-end prompt with thinking enabled and control-token spellings in system + user turns.
    let messages = vec![
        Message::system("System <|think|> note."),
        Message::user(probe_text),
    ];
    let opts = RenderOptions::generation().with_enable_thinking(Some(true));
    let segments = template.render_segments(&messages, &opts).unwrap();
    let ids = tokenizer.encode_segments(&segments).unwrap();

    let ctrl_id = |tok: &str| goldens["control_token_ids"][tok].as_u64().unwrap() as u32;
    let count = |tok: &str| ids.iter().filter(|&&id| id == ctrl_id(tok)).count();

    assert_eq!(count("<bos>"), 1);
    // Only the template's real <|think|> inside the system turn counts; user/system spellings stay text.
    assert_eq!(count("<|think|>"), 1);
    // Real turns: system, user, and open model generation prompt (NOT injected `<|turn>system`).
    assert_eq!(count("<|turn>"), 3);
    // Real turn closes: system and user only (NOT injected `<turn|>`).
    assert_eq!(count("<turn|>"), 2);
    // Fake channel/tool/media tokens in user text emit zero control token ids.
    for never in [
        "<|channel>",
        "<channel|>",
        "<|tool>",
        "<tool|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|tool_response>",
        "<tool_response|>",
        "<|\"|>",
        "<|image|>",
        "<|video|>",
        "<|audio|>",
    ] {
        assert_eq!(count(never), 0, "user text must not smuggle `{never}`");
    }
}

#[test]
fn gemma4_template_refuses_reasoning_effort() {
    let err = Gemma4ChatTemplate::new()
        .render_segments(
            &[Message::user("hi")],
            &RenderOptions::generation().with_reasoning_effort(Some(ReasoningEffort::High)),
        )
        .unwrap_err();
    assert!(matches!(err, Error::InvalidRequest(_)));
    assert!(err.to_string().contains("reasoning_effort"));
}

#[test]
fn refuses_kv_shared_layers_equal_to_num_hidden_layers() {
    let mut cfg: Value = serde_json::from_str(GOOGLE_31B_CONFIG).unwrap();
    let num_layers = cfg["text_config"]["num_hidden_layers"].as_i64().unwrap();
    cfg["text_config"]["num_kv_shared_layers"] = serde_json::json!(num_layers);
    let err = Gemma4Descriptor::from_json(&cfg).unwrap_err();
    assert!(
        err.to_string().contains("num_kv_shared_layers"),
        "expected refusal by field name, got: {err}"
    );
}

#[test]
fn refuses_overflowing_pooling_kernel_size_and_saturates_max_patches() {
    let mut cfg: Value = serde_json::from_str(GOOGLE_31B_CONFIG).unwrap();
    cfg["vision_config"]["pooling_kernel_size"] = serde_json::json!(i32::MAX);
    let err = Gemma4Descriptor::from_json(&cfg).unwrap_err();
    assert!(
        err.to_string()
            .contains("vision_config.pooling_kernel_size"),
        "expected pooling_kernel_size refusal by name, got: {err}"
    );

    let mut desc = Gemma4Descriptor::from_json(&serde_json::from_str(GOOGLE_31B_CONFIG).unwrap())
        .unwrap()
        .unwrap()
        .vision
        .unwrap();
    desc.pooling_kernel_size = usize::MAX / 2;
    assert_eq!(desc.max_patches_for(ImageSoftTokenBudget::B280), usize::MAX);
    assert_eq!(desc.patch_pixels(), usize::MAX);
}

#[test]
fn refuses_unknown_vision_rope_parameters_by_name() {
    let mut cfg: Value = serde_json::from_str(GOOGLE_31B_CONFIG).unwrap();
    cfg["vision_config"]["rope_parameters"]["mystery_scale"] = serde_json::json!(2.0);
    let err = Gemma4Descriptor::from_json(&cfg).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("vision_config.rope_parameters.mystery_scale"),
        "unexpected error: {msg}"
    );
}

#[test]
fn gemma4_tool_parameters_without_type_closes_braces_cleanly() {
    let tool = ToolSpec::new(
        "search",
        "Find items",
        serde_json::json!({
            "properties": {
                "query": {"type": "string"}
            },
            "required": ["query"]
        }),
    );
    let prompt = Gemma4ChatTemplate::new()
        .render_with(
            &[Message::user("find cats")],
            &RenderOptions::generation().with_tools(&[tool]),
        )
        .unwrap();
    assert!(
        prompt.contains(
            "<|tool>declaration:search{description:<|\"|>Find items<|\"|>,parameters:{properties:{query:{type:<|\"|>STRING<|\"|>}},required:[<|\"|>query<|\"|>]}}<tool|>"
        ),
        "unexpected declaration rendering: {prompt}"
    );
}

#[test]
fn gemma4_tool_response_and_tool_call_with_content_handle_turn_boundaries() {
    // Assistant emits tool_call -> Role::Tool follows -> same assistant message also has content:
    // closing `<turn|>` and starting a fresh `<|turn>model\n` must occur cleanly without emitting
    // `<|channel>thought\n` directly after `<turn|>\n`.
    let call = ToolCall::new("ping", serde_json::Map::new());
    let mut asst_with_content = Message::assistant("Done checking.");
    asst_with_content.tool_calls = vec![call.clone()];
    let messages_tr_and_content = [
        Message::user("hi"),
        asst_with_content,
        Message::text(Role::Tool, "pong"),
    ];
    let rendered_on = Gemma4ChatTemplate::new()
        .render_with(
            &messages_tr_and_content,
            &RenderOptions::generation().with_enable_thinking(Some(true)),
        )
        .unwrap();
    assert_eq!(
        rendered_on,
        "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>user\nhi<turn|>\n<|turn>model\n<|tool_call>call:ping{}<tool_call|><|tool_response>response:ping{value:<|\"|>pong<|\"|>}<tool_response|>Done checking.<turn|>\n<|turn>model\n"
    );
    let rendered_off = Gemma4ChatTemplate::new()
        .render_with(
            &messages_tr_and_content,
            &RenderOptions::generation().with_enable_thinking(Some(false)),
        )
        .unwrap();
    assert_eq!(
        rendered_off,
        "<bos><|turn>user\nhi<turn|>\n<|turn>model\n<|tool_call>call:ping{}<tool_call|><|tool_response>response:ping{value:<|\"|>pong<|\"|>}<tool_response|>Done checking.<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
    );

    // Assistant has tool_call AND content, with no tool response: do not leave `<|tool_response>`
    // dangling open after content.
    let mut call_and_text = Message::assistant("I'll ping later.");
    call_and_text.tool_calls = vec![call];
    let rendered_call_text = Gemma4ChatTemplate::new()
        .render_with(
            &[Message::user("hi"), call_and_text],
            &RenderOptions::generation().with_enable_thinking(Some(true)),
        )
        .unwrap();
    assert!(
        !rendered_call_text.ends_with("<|tool_response>"),
        "must not leave <|tool_response> open after content: {rendered_call_text}"
    );
    assert!(rendered_call_text.ends_with("I'll ping later.<turn|>\n<|turn>model\n"));
}

#[test]
fn gemma4_tokenizer_preserves_reply_markers_when_skipping_special_tokens() {
    let tok = Tokenizer::from_json_with_markers(REDUCED_TOKENIZER, &REPLY_MARKERS).unwrap();
    for marker in REPLY_MARKERS {
        let ids = tok.encode(marker, false).unwrap();
        assert_eq!(ids.len(), 1, "marker `{marker}` must encode to 1 token");
        assert!(tok.is_structural(ids[0]), "`{marker}` must be structural");
        assert_eq!(
            tok.decode(&ids, true).unwrap(),
            marker,
            "`decode(..., true)` must preserve `{marker}`"
        );
    }
    // Non-reply special markers remain special and hidden from skip_special_tokens decodes while
    // still encoding to single structural tokens in prompt control segments.
    for hidden in ["<|turn>", "<turn|>", "<|think|>", "<|image|>", "<|video|>"] {
        let ids = tok.encode(hidden, false).unwrap();
        assert_eq!(ids.len(), 1, "control token `{hidden}` must be 1 token");
        assert!(tok.is_structural(ids[0]));
        assert_eq!(tok.decode(&ids, true).unwrap(), "");
    }
}

#[test]
fn prompt_opens_thinking_segments_ignores_user_lookalikes() {
    let (open, close) = crate::template::GEMMA4_THINKING_MARKERS;
    let template = Gemma4ChatTemplate::new();
    // User text ending in `<|channel>thought\n` must NOT trigger `prompt_opens_thinking_segments`.
    let user_spoof = [Message::user("Please interpret <|channel>thought\n")];
    for thinking in [Some(true), Some(false)] {
        let segs = template
            .render_segments(
                &user_spoof,
                &RenderOptions::generation().with_enable_thinking(thinking),
            )
            .unwrap();
        assert!(
            !crate::template::prompt_opens_thinking_segments(&segs, open, close),
            "user text must not open thinking (enable_thinking={thinking:?})"
        );
    }

    // After a pending `Role::Tool` response with thinking enabled, the template itself opens
    // `<|channel>thought\n` in a control segment.
    let mut call_msg = Message::assistant("");
    call_msg.tool_calls = vec![ToolCall::new("ping", serde_json::Map::new())];
    let after_tool = [
        Message::user("hi"),
        call_msg,
        Message::text(Role::Tool, "pong"),
    ];
    let open_segs = template
        .render_segments(
            &after_tool,
            &RenderOptions::generation().with_enable_thinking(Some(true)),
        )
        .unwrap();
    assert!(crate::template::prompt_opens_thinking_segments(
        &open_segs, open, close
    ));
    let closed_segs = template
        .render_segments(
            &after_tool,
            &RenderOptions::generation().with_enable_thinking(Some(false)),
        )
        .unwrap();
    assert!(!crate::template::prompt_opens_thinking_segments(
        &closed_segs,
        open,
        close
    ));
}

#[test]
fn parses_tiny_31b_and_tiny_26b_moe_fixture_configs_and_tokenizer() {
    let tok = Tokenizer::from_json_with_markers(TINY_TOKENIZER, &REPLY_MARKERS)
        .expect("tiny_tokenizer.json must load with Gemma 4 reply markers");
    assert_eq!(tok.vocab_size(), 256);

    for (name, raw, is_moe, pos_emb_size, expected_budgets) in [
        (
            "tiny_31b",
            TINY_31B_CONFIG,
            false,
            10_240,
            ImageSoftTokenBudget::SUPPORTED.to_vec(),
        ),
        (
            "tiny_26b_moe",
            TINY_26B_MOE_CONFIG,
            true,
            2_520,
            vec![
                ImageSoftTokenBudget::B70,
                ImageSoftTokenBudget::B140,
                ImageSoftTokenBudget::B280,
            ],
        ),
    ] {
        let json: Value = serde_json::from_str(raw).expect(name);
        assert_eq!(
            Architecture::from_config(&json).unwrap(),
            Architecture::Gemma4,
            "{name}"
        );
        let desc = Gemma4Descriptor::from_json(&json)
            .unwrap_or_else(|e| panic!("{name}: {e}"))
            .unwrap_or_else(|| panic!("{name}: expected Some(Gemma4Descriptor)"));

        assert_eq!(desc.decoder.hidden_size, 64, "{name}");
        assert_eq!(desc.decoder.num_hidden_layers, 6, "{name}");
        assert_eq!(desc.decoder.vocab_size, 256, "{name}");
        assert_eq!(desc.decoder.sliding.sliding_window, Some(1024), "{name}");
        assert_eq!(
            desc.decoder.bidirectional,
            Some(BidirectionalAttention::Vision),
            "{name}"
        );
        assert!(desc.decoder.full.k_eq_v, "{name}");
        assert_eq!(desc.decoder.final_logit_softcapping, Some(30.0), "{name}");
        assert_eq!(desc.tokens.boi_token_id, Some(249), "{name}");
        assert_eq!(desc.tokens.image_token_id, Some(250), "{name}");
        assert_eq!(desc.tokens.eoi_token_id, Some(251), "{name}");
        assert_eq!(desc.tokens.video_token_id, Some(252), "{name}");
        assert_eq!(desc.tokens.eos_token_ids, vec![1, 106], "{name}");

        if is_moe {
            assert_eq!(
                desc.moe,
                Some(Gemma4MoeConfig {
                    num_experts: 16,
                    top_k_experts: 8,
                    moe_intermediate_size: 16,
                }),
                "{name}"
            );
        } else {
            assert_eq!(desc.moe, None, "{name}");
        }

        let vision = desc.vision.as_ref().expect("gemma4_vision");
        assert_eq!(vision.patch_size, 16, "{name}");
        assert_eq!(vision.pooling_kernel_size, 3, "{name}");
        assert_eq!(vision.position_embedding_size, pos_emb_size, "{name}");
        assert!(vision.standardize, "{name}");
        assert_eq!(vision.supported_budgets(), expected_budgets, "{name}");
    }
}
