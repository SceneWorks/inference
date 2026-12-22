use super::*;

fn config() -> ModelConfig {
    ModelConfig::from_json(
        &serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap(),
    )
    .unwrap()
}

#[test]
fn glimmer_published_layout_and_block_capacity() {
    let cfg = config();
    assert_eq!(cfg.architecture, Architecture::Glimmer);
    assert_eq!(cfg.num_layers, 52);
    assert_eq!(cfg.num_heads, 32);
    assert_eq!((cfg.num_kv_heads, cfg.head_dim), (2, 128));
    assert_eq!(cfg.rope_theta, g::ROPE_THETA as f32);
    assert_eq!(cfg.final_logit_softcap, Some(20.));
    assert!(!cfg.tie_word_embeddings);
    let ctx = 1 << 20;
    assert_eq!(cfg.max_position_embeddings, ctx as i32);
    let layout =
        crate::models::llama::kv_layout_for_config(&cfg, DType::BF16, &vec![Device::Cpu; 52]);
    for (i, layer) in layout.layers.iter().enumerate() {
        assert_eq!(
            layer.as_ref().unwrap().retention,
            (i % 4 != 3).then_some((2048, GLIMMER_BLOCK))
        );
    }
    assert_eq!(layout.static_bytes(2048), 52 * 2048 * 1024);
    assert_eq!(
        layout.static_bytes(ctx),
        (13 * ctx + 39 * (2047 + GLIMMER_BLOCK)) * 1024
    );
    let desc = descriptor_for(&cfg, &Device::Cpu);
    let cap = desc.capabilities;
    assert!(
        cap.supports_vision
            && cap.supports_video
            && cap.supports_tools
            && cap.always_on_reasoning
            && cap.supports_reasoning_effort
            && !cap.supports_thinking
    );
    assert_eq!(cap.max_context_tokens, ctx);
}
