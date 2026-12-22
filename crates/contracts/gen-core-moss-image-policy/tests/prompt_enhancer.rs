use gen_core_moss_image_policy::*;
use serde_json::json;

#[test]
fn defaults_are_comfy_moss_text_generate_settings() {
    let enhancer = MossPromptEnhancer::default();
    assert!(enhancer.sampling && !enhancer.thinking);
    assert_eq!(
        (enhancer.top_k, enhancer.top_p, enhancer.min_p),
        (
            MOSS_PROMPT_ENHANCER_TOP_K,
            MOSS_PROMPT_ENHANCER_TOP_P,
            MOSS_PROMPT_ENHANCER_MIN_P
        )
    );
    assert_eq!(
        (MOSS_PROMPT_ENHANCER_TOP_K, MOSS_PROMPT_ENHANCER_TOP_P),
        (64, 0.95)
    );
    assert_eq!(MOSS_PROMPT_ENHANCER_MIN_P, 0.05);
    assert_eq!(MOSS_PROMPT_ENHANCER_TEMPERATURE, 0.7);
    assert_eq!(MOSS_PROMPT_ENHANCER_MAX_TOKENS, 4096);
    assert_eq!(
        (enhancer.repetition_penalty, enhancer.presence_penalty),
        (1.0, 0.0)
    );
    assert_eq!(
        enhancer.effective_system_prompt(),
        Some(MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT)
    );
    enhancer.validate().unwrap();
}

#[test]
fn wire_is_sparse_strict_and_round_trips() {
    // An empty object is the defaults; unknown knobs are refused, never ignored.
    let empty: MossPromptEnhancer = serde_json::from_value(json!({})).unwrap();
    assert_eq!(empty, MossPromptEnhancer::default());
    assert!(serde_json::from_value::<MossPromptEnhancer>(json!({"top_q": 1})).is_err());
    let wire = serde_json::to_value(MossPromptEnhancer::default()).unwrap();
    assert!(wire.get("captions").is_none() && wire.get("system_prompt").is_none());

    let options: MossImageOptions = serde_json::from_value(json!({
        "prompt_enhancer": {
            "captions": ["A recorded caption."],
            "system_prompt": "",
            "sampling": false,
            "top_k": 0,
            "seed": 11,
            "thinking": true
        }
    }))
    .unwrap();
    let enhancer = options.prompt_enhancer.clone().unwrap();
    assert_eq!(enhancer.captions, vec!["A recorded caption.".to_owned()]);
    assert_eq!(
        enhancer.effective_system_prompt(),
        None,
        "empty = no system turn"
    );
    assert_eq!((enhancer.seed, enhancer.top_k), (Some(11), 0));
    let back: MossImageOptions =
        serde_json::from_value(serde_json::to_value(&options).unwrap()).unwrap();
    assert_eq!(back, options);
    // Options without an enhancer keep their old wire shape.
    let plain = serde_json::to_value(MossImageOptions::default()).unwrap();
    assert!(plain.get("prompt_enhancer").is_none());
}

#[test]
fn only_structural_limits_are_refused() {
    let with = |f: fn(&mut MossPromptEnhancer)| {
        let mut enhancer = MossPromptEnhancer::default();
        f(&mut enhancer);
        enhancer
    };
    // Every value inside the structural limits is the user's to try.
    for ok in [
        with(|e| e.top_p = 0.0),
        with(|e| e.top_p = 1.0),
        with(|e| e.min_p = 1.0),
        with(|e| e.top_k = 100_000),
        with(|e| e.repetition_penalty = 3.0),
        with(|e| e.presence_penalty = -2.0),
        with(|e| e.system_prompt = Some("Write a haiku.".into())),
    ] {
        ok.validate().unwrap();
    }
    for bad in [
        with(|e| e.top_p = 1.01),
        with(|e| e.min_p = -0.01),
        with(|e| e.repetition_penalty = 0.0),
        with(|e| e.presence_penalty = f32::NAN),
        with(|e| e.captions = vec!["   ".into()]),
    ] {
        assert!(bad.validate().is_err(), "{bad:?}");
    }
}
