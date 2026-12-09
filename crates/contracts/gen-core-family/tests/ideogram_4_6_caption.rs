use gen_core_family::ideogram_4_6::caption::{
    is_authored_json, parse_brief, parse_image_to_image_caption, parse_text_to_image_caption,
    verify_prompts, verify_raw_caption, CaptionError, CaptionIssuePolicy,
};
use serde_json::Value;

fn stable_diagnostics(message: &str) -> String {
    message
        .split('\n')
        .map(|line| {
            if line.starts_with("invalid JSON:") {
                "invalid JSON:"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn error_kind(error: CaptionError) -> &'static str {
    match error {
        CaptionError::MissingBrief => "missing-brief",
        CaptionError::MissingTextToImageCaption => "missing-t2i-caption",
        CaptionError::UnexpectedInstructionCaption => "unexpected-instruction-caption",
        CaptionError::MissingInstructionCaption => "missing-instruction-caption",
        CaptionError::InvalidMagicPromptJson(_) => "invalid-magic-prompt-json",
        CaptionError::InvalidGeneratedComposition => "invalid-generated-composition",
        CaptionError::InvalidGeneratedElements => "invalid-generated-elements",
        CaptionError::InvalidPrompt(_) => panic!("unexpected authored caption error: {error}"),
    }
}

#[test]
fn matches_pinned_python_oracle() {
    let fixtures: Value =
        serde_json::from_str(include_str!("fixtures/ideogram_4_6_caption_oracle.json")).unwrap();
    assert_eq!(
        fixtures["source_commit"],
        "8d4685de27e2ba222dee8c757842c923f4cbb67d"
    );
    let cases = fixtures["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 53);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let op = case["op"].as_str().unwrap();
        if op == "authored" {
            let prompts: Vec<&str> = case["inputs"]
                .as_array()
                .unwrap()
                .iter()
                .map(|value| value.as_str().unwrap())
                .collect();
            let warnings = verify_prompts(&prompts, CaptionIssuePolicy::Warn).unwrap();
            let rejection = verify_prompts(&prompts, CaptionIssuePolicy::default());
            assert_eq!(
                warnings.as_deref().map(stable_diagnostics).as_deref(),
                case["diagnostic"].as_str(),
                "{name}"
            );
            match warnings {
                Some(expected) => {
                    assert_eq!(rejection.unwrap_err().to_string(), expected, "{name}");
                }
                None => assert!(rejection.unwrap().is_none(), "{name}"),
            }
            continue;
        }
        let input = case["input"].as_str().unwrap();
        let observed = match op {
            "brief" => parse_brief(input),
            "final" => parse_text_to_image_caption(input),
            "edit" => parse_image_to_image_caption(input),
            _ => panic!("unknown operation {op} in {name}"),
        };
        if let Some(expected) = case["error"].as_str() {
            assert_eq!(error_kind(observed.unwrap_err()), expected, "{name}");
        } else {
            let output = observed.unwrap_or_else(|error| panic!("{name}: {error}"));
            assert_eq!(output, case["output"].as_str().unwrap(), "{name}");
            if let Some(issues) = case["issues"].as_array() {
                let expected = issues
                    .iter()
                    .map(|issue| issue.as_str().unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(verify_raw_caption(&output), expected, "{name}");
            }
        }
    }
}

#[test]
fn authored_detection_uses_trim_start_without_unwrapping() {
    for prompt in [" {bad", "\u{2003}{bad", "{", "\r\n{"] {
        assert!(is_authored_json(prompt), "{prompt:?}");
        assert!(verify_prompts(&[prompt], CaptionIssuePolicy::Reject).is_err());
    }
    let ordinary = [
        "",
        " `{` ",
        "  [{}",
        "I want {brackets}",
        "  ```json\n{}\n```",
    ];
    for prompt in ordinary {
        assert!(!is_authored_json(prompt), "{prompt:?}");
        assert!(verify_prompts(&[prompt], CaptionIssuePolicy::Reject)
            .unwrap()
            .is_none());
    }
}

#[test]
fn invalid_element_kind_is_a_schema_issue_even_for_unhashable_values() {
    let raw = r#"{"compositional_deconstruction":{"background":"","elements":[{"type":[]},{"type":{}}]}}"#;
    let issues = verify_raw_caption(raw);
    assert_eq!(issues.len(), 2);
    assert!(issues[0].starts_with("elements[0]: 'type' must be one of"));
    assert!(issues[1].starts_with("elements[1]: 'type' must be one of"));
}
