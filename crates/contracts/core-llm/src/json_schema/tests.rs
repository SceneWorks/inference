use super::*;
use serde_json::json;

const MAX_WS: usize = MAX_INSIGNIFICANT_WHITESPACE as usize;

fn schema(v: Value) -> JsonSchema {
    JsonSchema::compile(&v).unwrap()
}

pub(crate) fn fixture(name: &str) -> JsonSchema {
    let text = match name {
        "describer" => include_str!("fixtures/describer.schema.json"),
        "ideogram" => include_str!("fixtures/ideogram.schema.json"),
        "magic-prompt" => include_str!("fixtures/magic-prompt.schema.json"),
        "film-plan" => include_str!("fixtures/film-plan.schema.json"),
        "qwen-image-rewrite" => include_str!("fixtures/qwen-image-rewrite.schema.json"),
        other => panic!("no fixture {other}"),
    };
    let value: Value = serde_json::from_str(text).unwrap();
    JsonSchema::compile(&value).unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// `value` compact, pretty-printed at two and four spaces and with tabs, and with CRLF breaks.
/// The crate's `serde_json` keeps key order, so every form lists keys in schema order.
pub(crate) fn forms(value: &Value) -> Vec<String> {
    let indented = |indent: &[u8]| {
        let mut out = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(
            &mut out,
            serde_json::ser::PrettyFormatter::with_indent(indent),
        );
        serde::Serialize::serialize(value, &mut ser).unwrap();
        String::from_utf8(out).unwrap()
    };
    let four = indented(b"    ");
    vec![
        serde_json::to_string(value).unwrap(),
        indented(b"  "),
        indented(b"\t"),
        four.replace('\n', "\r\n"),
        format!("\n{four}\n"),
        four,
    ]
}

fn live(s: &SchemaState) -> usize {
    s.live().len()
}

fn t2i() -> JsonSchema {
    schema(json!({
        "type": "object",
        "properties": {
            "expanded_caption": {"type": "string"},
            "aspect_ratio": {"type": "string", "enum": ["1:1", "16:9", "21:9"]}
        },
        "required": ["expanded_caption", "aspect_ratio"],
        "additionalProperties": false
    }))
}

#[test]
fn the_t2i_reply_schema_accepts_its_document_compact_or_indented() {
    let s = t2i();
    assert!(s.accepts(r#"{"expanded_caption":"A cat, \"tabby\" é.","aspect_ratio":"16:9"}"#));
    assert!(s.accepts(r#"{"expanded_caption":"","aspect_ratio":"1:1"}"#));
    assert!(s.accepts(r#"{"expanded_caption": "A","aspect_ratio":"1:1"}"#));
    assert!(s.accepts(" {\n  \"expanded_caption\" : \"A\" ,\n  \"aspect_ratio\": \"1:1\"\n}\n"));
    for bad in [
        r#"{"aspect_ratio":"1:1","expanded_caption":"A"}"#,
        r#"{"expanded_caption":"A","aspect_ratio":"4:3"}"#,
        r#"{"expanded_caption":"A","aspect_ratio":"16:9","x":1}"#,
        r#"{"expanded_caption":"A"}"#,
        r#"{"expanded_caption":"A","aspect_ratio":" 1:1"}"#,
        r#"{"expanded_caption" "A","aspect_ratio":"1:1"}"#,
        r#"{ "expanded _caption":"A","aspect_ratio":"1:1"}"#,
        "```json\n{}",
        "Here is the caption",
        "{\"expanded_caption\":\"line\nbreak\",\"aspect_ratio\":\"1:1\"}",
        r#"{"expanded_caption":"bad \q","aspect_ratio":"1:1"}"#,
    ] {
        assert!(!s.accepts(bad), "{bad}");
    }
    // A complete document admits only bounded trailing whitespace.
    let done = s
        .advance(
            s.start(),
            r#"{"expanded_caption":"A","aspect_ratio":"1:1"}"#,
        )
        .unwrap();
    assert!(s.can_stop(done));
    assert!(s.advance(done, "x").is_none());
    let gap = s.advance(done, &" ".repeat(MAX_WS)).unwrap();
    assert!(s.can_stop(gap));
    assert!(s.advance(gap, "\n").is_none());
}

#[test]
fn enum_values_sharing_a_prefix_stay_open_until_the_closing_quote() {
    let s = t2i();
    let mid = s
        .advance(s.start(), r#"{"expanded_caption":"A","aspect_ratio":"1"#)
        .unwrap();
    assert!(!s.can_stop(mid));
    assert!(s.advance(mid, "6:9\"}").is_some_and(|x| s.can_stop(x)));
    assert!(s.advance(mid, ":1\"}").is_some_and(|x| s.can_stop(x)));
    assert!(s.advance(mid, "0").is_none());
}

#[test]
fn advance_is_piecewise_across_any_split() {
    let s = t2i();
    for doc in [
        r#"{"expanded_caption":"A \"q\" é","aspect_ratio":"21:9"}"#,
        "{\n  \"expanded_caption\": \"A \\u00e9\",\n  \"aspect_ratio\": \"21:9\"\n}",
    ] {
        for cut in 0..=doc.len() {
            if !doc.is_char_boundary(cut) {
                continue;
            }
            let half = s.advance(s.start(), &doc[..cut]).unwrap();
            assert!(
                s.advance(half, &doc[cut..]).is_some_and(|x| s.can_stop(x)),
                "{cut}"
            );
        }
    }
}

#[test]
fn patterns_match_anchored_regular_expressions() {
    let ratio = schema(json!({"type": "string", "pattern": "^0*[1-9][0-9]*:0*[1-9][0-9]*$"}));
    for ok in [r#""16:9""#, r#""1:1""#, r#""09:16""#, r#""1024:768""#] {
        assert!(ratio.accepts(ok), "{ok}");
    }
    for bad in [
        r#""0:9""#,
        r#""16 :9""#,
        r#""16:""#,
        r#""adaptive""#,
        r#""16:9:1""#,
        "16:9",
    ] {
        assert!(!ratio.accepts(bad), "{bad}");
    }
    let alt = schema(json!({"type": "string", "pattern": "^(ab|c)+[x-z]?\\d{2,3}$"}));
    for ok in [r#""ab12""#, r#""cabc123""#, r#""cz99""#] {
        assert!(alt.accepts(ok), "{ok}");
    }
    for bad in [r#""ab1""#, r#""12""#, r#""ab1234""#, r#""abx""#] {
        assert!(!alt.accepts(bad), "{bad}");
    }
    let neg = schema(json!({"type": "string", "pattern": "^[^a-c]{1,}$"}));
    assert!(neg.accepts(r#""xyz""#));
    assert!(!neg.accepts(r#""xbz""#));
    // A pattern string never admits a character JSON must escape.
    let any = schema(json!({"type": "string", "pattern": "^.*$"}));
    assert!(!any.accepts("\"a\\\"b\""));
}

#[test]
fn const_booleans_null_and_nested_objects_compile() {
    let s = schema(json!({
        "type": "object",
        "properties": {
            "ratio": {"const": "16:9"},
            "empty": {"type": "string", "const": ""},
            "ok": {"type": "boolean"},
            "none": {"type": "null"},
            "inner": {"type": "object", "properties": {}, "additionalProperties": false}
        },
        "required": ["ratio", "empty", "ok", "none", "inner"],
        "additionalProperties": false
    }));
    assert!(s.accepts(r#"{"ratio":"16:9","empty":"","ok":false,"none":null,"inner":{}}"#));
    assert!(s.accepts(r#"{"ratio":"16:9","empty":"","ok":true,"none":null,"inner":{ }}"#));
    assert!(!s.accepts(r#"{"ratio":"1:1","empty":"","ok":false,"none":null,"inner":{}}"#));
    assert!(!s.accepts(r#"{"ratio":"16:9","empty":"x","ok":false,"none":null,"inner":{}}"#));
    assert!(!s.accepts(r#"{"ratio":"16:9","empty":"","ok":fals,"none":null,"inner":{}}"#));
}

/// One required property among optional ones: every subset that keeps it, in schema order.
fn optional() -> JsonSchema {
    schema(json!({
        "type": "object",
        "properties": {
            "a": {"type": "string"},
            "b": {"type": "string"},
            "c": {"type": "string"},
            "d": {"type": "string"}
        },
        "required": ["b"],
        "additionalProperties": false
    }))
}

#[test]
fn optional_properties_may_be_skipped_with_correct_commas() {
    let s = optional();
    for ok in [
        json!({"b": "2"}),
        json!({"a": "1", "b": "2"}),
        json!({"b": "2", "d": "4"}),
        json!({"b": "2", "c": "3"}),
        json!({"a": "1", "b": "2", "c": "3", "d": "4"}),
    ] {
        for doc in forms(&ok) {
            assert!(s.accepts(&doc), "{doc}");
        }
    }
    for bad in [
        r#"{}"#,
        r#"{"a":"1"}"#,
        r#"{,"b":"2"}"#,
        r#"{"b":"2",}"#,
        r#"{"a":"1",}"#,
        r#"{"a":"1",,"b":"2"}"#,
        r#"{"b":"2""d":"4"}"#,
        r#"{"b":"2","a":"1"}"#,
        r#"{"b":"2","d":"4","c":"3"}"#,
        r#"{"b":"2","c":"3","c":"3"}"#,
        r#"{"b":"2","e":"5"}"#,
        r#"{"b" : "2" , }"#,
    ] {
        assert!(!s.accepts(bad), "{bad}");
    }
    // Before the required property, `}` is not a legal continuation; after it, it is.
    let before = s.advance(s.start(), r#"{"a":"1""#).unwrap();
    assert!(s.advance(before, "}").is_none());
    let after = s.advance(s.start(), r#"{"b":"2""#).unwrap();
    assert!(s.advance(after, "}").is_some_and(|x| s.can_stop(x)));
    // Every property optional: the empty object is a document.
    let open = schema(json!({
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "additionalProperties": false
    }));
    for doc in [
        "{}",
        "{ }",
        "{\n}",
        r#"{"b":1}"#,
        r#"{"a":"x","b":2}"#,
        r#"{"a":"x"}"#,
    ] {
        assert!(open.accepts(doc), "{doc}");
    }
    assert!(!open.accepts(r#"{"b":1,"a":"x"}"#));
}

/// The SW-F394 runaway: after a value, `,` then `"` must lead into one of the remaining schema
/// key names — never another `"`, a `,`, or a key of the model's own.
#[test]
fn the_comma_quote_trap_admits_only_the_remaining_key_names() {
    let s = fixture("describer");
    let opened = s.advance(s.start(), r#"{"description":"x",""#).unwrap();
    for key in [
        "style",
        "camera",
        "composition",
        "lighting",
        "environment",
        "pose",
    ] {
        assert!(s.advance(opened, key).is_some(), "{key}");
        assert!(s.advance(opened, &format!("{key}\":")).is_some(), "{key}");
    }
    for bad in [
        "\"",
        ",",
        ", ",
        "\", \"",
        "description",
        "x",
        " ",
        "\\",
        "Style",
        "styles\"",
    ] {
        assert!(s.advance(opened, bad).is_none(), "{bad:?}");
    }
    // The observed looping reply is refused at the second `"`'s follower.
    let runaway = "{\n  \"description\": \"A man, ... the neck.\",\n  \
                   \"style\": \"A digitally composed ... aesthetic.\",\", \"";
    assert!(s.advance(s.start(), runaway).is_none());
    let before = &runaway[..runaway.len() - 3];
    assert!(s.advance(s.start(), before).is_some());
    assert!(s.advance(s.start(), &format!("{before}\"")).is_none());
}

#[test]
fn arrays_honor_items_bounds_and_nesting() {
    let bbox = schema(json!({
        "type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4
    }));
    for ok in [
        "[0,0,500,500]",
        "[ 0, 0, 1, 1 ]",
        "[\n  -1,\n  2,\n  3,\n  4\n]",
    ] {
        assert!(bbox.accepts(ok), "{ok}");
    }
    for bad in [
        "[]",
        "[1,2,3]",
        "[1,2,3,4,5]",
        "[1,2,3,4,]",
        "[1.5,2,3,4]",
        "[,1,2,3,4]",
        "[1 2 3 4]",
    ] {
        assert!(!bbox.accepts(bad), "{bad}");
    }
    let full = bbox.advance(bbox.start(), "[1,2,3,4").unwrap();
    assert!(bbox.advance(full, ",").is_none());
    assert!(bbox.advance(full, "]").is_some());

    let strings = schema(json!({"type": "array", "items": {"type": "string"}}));
    for ok in ["[]", "[ ]", r#"["a"]"#, r#"["a", "b", "c"]"#] {
        assert!(strings.accepts(ok), "{ok}");
    }
    assert!(!strings.accepts(r#"["a",]"#));

    let nested = schema(json!({
        "type": "array",
        "minItems": 2,
        "items": {"type": "array", "items": {"type": "number"}, "maxItems": 2}
    }));
    for ok in [
        "[[1],[]]",
        "[[1, 2], [3.5], []]",
        "[\n  [\n    1\n  ],\n  []\n]",
    ] {
        assert!(nested.accepts(ok), "{ok}");
    }
    for bad in ["[[1]]", "[[1,2,3],[]]", "[]", "[[],[],[1,2,3]]"] {
        assert!(!nested.accepts(bad), "{bad}");
    }
    // Past `minItems` an unbounded array stops counting: later items reach one state.
    let many = schema(json!({"type": "array", "items": {"type": "integer"}, "minItems": 2}));
    let third = many.advance(many.start(), "[1,2,").unwrap();
    let fourth = many.advance(third, "3,").unwrap();
    assert_eq!(third, fourth);
    assert!(!many.accepts("[1]"));
    assert!(many.accepts("[1,2,3,4,5]"));
}

#[test]
fn nested_arrays_of_objects_with_optional_slots() {
    let s = fixture("describer");
    let doc = json!({
        "description": "Two people on a pier.",
        "pose": [
            {"label": "woman_1", "stance": "standing", "left_arm": "raised"},
            {"label": "man_1"},
            {}
        ]
    });
    for text in forms(&doc) {
        assert!(s.accepts(&text), "{text}");
    }
    for bad in [
        r#"{"pose":[{"stance":"x","label":"y"}]}"#,
        r#"{"pose":[{"label":"y","extra":"x"}]}"#,
        r#"{"pose":[{"label":"y"},]}"#,
        r#"{"pose":["standing"]}"#,
        r#"{"pose":"standing"}"#,
    ] {
        assert!(!s.accepts(bad), "{bad}");
    }
}

#[test]
fn numbers_and_integers_follow_json_number_syntax() {
    let number = schema(json!({"type": "number"}));
    for ok in [
        "0", "-0", "12", "1.5e-3", "-3.25E+2", "0.0", "5.1667", " 7 ",
    ] {
        assert!(number.accepts(ok), "{ok}");
    }
    for bad in [
        "01", ".5", "1.", "-", "1e", "+1", "NaN", "1.2.3", "--1", "1 2",
    ] {
        assert!(!number.accepts(bad), "{bad}");
    }
    let integer = schema(json!({"type": "integer"}));
    for ok in ["0", "-12", "7", "1024"] {
        assert!(integer.accepts(ok), "{ok}");
    }
    for bad in ["1.0", "1e3", "01", "-", "1.5", "1E2"] {
        assert!(!integer.accepts(bad), "{bad}");
    }
    let obj = schema(json!({
        "type": "object",
        "properties": {"n": {"type": "number"}, "i": {"type": "integer"}},
        "required": ["n", "i"],
        "additionalProperties": false
    }));
    for ok in [r#"{"n":1.5,"i":2}"#, "{\"n\": -0.5e2 ,\n \"i\": 3\n}"] {
        assert!(obj.accepts(ok), "{ok}");
    }
    for bad in [
        r#"{"n":1.5,"i":2.0}"#,
        r#"{"n":,"i":2}"#,
        r#"{"n":1.5"i":2}"#,
    ] {
        assert!(!obj.accepts(bad), "{bad}");
    }
    // A complete top-level number can stop, and can still grow.
    let twelve = number.advance(number.start(), "12").unwrap();
    assert!(number.can_stop(twelve));
    assert!(number
        .advance(twelve, ".5")
        .is_some_and(|s| number.can_stop(s)));
}

#[test]
fn string_lengths_count_decoded_characters() {
    let s = schema(json!({"type": "string", "minLength": 1, "maxLength": 3}));
    for ok in [
        r#""a""#,
        r#""abc""#,
        r#""a\nb""#,
        r#""\u00e9ab""#,
        r#""éèê""#,
        r#""\ud83d\ude00ab""#,
        r#""😀ab""#,
    ] {
        assert!(s.accepts(ok), "{ok}");
    }
    for bad in [
        r#""""#,
        r#""abcd""#,
        r#""ab\n\n""#,
        r#""\ud83d\ude00abc""#,
        r#""éèêë""#,
    ] {
        assert!(!s.accepts(bad), "{bad}");
    }
    let full = s.advance(s.start(), "\"abc").unwrap();
    assert!(s.advance(full, "d").is_none());
    assert!(s.advance(full, "\\").is_none());
    assert!(s.advance(full, "\"").is_some());

    // Only a minimum: once it is met, the rest of the string stays in one state.
    let nonempty = schema(json!({"type": "string", "minLength": 1}));
    assert!(!nonempty.accepts(r#""""#));
    let one = nonempty.advance(nonempty.start(), "\"a").unwrap();
    assert_eq!(nonempty.advance(one, "bcdef \\n é"), Some(one));
    // Lengths combine with a pattern.
    let hex = schema(json!({"type": "string", "pattern": "^[0-9a-f]*$", "maxLength": 2}));
    assert!(hex.accepts(r#""0f""#));
    assert!(!hex.accepts(r#""0f0""#));
    assert!(!hex.accepts(r#""0g""#));
}

#[test]
fn any_of_keeps_every_branch_alive_until_the_text_diverges() {
    let s = fixture("qwen-image-rewrite");
    let shared = s
        .advance(
            s.start(),
            "{\n  \"rewritten_prompt\": \"A long shared value, with \\\"quotes\\\"\"",
        )
        .unwrap();
    assert_eq!(
        live(&shared),
        2,
        "both branches share the whole string value"
    );
    let ratio = s.advance(shared, ",\n  \"wh_ratio\": \"").unwrap();
    assert_eq!(live(&ratio), 2, "both branches allow wh_ratio");
    let branch_one = s.advance(ratio, "3").unwrap();
    assert_eq!(
        live(&branch_one),
        1,
        "only the free wh_ratio branch continues"
    );
    assert!(s
        .advance(branch_one, ":2\",\"ratio_follow\":\"\"}")
        .is_some_and(|x| s.can_stop(x)));
    assert!(s
        .advance(branch_one, ":2\",\"ratio_follow\":\"<image1>\"}")
        .is_none());
    let both_empty = s.advance(ratio, "\"").unwrap();
    assert_eq!(live(&both_empty), 2);
    assert!(s
        .advance(both_empty, ",\"ratio_follow\":\"<image1>\"}")
        .is_some_and(|x| s.can_stop(x)));
    for ok in [
        json!({"rewritten_prompt": "r", "wh_ratio": "3:2"}),
        json!({"rewritten_prompt": "r", "wh_ratio": "", "ratio_follow": "<image1>"}),
        json!({"rewritten_prompt": "r"}),
    ] {
        for doc in forms(&ok) {
            assert!(s.accepts(&doc), "{doc}");
        }
    }
    for bad in [
        json!({"rewritten_prompt": "r", "wh_ratio": "3:2", "ratio_follow": "<image1>"}),
        json!({"wh_ratio": "3:2"}),
        json!({"rewritten_prompt": "r", "extra": "x"}),
    ] {
        for doc in forms(&bad) {
            assert!(!s.accepts(&doc), "{doc}");
        }
    }
}

#[test]
fn one_of_is_enforced_as_any_of_and_type_arrays_compile_as_alternatives() {
    // "7" matches both branches; `oneOf` exclusivity is not enforced.
    let s = schema(json!({"oneOf": [{"type": "integer"}, {"type": "number"}]}));
    let seven = s.advance(s.start(), "7").unwrap();
    assert_eq!(live(&seven), 2);
    assert!(s.can_stop(seven));
    let after = s.advance(seven, ".5").unwrap();
    assert_eq!(live(&after), 1);
    assert!(s.can_stop(after));
    let nullable = schema(json!({"type": ["string", "null"], "title": "maybe"}));
    for ok in [r#""a""#, "null", " null "] {
        assert!(nullable.accepts(ok), "{ok}");
    }
    for bad in ["1", "nul", r#""a"null"#] {
        assert!(!nullable.accepts(bad), "{bad}");
    }
    // Branches that share their first keys, inside an array.
    let elements = schema(json!({
        "type": "array",
        "items": {"anyOf": [
            {"type": "object", "properties": {"type": {"const": "obj"}, "bbox": {"type": "array",
             "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}, "desc": {"type": "string"}},
             "required": ["type"], "additionalProperties": false},
            {"type": "object", "properties": {"type": {"const": "text"}, "bbox": {"type": "array",
             "items": {"type": "integer"}, "minItems": 4, "maxItems": 4}, "text": {"type": "string"},
             "desc": {"type": "string"}},
             "required": ["type"], "additionalProperties": false}
        ]}
    }));
    assert!(elements.accepts(r#"[{"type":"obj","desc":"d"},{"type":"text","text":"SALE"}]"#));
    assert!(!elements.accepts(r#"[{"type":"obj","text":"SALE"}]"#));
    let item = elements.advance(elements.start(), "[{\"type\":\"").unwrap();
    assert_eq!(live(&item), 2);
    assert_eq!(live(&elements.advance(item, "t").unwrap()), 1);
}

#[test]
fn whitespace_is_bounded_at_every_structural_position() {
    let s = schema(json!({
        "type": "object",
        "properties": {
            "a": {"type": "array", "items": {"type": "number"}},
            "b": {"type": "string"}
        },
        "additionalProperties": false
    }));
    for prefix in [
        "",
        "{",
        r#"{"a""#,
        r#"{"a":"#,
        r#"{"a":["#,
        r#"{"a":[1"#,
        r#"{"a":[1,"#,
        r#"{"a":[1]"#,
        r#"{"a":[1],"#,
        r#"{"a":[1],"b":"x"}"#,
    ] {
        let at = s
            .advance(s.start(), prefix)
            .unwrap_or_else(|| panic!("{prefix:?}"));
        let gap = s
            .advance(at, &" ".repeat(MAX_WS))
            .unwrap_or_else(|| panic!("{prefix:?} admits a full gap"));
        for ws in [" ", "\n", "\t", "\r"] {
            assert!(s.advance(gap, ws).is_none(), "{prefix:?} bounds its gap");
        }
        assert!(
            s.advance(at, &"\n".repeat(MAX_WS + 1)).is_none(),
            "{prefix:?}: one piece longer than the bound is refused whole"
        );
    }
    // Whitespace inside a string is content, never counted.
    assert!(s.accepts(&format!(r#"{{"b":"{}"}}"#, " ".repeat(200))));
    // Whitespace inside a key or a literal is not insignificant.
    assert!(!s.accepts(r#"{"a" :[1], "b ":"x"}"#));
    assert!(!schema(json!({"type": "null"})).accepts("nu ll"));
}

/// Each SceneWorks target schema's fixture name with realistic replies it accepts and the
/// hand-written replies the schema checker refuses.
pub(crate) fn fixture_cases() -> Vec<(&'static str, Vec<Value>, Vec<Value>)> {
    let slots = json!({
        "label": "woman_1", "body_line": "upright", "stance": "standing", "facing": "toward camera",
        "torso": "straight", "head": "level", "left_arm": "hidden", "right_arm": "raised",
        "left_leg": "straight", "right_leg": "bent", "depth": "none", "placement": "center"
    });
    vec![
        (
            "describer",
            vec![
                json!({"description": "a woman, woman_1", "style": "photo", "camera": "medium",
                       "composition": "c", "lighting": "l", "environment": "e",
                       "pose": [slots.clone(), {"label": ""}]}),
                json!({"description": "d", "pose": []}),
                json!({"description": "d", "pose": [{"label": "man_1", "stance": "seated"}]}),
                json!({}),
            ],
            vec![
                json!({"description": "d", "\", \"style": "escaped key"}),
                json!({"description": "d", "pose": "plain text pose"}),
                json!({"description": "d", "pose": [{"label": "man_1", "extra": "x"}]}),
            ],
        ),
        (
            "ideogram",
            vec![
                json!({"high_level_description": "h",
                       "style_description": {"aesthetics": "a", "lighting": "l",
                           "medium": "photograph", "photo": "35mm", "color_palette": ["#1A2B3C"]},
                       "compositional_deconstruction": {"background": "b", "elements": [
                           {"type": "obj", "bbox": [0, 0, 500, 500], "desc": "a fox",
                            "color_palette": ["#FFFFFF"]},
                           {"type": "text", "text": "SALE", "desc": "sign"}]}}),
                json!({"style_description": {"medium": "oil", "art_style": "impressionist"},
                       "compositional_deconstruction": {"background": "b", "elements": []}}),
            ],
            vec![
                json!({"style_description": {"medium": "x", "photo": "p", "art_style": "a"},
                       "compositional_deconstruction": {"background": "b", "elements": []}}),
                json!({"style_description": {"medium": "x"},
                       "compositional_deconstruction": {"background": "b", "elements": []}}),
                json!({"high_level_description": "h"}),
                json!({"aspect_ratio": "1:1",
                       "compositional_deconstruction": {"background": "b", "elements": []}}),
                json!({"compositional_deconstruction": {"background": "b",
                       "elements": [{"type": "obj", "bbox": [1, 2, 3]}]}}),
                json!({"compositional_deconstruction": {"background": "b",
                       "elements": [{"type": "obj", "color_palette": ["red"]}]}}),
                json!({"compositional_deconstruction": {"background": "b",
                       "elements": [{"type": "obj", "text": "x"}]}}),
            ],
        ),
        (
            "magic-prompt",
            vec![
                json!({"aspect_ratio": "16:9", "high_level_description": "h",
                       "compositional_deconstruction": {"background": "b", "elements": [
                           {"type": "obj", "bbox": [0, 0, 1000, 1000], "desc": "d"}]}}),
                json!({"compositional_deconstruction": {"background": "b", "elements": []}}),
            ],
            vec![
                json!({"aspect_ratio": "auto",
                       "compositional_deconstruction": {"background": "b", "elements": []}}),
                json!({"compositional_deconstruction": {"background": "b",
                       "elements": [{"type": "obj", "color_palette": ["#FFFFFF"]}]}}),
            ],
        ),
        (
            "film-plan",
            vec![
                json!({"loras": ["minimax_h3_turbo_4step_v01"], "shots": [{"id": "SH020",
                       "beatId": "handover", "beat": "b", "framing": "f", "prompt": "p",
                       "targetDurationSeconds": 5.1667, "startState": "s", "endState": "e",
                       "audio": "No music.", "conditioning": {"mode": "reference_to_video",
                       "referenceRoles": ["mechanic"]}, "continuityRoles": ["mechanic"]}]}),
                json!({"shots": [{"id": "SH010", "beatId": "a", "beat": "b", "framing": "f",
                       "prompt": "p", "negativePrompt": "n", "targetDurationSeconds": 6,
                       "resolution": "576x320", "startState": "s", "endState": "e", "audio": "a",
                       "dialogue": "d", "conditioning": {"mode": "first_last_frame",
                       "firstFrameRole": "x", "lastFrameRole": "y", "chainFromShotId": "SH000"},
                       "seed": 7, "continuityRoles": []}]}),
            ],
            vec![
                json!({"shots": [{"id": "SH010", "beatId": "a", "beat": "b", "framing": "f",
                       "prompt": "p", "targetDurationSeconds": 6, "startState": "s",
                       "endState": "e", "conditioning": {"mode": "text_to_video"}}]}),
                json!({"shots": [{"id": "SH010", "beatId": "a", "beat": "b", "framing": "f",
                       "prompt": "p", "targetDurationSeconds": 6, "startState": {"a": 1},
                       "endState": "e", "audio": "a", "conditioning": {"mode": "text_to_video"}}]}),
                json!({"shots": [{"id": "SH010", "beatId": "a", "beat": "b", "framing": "f",
                       "prompt": "p", "targetDurationSeconds": 6, "startState": "s",
                       "endState": "e", "audio": "a", "seed": 1.5,
                       "conditioning": {"mode": "text_to_video"}}]}),
            ],
        ),
        (
            "qwen-image-rewrite",
            vec![
                json!({"rewritten_prompt": "r", "wh_ratio": "3:2"}),
                json!({"rewritten_prompt": "r", "wh_ratio": "", "ratio_follow": "<image1>"}),
            ],
            vec![json!({"wh_ratio": "3:2"})],
        ),
    ]
}

/// Realistic replies for every SceneWorks target schema, accepted compact and indented, and the
/// hand-written refusals from the schema checker.
#[test]
fn the_sceneworks_target_schemas_accept_realistic_replies() {
    for (name, good, bad) in fixture_cases() {
        let s = fixture(name);
        for doc in &good {
            for text in forms(doc) {
                assert!(s.accepts(&text), "{name} accepts {text}");
            }
        }
        for doc in &bad {
            for text in forms(doc) {
                assert!(!s.accepts(&text), "{name} refuses {text}");
            }
        }
    }
    // A describer reply as the model writes it.
    let reply = r#"{
  "description": "A man in a long coat stands on a wet pier at dusk, man_1.",
  "style": "Cinematic photograph, muted teal and amber grade.",
  "camera": "Eye-level medium shot, 50mm.",
  "composition": "Subject on the left third, pier receding to the right.",
  "lighting": "Low warm key from the left, cool ambient fill.",
  "environment": "Harbour pier, light rain, distant city lights.",
  "pose": [
    {
      "label": "man_1",
      "stance": "standing",
      "facing": "three-quarter left",
      "right_arm": "hand in coat pocket",
      "placement": "left third"
    }
  ]
}"#;
    assert!(fixture("describer").accepts(reply));
}

#[test]
fn schemas_outside_the_subset_are_refused_by_name() {
    let refused = |v: Value, needle: &str| {
        let err = JsonSchema::compile(&v).unwrap_err();
        assert!(err.contains(needle), "{needle}: {err}");
    };
    let obj = |props: Value, required: Value| {
        json!({"type": "object", "properties": props, "required": required,
               "additionalProperties": false})
    };
    refused(json!({"type": "string", "format": "date"}), "format");
    refused(
        json!({"type": "object", "properties": {}}),
        "additionalProperties",
    );
    refused(obj(json!({}), json!(["a"])), "does not define");
    refused(json!({"enum": [1, 2]}), "not a string");
    refused(json!({"type": "string", "pattern": "[0-9]+"}), "anchored");
    refused(json!({"type": "string", "pattern": "^a+?$"}), "lazy");
    refused(
        json!({"type": "string", "pattern": "^a{100}$"}),
        "NFA states",
    );
    refused(json!({"type": "integer", "minimum": 0}), "`minimum`");
    refused(json!({"type": "number", "maximum": 1}), "`maximum`");
    refused(json!({"type": "number", "multipleOf": 2}), "`multipleOf`");
    refused(json!({"anyOf": []}), "non-empty");
    refused(
        json!({"type": "object", "anyOf": [{"type": "string"}]}),
        "beside `anyOf`",
    );
    refused(
        json!({"anyOf": [{"type": "string"}], "oneOf": [{"type": "string"}]}),
        "both",
    );
    refused(json!({"$ref": "#/$defs/a"}), "$ref");
    refused(json!({"allOf": [{"type": "string"}]}), "allOf");
    refused(json!({"type": "array"}), "items");
    refused(
        json!({"type": "array", "items": [{"type": "string"}]}),
        "not an object",
    );
    refused(
        json!({"type": "array", "items": {"type": "string"}, "uniqueItems": true}),
        "uniqueItems",
    );
    refused(
        json!({"type": "array", "items": {"type": "string"}, "minItems": 3, "maxItems": 2}),
        "below",
    );
    refused(
        json!({"type": "array", "items": {"type": "string"}, "maxItems": -1}),
        "0 to 65535",
    );
    refused(
        json!({"type": "string", "minLength": 3, "maxLength": 2}),
        "below",
    );
    refused(json!({"type": ["string", "string"]}), "distinct");
    refused(json!({"type": "string", "enum": []}), "1 to 64");
    // Five nested counted arrays exceed the item counters.
    let mut deep = json!({"type": "integer"});
    for _ in 0..=MAX_COUNTED_ARRAYS {
        deep = json!({"type": "array", "items": deep, "maxItems": 3});
    }
    refused(deep, "nested arrays");
    // 17 alternatives at once exceed the live-state cap; so do 2 × 9 through nesting.
    let strings: Vec<Value> = (0..=MAX_LIVE_STATES)
        .map(|i| json!({"const": format!("v{i}")}))
        .collect();
    refused(json!({"anyOf": strings}), "alternatives");
    let nine: Vec<Value> = (0..9).map(|i| json!({"const": format!("v{i}")})).collect();
    let branch = obj(json!({"k": {"anyOf": nine}}), json!(["k"]));
    refused(json!({"anyOf": [branch.clone(), branch.clone()]}), "18");
    assert!(JsonSchema::compile(&json!({"anyOf": [branch]})).is_ok());
}

#[test]
fn equality_is_by_source_schema() {
    assert_eq!(t2i(), t2i());
    assert_ne!(t2i(), schema(json!({"type": "string"})));
}

/// `\u` surrogates follow `serde_json`: a high surrogate needs its low half at once, a lone low
/// surrogate is refused, and a pair counts as one character.
#[test]
fn unicode_escapes_pair_surrogates_as_serde_json_does() {
    let any = schema(json!({"type": "string"}));
    for text in [
        r#""😀""#,
        r#""😀x""#,
        r#""éA""#,
        r#""\uD800""#,
        r#""\uD800ab""#,
        r#""\uDC00""#,
        r#""\uDC00\uD800x""#,
        r#""\uD800\uD800""#,
        r#""\uD800\n""#,
        r#""\uD800A""#,
        r#""􏿿""#,
        r#""""#,
    ] {
        assert_eq!(
            any.accepts(text),
            serde_json::from_str::<String>(text).is_ok(),
            "{text}"
        );
    }
    // Refused as soon as the text shows it, so a mask never leads into a dead end.
    let high = any.advance(any.start(), r#""\uD83D"#).unwrap();
    assert!(any.advance(high, "a").is_none());
    assert!(any.advance(high, "\\n").is_none());
    assert!(any.advance(high, "\\uD").is_some());
    assert!(any.advance(high, "\\uD8").is_none());
    assert!(any.advance(high, "\\u0").is_none());
    assert!(any.advance(any.start(), r#""\uDC"#).is_none());

    let two = schema(json!({"type": "string", "maxLength": 2}));
    for (text, ok) in [
        (r#""😀a""#, true),
        (r#""a😀""#, true),
        (r#""😀ab""#, false),
        (r#""\uD800ab""#, false),
        (r#""\uDC00\uD800x""#, false),
    ] {
        assert_eq!(two.accepts(text), ok, "{text}");
    }
}

#[test]
fn bounds_of_65535_saturate_instead_of_overflowing() {
    let long = schema(json!({"type": "string", "minLength": 65535}));
    let at_min = long
        .advance(long.start(), &format!("\"{}", "a".repeat(65535)))
        .unwrap();
    let past = long.advance(at_min, "bc").unwrap();
    assert_eq!(past, at_min, "the count stays at the minimum");
    assert!(long.advance(past, "\"").is_some_and(|s| long.can_stop(s)));
    assert!(!long.accepts(&format!("\"{}\"", "a".repeat(65534))));

    let many = schema(json!({"type": "array", "items": {"type": "integer"}, "minItems": 65535}));
    let items = vec!["0"; 65536].join(",");
    assert!(many.accepts(&format!("[{items}]")));
    assert!(!many.accepts(&format!("[{}]", vec!["0"; 65534].join(","))));
}

/// A state set that outgrows [`MAX_LIVE_STATES`] while entering a value is refused, never
/// truncated. Compile-time sizing rules this out for a compiled schema, so the program is built by
/// hand: an array whose items are 17 alternatives.
#[test]
fn an_overflow_while_entering_a_value_refuses_the_state() {
    let branches = MAX_LIVE_STATES as u32 + 1;
    let mut nodes = vec![
        Node::End,
        Node::Array {
            item: 3,
            next: END,
            min: 0,
            max: None,
            slot: None,
        },
        Node::ArraySep { array: 1 },
        Node::Split((4..4 + branches).collect()),
    ];
    for _ in 0..branches {
        nodes.push(Node::Choice {
            texts: vec!["null".chars().collect()],
            next: 2,
        });
    }
    let s = JsonSchema {
        source: Value::Null,
        program: Arc::new(Program {
            nodes,
            root: 1,
            whitespace: true,
        }),
    };
    let open = s.advance(s.start(), "[").unwrap();
    assert!(s.advance(open, "n").is_none());
}

#[test]
fn compact_schemas_accept_no_insignificant_whitespace() {
    let v = t2i().source().clone();
    let compact = JsonSchema::compile_compact(&v).unwrap();
    assert_ne!(compact, t2i(), "the whitespace form is part of equality");
    assert!(compact.accepts(r#"{"expanded_caption":"A b","aspect_ratio":"1:1"}"#));
    for bad in [
        r#" {"expanded_caption":"A","aspect_ratio":"1:1"}"#,
        r#"{ "expanded_caption":"A","aspect_ratio":"1:1"}"#,
        r#"{"expanded_caption" :"A","aspect_ratio":"1:1"}"#,
        r#"{"expanded_caption": "A","aspect_ratio":"1:1"}"#,
        r#"{"expanded_caption":"A" ,"aspect_ratio":"1:1"}"#,
        r#"{"expanded_caption":"A","aspect_ratio":"1:1" }"#,
        "{\"expanded_caption\":\"A\",\"aspect_ratio\":\"1:1\"}\n",
    ] {
        assert!(!compact.accepts(bad), "{bad}");
        assert!(t2i().accepts(bad), "{bad}");
    }
    let arrays =
        JsonSchema::compile_compact(&json!({"type": "array", "items": {"type": "number"}}))
            .unwrap();
    assert!(arrays.accepts("[1,2.5]"));
    assert!(!arrays.accepts("[1, 2.5]"));
    assert!(!arrays.accepts("[ ]"));
}
