//! Metadata and tensor-free fixtures derived independently from all three pinned
//! publisher revisions and the pinned vLLM/SGLang 1.5 references. The generator
//! in crates/llm/testdata/glimmer uses only header metadata, NumPy and Pillow.

use super::*;
use crate::{Content, ImageRef, Message, TextLlmRequest, Tokenizer, VideoRef};
use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::ops::Range;

// Presentation timestamps in the fixture come from source frame indices and FPS.
// The clock assertion checker otherwise treats this JSON field as runtime.
const FRAME_PTS: &str = "timestamps_seconds";
const GEOMETRY: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../llm/testdata/glimmer/geometry.json"
));
const POSITION_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../llm/testdata/glimmer/geometry_positions.bin"
));
const IMAGE_PATCH_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../llm/testdata/glimmer/geometry_image_patches.bin"
));
const VIDEO_PATCH_BYTES: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../llm/testdata/glimmer/geometry_video_patches.bin"
));

fn fixture() -> Value {
    serde_json::from_str(GEOMETRY).expect("Glimmer geometry fixture")
}

fn read<T: DeserializeOwned>(value: &Value) -> T {
    serde_json::from_value(value.clone()).expect("Glimmer geometry fixture field")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn all_publisher_tensors_match_independent_header_digests() {
    let fixture = fixture();
    for (name, tier) in [
        ("bf16", Tier::Bf16),
        ("int4", Tier::Int4),
        ("nvfp4", Tier::Nvfp4),
    ] {
        let publisher = &fixture["publisher"][name];
        let config = Config::parse(&publisher["config"]).unwrap();
        assert_eq!(config.tier(), tier);
        assert_eq!(tier.revision(), publisher["revision"].as_str().unwrap());
        for &(file, digest) in tier.sidecars() {
            assert_eq!(digest, publisher["sha256"][file].as_str().unwrap());
        }
        Config::validate_processor(&publisher["processor"]).unwrap();
        Config::validate_generation(&publisher["generation"]).unwrap();

        let tensors = config.tensors();
        assert_eq!(tensors.len(), read::<usize>(&publisher["tensor_count"]));
        let mut counts = BTreeMap::new();
        let mut digest = Sha256::new();
        for (name, (dtype, shape)) in &tensors {
            *counts.entry(dtype.clone()).or_insert(0usize) += 1;
            // Canonical UTF-8 lines sorted by name, as generated from the
            // safetensors headers. This includes every scalar and packed scale.
            digest.update(format!(
                "{name}\t{dtype}\t{}\n",
                serde_json::to_string(shape).unwrap()
            ));
        }
        assert_eq!(
            counts,
            read::<BTreeMap<String, usize>>(&publisher["dtype_counts"])
        );
        assert_eq!(
            format!("{:x}", digest.finalize()),
            publisher["name_dtype_shape_sha256"].as_str().unwrap(),
            "{name} tensor names, dtypes or shapes changed"
        );

        let entries = || {
            tensors
                .iter()
                .map(|(name, (dtype, shape))| (name.as_str(), dtype.as_str(), shape.as_slice()))
        };
        config.validate_tensors(entries()).unwrap();
        assert!(config.validate_tensors(entries().skip(1)).is_err());
        assert!(config
            .validate_tensors(entries().chain(entries().take(1)))
            .is_err());
        let (first_name, first_dtype, first_shape) = entries().next().unwrap();
        assert!(config
            .validate_tensors(
                [(first_name, "I32", first_shape)]
                    .into_iter()
                    .chain(entries().skip(1))
            )
            .is_err());
        assert!(config
            .validate_tensors(
                [(first_name, first_dtype, &[1usize][..])]
                    .into_iter()
                    .chain(entries().skip(1))
            )
            .is_err());
    }
}

#[test]
fn publisher_config_and_processor_drift_are_rejected() {
    let fixture = fixture();
    for name in ["bf16", "int4", "nvfp4"] {
        let publisher = &fixture["publisher"][name];
        for (path, changed) in [
            (["text_config", "sliding_window"], json!(1024)),
            (["text_config", "num_key_value_heads"], json!(4)),
            (["vision_config", "use_ij_pos_encoding"], json!(false)),
            (["vision_config", "video_compression_ratio"], json!(1)),
        ] {
            let mut config = publisher["config"].clone();
            config[path[0]][path[1]] = changed;
            assert!(Config::parse(&config).is_err(), "{name}: {path:?}");
        }
        let mut missing = publisher["config"].clone();
        missing.as_object_mut().unwrap().remove("vision_config");
        assert!(Config::parse(&missing).is_err(), "{name}");
        let mut extra = publisher["config"].clone();
        extra["text_config"]["unexpected_architecture_setting"] = json!(true);
        assert!(Config::parse(&extra).is_err(), "{name}");
        for (path, changed) in [
            (["image_processor", "resample"], json!(3)),
            (["image_processor", "image_mean"], json!([0.4, 0.5, 0.5])),
            (["video_processor", "temporal_patch_size"], json!(4)),
            (["video_processor", "num_frames"], json!(599)),
        ] {
            let mut processor = publisher["processor"].clone();
            processor[path[0]][path[1]] = changed;
            assert!(
                Config::validate_processor(&processor).is_err(),
                "{name}: {path:?}"
            );
        }
    }
    let mut int4 = fixture["publisher"]["int4"]["config"].clone();
    int4["quantization_config"]["group_size"] = json!(128);
    assert!(Config::parse(&int4).is_err());
    let mut nvfp4 = fixture["publisher"]["nvfp4"]["config"].clone();
    let layers = nvfp4["quantization_config"]["quantized_layers"]
        .as_object_mut()
        .unwrap();
    let first = layers.keys().next().unwrap().clone();
    layers.remove(&first);
    assert!(Config::parse(&nvfp4).is_err());
}

#[test]
fn text_layer_schedule_positions_and_cache_boundaries_match_publisher() {
    let fixture = fixture();
    let publisher = &fixture["publisher"]["bf16"]["config"];
    let config = Config::parse(publisher).unwrap();
    let text = &publisher["text_config"];
    let types: Vec<String> = read(&text["layer_types"]);
    let thetas: Vec<f64> = read(&text["layer_rope_theta"]);
    for (index, (kind, theta)) in types.iter().zip(thetas).enumerate() {
        let attention = config.attention(index).unwrap();
        assert_eq!(attention == Attention::Global, kind == "full_attention");
        assert_eq!(attention.rope_theta(), (theta != 0.).then_some(theta));
    }
    assert!(config.attention(types.len()).is_err());
    let types: Vec<String> = read(&publisher["vision_config"]["layer_types"]);
    for (index, kind) in types.iter().enumerate() {
        assert_eq!(
            config.vision_attention(index).unwrap() == Attention::Global,
            kind == "full_attention"
        );
    }
    assert!(config.vision_attention(types.len()).is_err());

    let max: usize = read(&text["max_position_embeddings"]);
    let sliding: usize = read(&text["sliding_window"]);
    for (position, local_start) in [
        (0usize, 0usize),
        (sliding - 1, 0),
        (sliding, 1),
        (sliding + 1, 2),
        (max - 1, max - sliding),
    ] {
        assert_eq!(
            Attention::Local.visible(position).unwrap(),
            local_start..position + 1
        );
        assert_eq!(
            Attention::Global.visible(position).unwrap(),
            0..position + 1
        );
        assert_eq!(
            Attention::Local.kv_capacity(position + 1).unwrap(),
            position + 1 - local_start
        );
        assert_eq!(
            Attention::Global.kv_capacity(position + 1).unwrap(),
            position + 1
        );
    }
    assert!(check_positions(0, max).is_ok());
    assert!(check_positions(max - 1, 1).is_ok());
    assert!(check_positions(max - 1, 2).is_err());
    assert!(check_positions(max, 1).is_err());
    assert!(check_positions(1, usize::MAX).is_err());
    assert!(Attention::Local.visible(max).is_err());
    assert!(Attention::Global.visible(max).is_err());
    assert!(Attention::Local.kv_capacity(max + 1).is_err());
    assert!(Attention::Global.kv_capacity(max + 1).is_err());
}

#[test]
fn token_caps_and_resize_ties_match_pinned_references() {
    let fixture = fixture();
    for case in fixture["resize_cases"].as_array().unwrap() {
        let [height, width]: [u32; 2] = read(&case["input_hw"]);
        let video = case["video"].as_bool().unwrap();
        let grid = Grid::new(height, width, video).unwrap();
        let expected: [usize; 2] = read(&case["grid_hw"]);
        assert_eq!(
            [grid.height, grid.width],
            expected,
            "{height}×{width} video={video}"
        );
        assert_eq!(grid.tokens(), read::<usize>(&case["tokens"]));
    }
    assert!(Grid::new(0, 100, false).is_err());
    assert!(Grid::new(100, 0, true).is_err());
}

#[test]
fn interpolation_and_local_attention_windows_match_vllm() {
    let fixture = fixture();
    assert_eq!(
        sha256(POSITION_BYTES),
        fixture["position_bytes_sha256"].as_str().unwrap()
    );
    // Prespecified by the pinned vLLM grid_sample FP32 interpolation test.
    let atol = fixture["tolerances"]["position_atol"].as_f64().unwrap() as f32;
    for case in fixture["position_cases"].as_array().unwrap() {
        let [height, width]: [usize; 2] = read(&case["grid_hw"]);
        let grid = Grid {
            height,
            width,
            video: false,
        };
        let offset: usize = read(&case["position_byte_offset"]);
        let bytes = &POSITION_BYTES[offset..offset + height * width * 24];
        let expected_rows = bytes.chunks_exact(24);
        let actual_rows: Vec<_> = grid.positions().collect();
        assert_eq!(actual_rows.len(), expected_rows.len());
        for (row, (actual, expected)) in actual_rows.into_iter().zip(expected_rows).enumerate() {
            for (k, (index, weight)) in actual.into_iter().enumerate() {
                let want_index = u16::from_le_bytes(expected[k * 2..k * 2 + 2].try_into().unwrap());
                let want_weight =
                    f32::from_le_bytes(expected[8 + k * 4..12 + k * 4].try_into().unwrap());
                assert_eq!(
                    index,
                    usize::from(want_index),
                    "{height}×{width} row={row} k={k}"
                );
                assert!(
                    (weight - want_weight).abs() <= atol,
                    "{height}×{width} row={row} k={k}: {weight} vs {want_weight}"
                );
            }
        }
        let windows: Vec<_> = grid.windows().collect();
        let lengths: Vec<_> = windows.iter().map(Vec::len).collect();
        assert_eq!(lengths, read::<Vec<usize>>(&case["window_lengths"]));
        let mut digest = Sha256::new();
        for index in windows.into_iter().flatten() {
            digest.update((index as u32).to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", digest.finalize()),
            case["window_order_sha256_le_u32"].as_str().unwrap(),
            "{height}×{width} window permutation"
        );
    }
}

fn image_inputs(fixture: &Value) -> Vec<ImageRef> {
    let [height, width]: [u32; 2] = read(&fixture["input_hw"]);
    let seeds: Vec<u32> = read(&fixture["source_seeds"]);
    let hashes: Vec<String> = read(&fixture["source_rgb_sha256"]);
    seeds
        .into_iter()
        .zip(hashes)
        .map(|(seed, hash)| {
            let mut bytes = Vec::new();
            for y in 0..height {
                for x in 0..width {
                    for c in 0..3 {
                        bytes.push(
                            ((17 * y
                                + 13 * x
                                + 31 * c
                                + 53 * seed
                                + (y / 3 % 2) * 103
                                + (x / 7 % 2) * 67)
                                % 256) as u8,
                        );
                    }
                }
            }
            assert_eq!(sha256(&bytes), hash);
            ImageRef::new(width, height, bytes).unwrap()
        })
        .collect()
}

fn check_patches(media: &Media<'_>, expected_codes: &[u8], lookup: &[u32], atol: f32) {
    let actual = media.patches().unwrap();
    assert_eq!(actual.rows, media.grid.height * media.grid.width);
    assert_eq!(actual.features, 2 * 3 * 14 * 14);
    assert_eq!(actual.values.len(), expected_codes.len());
    for (index, (&value, &code)) in actual.values.iter().zip(expected_codes).enumerate() {
        let expected = f32::from_bits(lookup[usize::from(code)]);
        assert!(
            (value - expected).abs() <= atol,
            "patch feature {index}: {value} vs {expected}"
        );
    }
}

#[test]
fn non_square_lanczos_and_odd_frame_video_patchify_match_reference() {
    let fixture = fixture();
    assert_eq!(
        sha256(IMAGE_PATCH_BYTES),
        fixture["image"]["patch_sha256"].as_str().unwrap()
    );
    assert_eq!(
        sha256(VIDEO_PATCH_BYTES),
        fixture["video"]["patch_sha256"].as_str().unwrap()
    );
    let images = image_inputs(&fixture["image"]);
    let video_frames = image_inputs(&fixture["video"]);
    let timestamps: Vec<f32> = read(&fixture["video"][FRAME_PTS]);
    let mut msg = Message::user("");
    msg.content = vec![
        Content::Image(images[0].clone()),
        Content::Video(VideoRef::new(video_frames.clone(), timestamps).unwrap()),
    ];
    let request = TextLlmRequest::new(vec![msg], 16);

    // The real token IDs for media delimiters come from the publisher tokenizer.
    // The timestamp encoder is deliberately tiny and deterministic: each exact
    // reference string is one token, allowing us to catch any timestamp rewrite,
    // averaging, resampling or formatting change without a 28 MB vocabulary.
    let time_texts: Vec<String> = read(&fixture["video"]["group_timestamp_text"]);
    let time_ids: Vec<u32> = read(&fixture["video"]["test_timestamp_token_ids"]);
    let mut vocab = BTreeMap::from([("[UNK]".to_string(), 0u32)]);
    vocab.extend(time_texts.into_iter().zip(time_ids));
    let tokenizer = Tokenizer::from_json(
        &json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null, "decoder": null,
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"}
        })
        .to_string(),
    )
    .unwrap();
    let input_ids: Vec<u32> = read(&fixture["prompt"]["input_ids"]);
    let prompt = Prompt::expand(&request, &tokenizer, &input_ids).unwrap();
    assert_eq!(
        prompt.ids,
        read::<Vec<u32>>(&fixture["prompt"]["expanded_ids"])
    );
    let ranges: Vec<Range<usize>> =
        read::<Vec<[usize; 2]>>(&fixture["prompt"]["media_token_ranges"])
            .into_iter()
            .map(|[start, end]| start..end)
            .collect();
    assert_eq!(prompt.media.len(), ranges.len());
    for (media, range) in prompt.media.iter().zip(ranges) {
        assert_eq!(media.tokens, range);
    }

    let image = &prompt.media[0];
    assert!(!image.grid.video);
    assert_eq!(image.frames, [&images[0], &images[0]]);
    assert_eq!(
        [image.grid.height, image.grid.width],
        read::<[usize; 2]>(&fixture["image"]["grid_hw"])
    );
    let image_lookup: Vec<u32> = read(&fixture["normalized_f32_bits"]);
    let image_atol = fixture["tolerances"]["normalized_image_atol"]
        .as_f64()
        .unwrap() as f32;
    check_patches(image, IMAGE_PATCH_BYTES, &image_lookup, image_atol);

    let video_lookup: Vec<u32> = read(&fixture["normalized_video_bf16_as_f32_bits"]);
    let pairs: Vec<[usize; 2]> = read(&fixture["video"]["groups_frame_indices"]);
    let groups: Vec<&[u8]> = VIDEO_PATCH_BYTES
        .chunks_exact(VIDEO_PATCH_BYTES.len() / pairs.len())
        .collect();
    assert_eq!(prompt.media.len() - 1, groups.len());
    for ((media, [first, second]), bytes) in prompt.media[1..].iter().zip(pairs).zip(groups) {
        assert!(media.grid.video);
        assert_eq!(media.frames, [&video_frames[first], &video_frames[second]]);
        assert_eq!(
            [media.grid.height, media.grid.width],
            read::<[usize; 2]>(&fixture["video"]["grid_hw"])
        );
        check_patches(media, bytes, &video_lookup, 0.);
    }
}

#[test]
fn sampling_matches_reference_frame_indices_and_timestamps() {
    let fixture = fixture();
    for case in fixture["sample_cases"].as_array().unwrap() {
        let indices: Vec<usize> = read(&case["indices"]);
        let timestamps: Vec<f32> = read(&case[FRAME_PTS]);
        let actual = sample_frames(read(&case["total_frames"]), read(&case["fps"])).unwrap();
        assert_eq!(
            actual,
            indices.into_iter().zip(timestamps).collect::<Vec<_>>()
        );
    }
    assert!(sample_frames(0, 24.0).is_err());
    assert!(sample_frames(30, 0.0).is_err());
    assert!(sample_frames(30, f64::NAN).is_err());
}
