use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use gen_core::{
    Conditioning, Error, GenerationRequest, Image, PromptEnhancementOutcome,
    PromptEnhancementReport, PromptEnhancementSink,
};
use gen_core_family::ideogram_4_6::magic_prompt::{
    plan_prompt, prepare_reference, resolve_prompt, MagicPromptAssetRole, MagicPromptAssets,
    MagicPromptSampling, MagicPromptStage, PromptPlan, MAGIC_PROMPT_ARTIFACTS, MAX_NEW_TOKENS,
    MODE_IMAGE_TO_IMAGE, MODE_TEXT_TO_IMAGE,
};
use gen_core_family::ideogram_4_6::plan_request;
use serde_json::json;
use tempfile::TempDir;

const SCENE: &str = r#"{"compositional_deconstruction":{"background":"Café","elements":[]}}"#;
const EDIT: &str = r#"{"instruction_caption":{"high_level_instruction":"Keep the café","content_change_instructions":[],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[]}}"#;

fn asset_fixture() -> TempDir {
    let root = tempfile::tempdir().unwrap();
    std::fs::create_dir(root.path().join("magic_prompt_lora")).unwrap();
    for artifact in MAGIC_PROMPT_ARTIFACTS {
        let data = match artifact.role {
            MagicPromptAssetRole::AdapterConfig => {
                r#"{
                "base_model_name_or_path":"Qwen/Qwen3-VL-8B-Instruct",
                "peft_type":"LORA","task_type":"CAUSAL_LM","bias":"none",
                "r":128,"lora_alpha":32,"lora_dropout":0,
                "target_modules":[ "qkv","v_proj","up_proj","linear_fc2","gate_proj",
                    "o_proj","q_proj","attn.proj","linear_fc1","k_proj","down_proj"]
            }"#
            }
            MagicPromptAssetRole::GenerationConfig => {
                r#"{
                "eos_token_id":[151645,151643],"do_sample":true,
                "temperature":0.7,"top_k":20,"top_p":0.8,"repetition_penalty":1
            }"#
            }
            MagicPromptAssetRole::ProcessorConfig => {
                r#"{
                  "processor_class":"Qwen3VLProcessor",
                  "image_processor":{
                    "image_processor_type":"Qwen2VLImageProcessor",
                    "do_convert_rgb":true,"do_normalize":true,"do_rescale":true,"do_resize":true,
                    "image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],
                    "patch_size":16,"temporal_patch_size":2,"merge_size":2,
                    "resample":3,"rescale_factor":0.00392156862745098,
                    "size":{"shortest_edge":65536,"longest_edge":16777216}
                  }
                }"#
            }
            MagicPromptAssetRole::SystemPrompts => {
                r#"{
                "text_to_image_brief":{"text":"system brief\n"},
                "text_to_image_caption":{"text":"system scene"},
                "image_to_image":{"text":"system edit"}
            }"#
            }
            MagicPromptAssetRole::TokenizerConfig => {
                r#"{
                  "tokenizer_class":"Qwen2Tokenizer","processor_class":"Qwen3VLProcessor",
                  "model_max_length":262144,"eos_token":"<|im_end|>","pad_token":"<|endoftext|>",
                  "add_prefix_space":false,"split_special_tokens":false,"clean_up_tokenization_spaces":false
                }"#
            }
            _ => "test asset",
        };
        std::fs::write(root.path().join(artifact.relative_path), data).unwrap();
    }
    root
}

fn request(prompt: &str) -> (GenerationRequest, Arc<Mutex<Vec<PromptEnhancementReport>>>) {
    let observations = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&observations);
    let req = GenerationRequest {
        prompt: prompt.to_owned(),
        width: 512,
        height: 320,
        prompt_enhancement: PromptEnhancementSink::new(move |report| {
            sink.lock().unwrap().push(report);
        }),
        ..GenerationRequest::default()
    };
    (req, observations)
}

fn rgb(width: u32, height: u32, shade: u8) -> Image {
    Image {
        width,
        height,
        pixels: vec![shade; (width * height * 3) as usize],
    }
}

#[test]
fn default_literal_and_authored_modes_preserve_exact_bytes_and_bypass_assets() {
    let fenced = "```json\n{ invalid }\n```";
    for (prompt, enhance, mode) in [
        ("  Literal café \n", false, PromptPlan::Plain),
        (fenced, false, PromptPlan::Plain),
        (SCENE, false, PromptPlan::Authored),
        (EDIT, true, PromptPlan::Authored),
    ] {
        let (mut request, reports) = request(prompt);
        request.enhance_prompt = enhance;
        let plan = plan_request(&request).unwrap();
        assert_eq!(plan_prompt(&request, &plan).unwrap(), mode);
        let result = resolve_prompt(&request, &plan, mode, None, |_, _| {
            panic!("authored or literal modes cannot enter the adapted decoder")
        })
        .unwrap();
        assert_eq!(result, Cow::Borrowed(prompt));
        assert!(matches!(result, Cow::Borrowed(_)));
        let reports = reports.lock().unwrap();
        assert_eq!(
            reports.as_slice(),
            [PromptEnhancementReport::absent(prompt)]
        );
    }
    let (mut request, reports) = request(" \n{ invalid }");
    request.enhance_prompt = true;
    let plan = plan_request(&request).unwrap();
    assert!(plan_prompt(&request, &plan)
        .unwrap_err()
        .to_string()
        .contains("invalid JSON"));
    assert!(reports.lock().unwrap().is_empty());
}

#[test]
fn t2i_emits_two_trained_turns_and_one_final_report() {
    let model = asset_fixture();
    let assets = MagicPromptAssets::load(model.path()).unwrap();
    assert_eq!(assets.adapter.rank, 128);
    assert_eq!(assets.adapter.scale(), 0.25);
    assert!(assets
        .path(MagicPromptAssetRole::LmHead)
        .unwrap()
        .ends_with("lm_head.safetensors"));
    let (mut request, reports) = request("a café");
    request.enhance_prompt = true;
    request.enhance_max_tokens = Some(3072);
    request.enhance_temperature = Some(0.0);
    request.seed = Some(42);
    let plan = plan_request(&request).unwrap();
    let mode = plan_prompt(&request, &plan).unwrap();
    let mut stages = Vec::new();
    let output = resolve_prompt(&request, &plan, mode, Some(&assets), |turn, sampling| {
        assert_eq!(sampling, MagicPromptSampling {
            max_new_tokens: 3072, temperature: 0.0, top_k: 20, top_p: 0.8,
            stop_tokens: [151645, 151643], seed: Some(42),
        });
        assert!(turn.references.is_empty());
        assert!(reports.lock().unwrap().is_empty());
        stages.push(turn.stage);
        match turn.stage {
            MagicPromptStage::TextToImageBrief => {
                assert_eq!(turn.system, "system brief\n");
                assert_eq!(turn.user, "Aspect ratio: 8:5\nPrompt: a café");
                Ok(r#"{"aspect_ratio":"1:1","prompt":"  A café at dawn.  "}"#.into())
            }
            MagicPromptStage::TextToImageCaption => {
                assert_eq!(turn.system, "system scene");
                assert_eq!(turn.user, "Aspect ratio: 8:5\nPrompt:   A café at dawn.  ");
                assert_eq!(turn.template_messages()[1]["content"], json!([
                    {"type":"text","text":"Aspect ratio: 8:5\nPrompt:   A café at dawn.  "}
                ]));
                Ok(r#"{"aspect_ratio":"1:1","compositional_deconstruction":{"background":"Café","elements":[]}}"#.into())
            }
            MagicPromptStage::ImageToImage => panic!("edit cannot run for T2I"),
        }
    }).unwrap();
    assert_eq!(
        stages,
        [
            MagicPromptStage::TextToImageBrief,
            MagicPromptStage::TextToImageCaption
        ]
    );
    assert_eq!(output, SCENE);
    assert_eq!(
        reports.lock().unwrap().as_slice(),
        [PromptEnhancementReport::enhanced("a café", SCENE).with_mode(MODE_TEXT_TO_IMAGE)]
    );
}

#[test]
fn edit_uses_original_order_and_aspect_and_ignores_target_canvas() {
    let model = asset_fixture();
    let assets = MagicPromptAssets::load(model.path()).unwrap();
    let (mut request, reports) = request("Keep the café");
    request.enhance_prompt = true;
    request.width = 0;
    request.height = 0;
    request.conditioning.push(Conditioning::MultiReference {
        images: vec![rgb(300, 272, 11), rgb(1751, 288, 23)],
    });
    let plan = plan_request(&request).unwrap();
    let mode = plan_prompt(&request, &plan).unwrap();
    let output = resolve_prompt(&request, &plan, mode, Some(&assets), |turn, sampling| {
        assert_eq!(turn.stage, MagicPromptStage::ImageToImage);
        assert_eq!(turn.system, "system edit");
        assert_eq!(turn.references[0].image.pixels[0], 11);
        assert_eq!(turn.references[1].image.pixels[0], 23);
        assert_eq!(turn.user, "REFERENCE IMAGE ASPECT RATIOS:\n  image 1: 75:68\n  image 2: 6:1\n\nUSER PROMPT:\nKeep the café");
        assert_eq!(turn.template_messages(), vec![
            json!({"role":"system","content":"system edit"}),
            json!({"role":"user","content":[
                {"type":"image"}, {"type":"image"}, {"type":"text","text":turn.user},
            ]}),
        ]);
        assert_eq!(sampling.max_new_tokens, MAX_NEW_TOKENS);
        assert_eq!(sampling.temperature, 0.7);
        Ok(format!(r#"{{"target_canvas":{{"aspect_ratio":"9:1"}},{}}}"#, &EDIT[1..EDIT.len()-1]))
    }).unwrap();
    assert_eq!(output, EDIT);
    assert_eq!(plan.output_size, (300, 272));
    let reports = reports.lock().unwrap();
    assert_eq!(reports[0].outcome, PromptEnhancementOutcome::Enhanced);
    assert_eq!(reports[0].mode.as_deref(), Some(MODE_IMAGE_TO_IMAGE));
}

#[test]
fn incomplete_invalid_and_cancelled_expansion_publish_no_effective_prompt() {
    let model = asset_fixture();
    let assets = MagicPromptAssets::load(model.path()).unwrap();
    let (mut request, reports) = request("a café");
    request.enhance_prompt = true;
    let plan = plan_request(&request).unwrap();
    let mode = plan_prompt(&request, &plan).unwrap();
    assert!(resolve_prompt(&request, &plan, mode, None, |_, _| unreachable!()).is_err());
    let mut calls = 0;
    let result = resolve_prompt(&request, &plan, mode, Some(&assets), |_, _| {
        calls += 1;
        Ok(if calls == 1 {
            r#"{"prompt":"brief"}"#
        } else {
            "{}"
        }
        .into())
    });
    assert!(result
        .unwrap_err()
        .to_string()
        .contains("compositional_deconstruction"));
    assert_eq!(calls, 2);
    let result = resolve_prompt(&request, &plan, mode, Some(&assets), |turn, _| {
        assert_eq!(turn.stage, MagicPromptStage::TextToImageBrief);
        request.cancel.cancel();
        Ok(r#"{"prompt":"brief"}"#.into())
    });
    assert!(matches!(result, Err(Error::Canceled)));
    assert!(reports.lock().unwrap().is_empty());
}

#[test]
fn t2i_rejects_a_valid_edit_caption_before_the_sink() {
    let model = asset_fixture();
    let assets = MagicPromptAssets::load(model.path()).unwrap();
    let (mut request, reports) = request("a café");
    request.enhance_prompt = true;
    let plan = plan_request(&request).unwrap();
    let mode = plan_prompt(&request, &plan).unwrap();
    assert_eq!(mode, PromptPlan::TextToImage);
    assert!(
        gen_core_family::ideogram_4_6::caption::verify_raw_caption(EDIT).is_empty(),
        "the mock response must be valid under the edit grammar"
    );
    let error = resolve_prompt(&request, &plan, mode, Some(&assets), |turn, _| {
        Ok(match turn.stage {
            MagicPromptStage::TextToImageBrief => r#"{"prompt":"A café at dawn"}"#,
            MagicPromptStage::TextToImageCaption => EDIT,
            MagicPromptStage::ImageToImage => panic!("edit turn dispatched for a T2I request"),
        }
        .into())
    })
    .unwrap_err();
    assert!(error
        .to_string()
        .contains("returned instruction_caption for a text-to-image prompt"));
    assert!(reports.lock().unwrap().is_empty());
}

#[test]
fn cutoff_requires_end_token_at_the_per_turn_budget() {
    let sampling = MagicPromptSampling {
        max_new_tokens: 2,
        temperature: 0.7,
        top_k: 20,
        top_p: 0.8,
        stop_tokens: [151645, 151643],
        seed: None,
    };
    assert!(sampling.check_completion(&[1]).is_ok());
    assert!(sampling.check_completion(&[1, 151643]).is_ok());
    assert!(sampling.check_completion(&[1, 2]).is_err());
    assert!(sampling.check_completion(&[1, 2, 151645]).is_err());
}

#[test]
fn consumer_can_refuse_normalized_caption_before_it_is_returned() {
    let model = asset_fixture();
    let assets = MagicPromptAssets::load(model.path()).unwrap();
    let (mut request, _) = request("a café");
    request.enhance_prompt = true;
    request.prompt_enhancement = PromptEnhancementSink::new_fallible(|report| {
        assert_eq!(report.original_prompt, "a café");
        assert_eq!(report.effective_prompt, SCENE);
        Err(Error::Msg("caption refused by consumer".into()))
    });
    let plan = plan_request(&request).unwrap();
    let mode = plan_prompt(&request, &plan).unwrap();
    let error = resolve_prompt(&request, &plan, mode, Some(&assets), |turn, _| {
        Ok(match turn.stage {
            MagicPromptStage::TextToImageBrief => r#"{"prompt":"brief"}"#,
            MagicPromptStage::TextToImageCaption => SCENE,
            MagicPromptStage::ImageToImage => unreachable!(),
        }
        .into())
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "caption refused by consumer");
}

#[test]
fn incompatible_processor_or_tokenizer_metadata_is_refused() {
    for (file, from, to) in [
        (
            "processor_config.json",
            "\"patch_size\":16",
            "\"patch_size\":32",
        ),
        (
            "tokenizer_config.json",
            "\"model_max_length\":262144",
            "\"model_max_length\":128",
        ),
    ] {
        let model = asset_fixture();
        let path = model.path().join("magic_prompt_lora").join(file);
        let data = std::fs::read_to_string(&path).unwrap();
        assert!(data.contains(from));
        std::fs::write(&path, data.replace(from, to)).unwrap();
        let error = MagicPromptAssets::load(model.path()).unwrap_err();
        assert!(error.to_string().contains(file));
    }
}

#[cfg(unix)]
#[test]
fn authorized_assets_reject_foreign_links_and_changed_loader_targets() {
    use std::os::unix::fs::symlink;
    let model = asset_fixture();
    let assets = MagicPromptAssets::load(model.path()).unwrap();
    let outside = tempfile::tempdir().unwrap();
    let foreign = outside.path().join("also-a-model.safetensors");
    std::fs::write(&foreign, "foreign bytes").unwrap();
    let target = assets.path(MagicPromptAssetRole::LmHead).unwrap();
    std::fs::remove_file(target).unwrap();
    symlink(foreign, target).unwrap();
    assert!(assets.path(MagicPromptAssetRole::LmHead).is_err());
    assert!(MagicPromptAssets::load(model.path()).is_err());
}

#[test]
fn references_preserve_small_pixels_and_round_trip_larger_thumbnails() {
    let small = rgb(1024, 383, 33);
    assert!(matches!(
        prepare_reference(&small).unwrap(),
        Cow::Borrowed(_)
    ));
    let large = rgb(1500, 1000, 97);
    let output = prepare_reference(&large).unwrap();
    assert!(matches!(output, Cow::Owned(_)));
    assert_eq!((output.width, output.height), (1024, 683));
    assert_eq!(output.pixels.len(), (1024 * 683 * 3) as usize);
    assert!(output.pixels.iter().all(|&pixel| pixel.abs_diff(97) <= 2));
}

#[test]
fn thumbnail_and_jpeg_pixels_match_pillow_13() {
    // Pillow 13.0.0 Image.thumbnail((1024, 1024)) with its default bicubic and reducing gap,
    // followed by the pinned LoRA's quality-90 JPEG stage. FNV-1a covers all RGB bytes.
    for (width, height, out_w, out_h, before_jpeg, after_jpeg) in [
        (
            1500,
            1000,
            1024,
            683,
            0xcf91_ebb6_8417_4207,
            0x1804_13d0_dde3_e95d,
        ),
        (
            4101,
            1331,
            1024,
            332,
            0x0d22_48d4_78ca_9b21,
            0xf0f2_ba7e_545b_4495,
        ),
        (
            1331,
            4101,
            332,
            1024,
            0x5c36_236b_9866_e57e,
            0x152a_880e_9a35_4597,
        ),
        (
            6201,
            127,
            1024,
            21,
            0x240e_c594_b85b_6e59,
            0xde06_f79a_4488_20af,
        ),
    ] {
        let mut image = rgb(width, height, 0);
        for (index, pixel) in image.pixels.chunks_exact_mut(3).enumerate() {
            let x = (index % width as usize) as u32;
            let y = (index / width as usize) as u32;
            pixel.copy_from_slice(&[
                (x * 3 + y * 5) as u8,
                (x * 7 + y * 11) as u8,
                (x * 13 + y * 17) as u8,
            ]);
        }
        let prepared = prepare_reference(&image).unwrap();
        assert_eq!((prepared.width, prepared.height), (out_w, out_h));
        let resized = gen_core::imageops::resize_bicubic_rgb8_reducing_gap_2(
            &image.pixels,
            (width as usize, height as usize),
            (out_w as usize, out_h as usize),
        )
        .unwrap();
        let fingerprint = |bytes: &[u8]| {
            bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            })
        };
        assert_eq!(
            fingerprint(&resized),
            before_jpeg,
            "{width}x{height} thumbnail"
        );
        assert_eq!(
            fingerprint(&prepared.pixels),
            after_jpeg,
            "{width}x{height} JPEG"
        );
    }
}
