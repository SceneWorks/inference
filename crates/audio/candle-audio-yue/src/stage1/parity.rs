//! Stage-1 parity against the Python reference (sc-19380).
//!
//! The fixture `tests/fixtures/yue_stage1_parity.json` is written by
//! `scripts/reference/yue_stage1_reference.py`: YuE-v1 `infer.py`'s per-segment Hugging Face
//! `generate` call (CFG 1.5 → 1.2, top-p 0.93, the library-default top-k 50, repetition penalty 1.1,
//! min 100 new tokens, forced `<EOA>`) plus the epic's allow-list and smart context, on a tiny
//! `LlamaForCausalLM` whose weights are a pure function of the tensor name — rebuilt here
//! bit-identically ([`tiny_weights`]) — with the categorical draw made from candle-llm's SplitMix64
//! stream on both sides. The token streams must match exactly.
//!
//! **Noise floor.** The two sides compute the same float32 forward with different kernels (torch vs
//! candle CPU, and full re-prefill per segment vs this engine's incremental KV cache). Measured on
//! the fixture's first-draw top-64 scores (2026-09-24, CPU): max |Δ| = 1.0e-5 with CFG (mixed
//! log-probabilities, mostly the shared log-normalizer) and 3.8e-6 without (raw logits of magnitude
//! ~8, a few ulp). A token stream can only diverge when a draw lands within that distance of a
//! top-k / top-p / inverse-CDF boundary — a per-draw chance of order 1e-4 at worst over the
//! fixture's ~870 draws — so the streams are asserted equal, not within a tolerance.

use std::collections::HashMap;
use std::path::Path;

use candle_audio::candle_core::{Device, Tensor};
use candle_audio::gen_core::{self, CancelFlag};
use candle_llm::primitives::sampler::SplitMix64;
use candle_llm::primitives::weights::Weights;
use candle_llm::{CausalLm, ModelConfig};
use serde_json::Value;

use super::{SegmentStart, Stage1Lm, Stage1Model, Stage1Step};
use crate::config::{Assets, DecodeConfig, Guidance, Variant, YueRequest};
use crate::engine::{YueEngine, YueEvent};
use crate::stages::StageSet;
use crate::tokenizer::{PromptInput, PromptTokenizer, SegmentPrompt, Stage1Prompt};
use crate::tokens::{split_raw_output, CODEC_OFFSET, EOA};

/// Max |Δ| allowed between this engine's and the reference's first-draw scores (log-probabilities
/// under CFG, raw logits without): 10× the measured floor (1.0e-5). A real defect (a wrong CFG
/// scale, an unmasked unconditional stream) moves them by orders of magnitude more.
const SCORE_TOLERANCE: f32 = 1e-4;

fn fixture() -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/yue_stage1_parity.json");
    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap()
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as u32)
        .collect()
}

fn fnv1a64(name: &str) -> u64 {
    name.bytes().fold(0xCBF2_9CE4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3)
    })
}

/// The reference script's weight generator, bit-identically: `(2u - 1) * scale` in f32 with `u`
/// the SplitMix64 stream seeded by the tensor name's FNV-1a-64, norms all ones, then the bias
/// channel. Returns `(name, shape, row-major values)`.
fn tiny_weights(fx: &Value) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let cfg = &fx["config"];
    let n = |k: &str| cfg[k].as_u64().unwrap() as usize;
    let (h, inter, vocab) = (n("hidden_size"), n("intermediate_size"), n("vocab_size"));
    let kv = n("num_key_value_heads") * (h / n("num_attention_heads"));
    let scale = |k: &str| fx["scales"][k].as_f64().unwrap() as f32;
    let bias = |k: &str| fx["bias"][k].as_f64().unwrap() as f32;
    let mut specs: Vec<(String, Vec<usize>, &str)> =
        vec![("model.embed_tokens.weight".into(), vec![vocab, h], "embed")];
    for l in 0..n("num_hidden_layers") {
        let p = format!("model.layers.{l}");
        specs.extend([
            (format!("{p}.input_layernorm.weight"), vec![h], "norm"),
            (format!("{p}.self_attn.q_proj.weight"), vec![h, h], "attn"),
            (format!("{p}.self_attn.k_proj.weight"), vec![kv, h], "attn"),
            (format!("{p}.self_attn.v_proj.weight"), vec![kv, h], "attn"),
            (format!("{p}.self_attn.o_proj.weight"), vec![h, h], "attn"),
            (
                format!("{p}.post_attention_layernorm.weight"),
                vec![h],
                "norm",
            ),
            (format!("{p}.mlp.gate_proj.weight"), vec![inter, h], "mlp"),
            (format!("{p}.mlp.up_proj.weight"), vec![inter, h], "mlp"),
            (format!("{p}.mlp.down_proj.weight"), vec![h, inter], "mlp"),
        ]);
    }
    specs.push(("model.norm.weight".into(), vec![h], "norm"));
    specs.push(("lm_head.weight".into(), vec![vocab, h], "lm_head"));
    specs
        .into_iter()
        .map(|(name, shape, kind)| {
            let len: usize = shape.iter().product();
            let mut w: Vec<f32> = if kind == "norm" {
                vec![1.0; len]
            } else {
                let s = scale(kind);
                let mut rng = SplitMix64::new(fnv1a64(&name));
                (0..len)
                    .map(|_| {
                        use candle_llm::primitives::sampler::TokenRng;
                        (rng.next_f32() * 2.0 - 1.0) * s
                    })
                    .collect()
            };
            let cols = *shape.last().unwrap();
            if name == "model.embed_tokens.weight" {
                w.iter_mut()
                    .step_by(cols)
                    .for_each(|x| *x = bias("embedChannel"));
            } else if name.ends_with("o_proj.weight") || name.ends_with("down_proj.weight") {
                w[..cols].iter_mut().for_each(|x| *x = 0.0);
            } else if name == "lm_head.weight" {
                w.iter_mut().step_by(cols).for_each(|x| *x = 0.0);
                for row in CODEC_OFFSET as usize..CODEC_OFFSET as usize + 1024 {
                    w[row * cols] = bias("cb0");
                }
                w[EOA as usize * cols] = bias("eoa");
            }
            (name, shape, w)
        })
        .collect()
}

fn tiny_tensors(fx: &Value, device: &Device) -> HashMap<String, Tensor> {
    tiny_weights(fx)
        .into_iter()
        .map(|(name, shape, w)| (name, Tensor::from_vec(w, shape, device).unwrap()))
        .collect()
}

/// The tiny reference model on the CPU (f32 compute).
fn tiny_model(fx: &Value) -> CausalLm {
    let device = Device::Cpu;
    let weights = Weights::from_map(tiny_tensors(fx, &device), device);
    let cfg = ModelConfig::from_json(&fx["config"]).unwrap();
    CausalLm::from_weights_format(&weights, "", cfg, None).unwrap()
}

/// Stage `fx`'s tiny model as a production snapshot directory (config, weights, a word-level
/// tokenizer.json the provider requires) under `dir`.
pub(crate) fn write_tiny_snapshot(fx: &Value, dir: &Path) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), fx["config"].to_string()).unwrap();
    candle_audio::candle_core::safetensors::save(
        &tiny_tensors(fx, &Device::Cpu),
        dir.join("model.safetensors"),
    )
    .unwrap();
    let tokenizer = serde_json::json!({
        "version": "1.0",
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "vocab": {"<unk>": 0, "<s>": 1, "</s>": 2}, "unk_token": "<unk>"}
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
}

fn decode_config(d: &Value, guided: bool) -> DecodeConfig {
    let f = |k: &str| d[k].as_f64().unwrap() as f32;
    let u = |k: &str| d[k].as_u64().unwrap() as u32;
    DecodeConfig {
        max_new_tokens: u("maxNewTokens"),
        min_new_tokens: u("minNewTokens"),
        repetition_penalty: f("repetitionPenalty"),
        top_p: f("topP"),
        top_k: u("topK"),
        temperature: f("temperature"),
        guidance: if guided {
            Guidance::On {
                first: d["guidance"][0].as_f64().unwrap() as f32,
                rest: d["guidance"][1].as_f64().unwrap() as f32,
            }
        } else {
            Guidance::Off
        },
    }
}

/// What one direct-driven render produced.
struct Render {
    /// Per segment: the generated tokens with the closing `<EOA>` (sampled or forced).
    segments: Vec<Vec<u32>>,
    ended_by: Vec<&'static str>,
    sequence: Vec<u32>,
    first_scores: Vec<Vec<f32>>,
}

/// The render bound the engine hands `begin_render` for these segment blocks.
fn bound(prompts: &[Vec<u32>], decode: &DecodeConfig) -> usize {
    crate::stage1::render_positions(prompts.iter().map(Vec::as_slice), decode.max_new_tokens)
}

/// Drive `lm` over `prompts` with the engine's loop shape (budgeted `step`s, then `end_segment`).
fn render(lm: &mut Stage1Lm, prompts: &[Vec<u32>], decode: &DecodeConfig, seed: u64) -> Render {
    lm.begin_render(seed, bound(prompts, decode)).unwrap();
    let (mut segments, mut ended_by) = (Vec::new(), Vec::new());
    for (index, prompt) in prompts.iter().enumerate() {
        lm.begin_segment(&SegmentStart {
            index,
            prompt,
            guidance_scale: decode.guidance.scale_for(index),
            decode,
        })
        .unwrap();
        let mut tokens = Vec::new();
        let mut how = "budget";
        while tokens.len() < decode.max_new_tokens as usize {
            match lm.step().unwrap() {
                Stage1Step::Token(t) => tokens.push(t),
                Stage1Step::EndOfAudio => {
                    how = "eoa";
                    break;
                }
            }
        }
        lm.end_segment().unwrap();
        tokens.push(EOA);
        segments.push(tokens);
        ended_by.push(how);
    }
    Render {
        segments,
        ended_by,
        sequence: lm.sequence().to_vec(),
        first_scores: lm.first_scores.clone(),
    }
}

fn prompts(fx: &Value) -> Vec<Vec<u32>> {
    fx["prompts"].as_array().unwrap().iter().map(ids).collect()
}

fn seed(fx: &Value) -> u64 {
    fx["decode"]["seed"].as_u64().unwrap()
}

/// Max |Δ| between `ours` and the reference's top-64 first-draw scores, per segment.
fn score_gap(ours: &[Vec<f32>], reference: &Value) -> f32 {
    let reference = reference.as_array().unwrap();
    assert_eq!(
        ours.len(),
        reference.len(),
        "one first-draw row per segment"
    );
    let mut gap = 0.0f32;
    for (row, top) in ours.iter().zip(reference) {
        for pair in top.as_array().unwrap() {
            let id = pair[0].as_u64().unwrap() as usize;
            let want = pair[1].as_f64().unwrap() as f32;
            gap = gap.max((row[id] - want).abs());
        }
    }
    gap
}

fn check_run(run_key: &str, guided: bool) {
    let fx = fixture();
    let run = &fx["runs"][run_key];
    let mut lm = Stage1Lm::from_model(tiny_model(&fx)).unwrap();
    let got = render(
        &mut lm,
        &prompts(&fx),
        &decode_config(&run["decode"], guided),
        seed(&fx),
    );

    let gap = score_gap(&got.first_scores, &run["firstScoresTop64"]);
    eprintln!("{run_key}: first-draw score max |Δ| = {gap:e}");
    assert!(gap <= SCORE_TOLERANCE, "{run_key}: score gap {gap:e}");

    let want: Vec<Vec<u32>> = run["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(ids)
        .collect();
    for (i, (g, w)) in got.segments.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{run_key}: segment {i} token stream");
    }
    assert_eq!(got.segments.len(), want.len());
    let ended: Vec<&str> = run["endedBy"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(got.ended_by, ended, "{run_key}: segment endings");
    assert_eq!(got.sequence, ids(&run["sequence"]), "{run_key}: raw output");

    let split = split_raw_output(&got.sequence, 0).unwrap();
    assert_eq!(
        split.vocals,
        ids(&run["split"]["vocals"]),
        "{run_key}: vocals"
    );
    assert_eq!(
        split.instrumental,
        ids(&run["split"]["instrumental"]),
        "{run_key}: instrumental"
    );
}

#[test]
#[ignore = "model inference; explicit model workflow only"]
fn guided_render_matches_the_reference_token_for_token() {
    check_run("guidance", true);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::guided_render_matches_the_reference_token_for_token");
}

#[test]
#[ignore = "model inference; explicit model workflow only"]
fn unguided_render_matches_the_reference_token_for_token() {
    check_run("noGuidance", false);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::unguided_render_matches_the_reference_token_for_token");
}

/// Every segment ends at the budget and the context never overflows, so each forced `<EOA>` must
/// reach the next segment through the incremental KV cache — not a smart-context rebuild from the
/// full sequence, which would hide a forced `<EOA>` missing from the cache window.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn budget_ended_segments_carry_the_forced_eoa_into_the_cache() {
    check_run("budgetOnly", true);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::budget_ended_segments_carry_the_forced_eoa_into_the_cache");
}

/// Drive the fixture's `run_key` render, asserting per step that no decode step copies cached K/V
/// or builds a host mask and that the KV buffers never move, and that the cache holds exactly
/// `capacity` positions. Returns `(decode steps, smart-context rewinds)`.
fn assert_bounded_decode(run_key: &str, capacity: usize) -> (usize, usize) {
    use candle_llm::primitives::kv_cache::{kv_materialize_count, KvCache};
    let fx = fixture();
    let run = &fx["runs"][run_key];
    let decode = decode_config(&run["decode"], true);
    let mut lm = Stage1Lm::from_model(tiny_model(&fx)).unwrap();
    lm.begin_render(seed(&fx), bound(&prompts(&fx), &decode))
        .unwrap();
    let (mut buffers, mut steps, mut rewinds, mut cached) = (None, 0usize, 0usize, 0i32);
    for (index, prompt) in prompts(&fx).iter().enumerate() {
        lm.begin_segment(&SegmentStart {
            index,
            prompt,
            guidance_scale: decode.guidance.scale_for(index),
            decode: &decode,
        })
        .unwrap();
        let cache = lm.kv_cache().expect("a segment holds the cache");
        assert_eq!(cache.capacity(), capacity, "{run_key}: KV capacity");
        assert_eq!(cache.batch_size(), 2);
        if cache.offset() < cached + prompt.len() as i32 {
            rewinds += 1;
        }
        let addresses = cache.storage_addresses(0).unwrap();
        assert_eq!(
            *buffers.get_or_insert(addresses),
            addresses,
            "segment {index}: the KV cache was reallocated"
        );
        let (materialized, masks) = (kv_materialize_count(), lm.host_mask_builds);
        for _ in 0..decode.max_new_tokens {
            let ended = matches!(lm.step().unwrap(), Stage1Step::EndOfAudio);
            steps += 1;
            assert_eq!(
                kv_materialize_count(),
                materialized,
                "segment {index}, step {steps}: a decode step copied cached K/V"
            );
            assert_eq!(
                lm.host_mask_builds, masks,
                "segment {index}, step {steps}: a decode step built a host mask"
            );
            assert_eq!(
                lm.kv_cache().unwrap().storage_addresses(0).unwrap(),
                addresses
            );
            if ended {
                break;
            }
        }
        lm.end_segment().unwrap();
        cached = lm.kv_cache().unwrap().offset();
    }
    (steps, rewinds)
}

/// sc-19373 performance regression: a decode step's work beyond attention is O(1), and the KV
/// cache is sized to the render, not the model context. Over both CFG fixture renders no decode
/// step copies cached K/V (no growing-cache `cat`, no `repeat_kv` expansion, no transposed-key
/// copy — candle-llm's materialization counter stays put) or builds a host attention mask, and the
/// cache is allocated once: its buffers never move across every step, segment and the guided
/// render's smart-context rebuild (a rewind, not a reallocation).
///
/// Capacity is `min(render bound, context)`: the budget-only render's bound (every segment block
/// plus 4 × (20 + 1)) is well under the 480-position context, so its cache is exactly the bound;
/// the guided render's bound (4 × (130 + 1) generated) outgrows the context — that is why it
/// shortens — so its cache is the context.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn decode_steps_neither_copy_the_kv_cache_nor_build_a_mask() {
    let fx = fixture();
    let context = fx["config"]["max_position_embeddings"].as_u64().unwrap() as usize;
    let prompts = prompts(&fx);
    let budget_only = bound(
        &prompts,
        &decode_config(&fx["runs"]["budgetOnly"]["decode"], true),
    );
    let block_total: usize = prompts.iter().map(Vec::len).sum();
    assert_eq!(budget_only, block_total + prompts.len() * (20 + 1));
    assert!(budget_only < context, "{budget_only} vs {context}");
    let (steps, rewinds) = assert_bounded_decode("budgetOnly", budget_only);
    assert_eq!((steps, rewinds), (4 * 20, 0));

    let guided = bound(
        &prompts,
        &decode_config(&fx["runs"]["guidance"]["decode"], true),
    );
    assert!(guided > context, "{guided} vs {context}");
    let (steps, rewinds) = assert_bounded_decode("guidance", context);
    assert!(steps > 100, "{steps} decode steps exercised");
    assert_eq!(
        rewinds, 1,
        "the last segment's smart-context rebuild rewinds the cache"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::decode_steps_neither_copy_the_kv_cache_nor_build_a_mask");
}

/// A render bound that does not cover the segments run is refused at the segment that would
/// outgrow the cache — before any write — rather than failing mid-decode; the next render with an
/// adequate bound reallocates and decodes normally.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn a_segment_beyond_the_render_bound_is_refused_before_it_decodes() {
    let fx = fixture();
    let decode = decode_config(&fx["runs"]["budgetOnly"]["decode"], true);
    let prompts = prompts(&fx);
    let mut lm = Stage1Lm::from_model(tiny_model(&fx)).unwrap();
    // Sized for the first segment only.
    lm.begin_render(1, bound(&prompts[..1], &decode)).unwrap();
    let start = |index: usize| SegmentStart {
        index,
        prompt: &prompts[index],
        guidance_scale: decode.guidance.scale_for(index),
        decode: &decode,
    };
    lm.begin_segment(&start(0)).unwrap();
    while !matches!(lm.step().unwrap(), Stage1Step::EndOfAudio) {
        if lm.sequence().len() >= prompts[0].len() + decode.max_new_tokens as usize {
            break;
        }
    }
    lm.end_segment().unwrap();
    let before = lm.sequence().to_vec();
    let err = lm.begin_segment(&start(1)).unwrap_err().to_string();
    assert!(err.contains("KV positions"), "{err}");
    assert_eq!(
        lm.sequence(),
        before,
        "a refused segment leaves the sequence"
    );
    // An adequate bound renders all four segments.
    let got = render(&mut lm, &prompts, &decode, 1);
    assert_eq!(got.segments.len(), 4);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::a_segment_beyond_the_render_bound_is_refused_before_it_decodes");
}

/// Sequence length the cache would hold before segment `index`'s shortening check, with no
/// shortening: every prompt block up to and including `index`, plus the earlier segments' output.
fn unshortened_len(fx: &Value, run: &Value, index: usize) -> u64 {
    let prompts: usize = fx["prompts"].as_array().unwrap()[..=index]
        .iter()
        .map(|p| p.as_array().unwrap().len())
        .sum();
    let generated: usize = run["segments"].as_array().unwrap()[..index]
        .iter()
        .map(|s| s.as_array().unwrap().len())
        .sum();
    (prompts + generated) as u64
}

#[test]
fn the_budget_only_run_never_shortens_and_ends_every_segment_at_the_budget() {
    let fx = fixture();
    let run = &fx["runs"]["budgetOnly"];
    let max_new = run["decode"]["maxNewTokens"].as_u64().unwrap() as usize;
    for (i, (seg, how)) in run["segments"]
        .as_array()
        .unwrap()
        .iter()
        .zip(run["endedBy"].as_array().unwrap())
        .enumerate()
    {
        assert_eq!(how, "budget", "segment {i}");
        assert_eq!(seg.as_array().unwrap().len(), max_new + 1, "segment {i}");
        let window = run["windowLengths"][i].as_u64().unwrap();
        assert_eq!(
            window,
            unshortened_len(&fx, run, i),
            "segment {i} was shortened"
        );
    }
}

#[test]
fn the_fixture_exercises_both_endings_the_smart_context_and_the_min_new_floor() {
    let fx = fixture();
    let min_new = fx["decode"]["minNewTokens"].as_u64().unwrap() as usize;
    let max_new = fx["decode"]["maxNewTokens"].as_u64().unwrap() as usize;
    let mut endings = Vec::new();
    for key in ["guidance", "noGuidance"] {
        let run = &fx["runs"][key];
        for (seg, how) in run["segments"]
            .as_array()
            .unwrap()
            .iter()
            .zip(run["endedBy"].as_array().unwrap())
        {
            let n = seg.as_array().unwrap().len() - 1; // tokens before the closing <EOA>
            assert!(n >= min_new, "no segment ends before the floor");
            endings.push((how.as_str().unwrap().to_string(), n == max_new));
        }
        // The last segment's window was shortened (the sequence outgrew the context budget).
        let windows = run["windowLengths"].as_array().unwrap();
        let prompt_total: usize = fx["prompts"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_array().unwrap().len())
            .sum();
        let full = prompt_total
            + run["segments"]
                .as_array()
                .unwrap()
                .iter()
                .take(windows.len() - 1)
                .map(|s| s.as_array().unwrap().len())
                .sum::<usize>();
        assert!(windows.last().unwrap().as_u64().unwrap() < full as u64);
    }
    assert!(endings.contains(&("eoa".into(), false)), "{endings:?}");
    assert!(endings.contains(&("budget".into(), true)), "{endings:?}");
}

/// The golden depends on each knob: flipping one (the CFG schedule, the min-new floor, the
/// repetition penalty, top-k) changes the stream. Guards against a golden the engine would match
/// with a knob silently ignored.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn each_decode_knob_moves_the_stream() {
    let fx = fixture();
    let want: Vec<Vec<u32>> = fx["runs"]["guidance"]["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(ids)
        .collect();
    let base = decode_config(&fx["decode"], true);
    let variants = [
        DecodeConfig {
            guidance: Guidance::On {
                first: 1.2,
                rest: 1.5,
            },
            ..base
        },
        DecodeConfig {
            min_new_tokens: 0,
            ..base
        },
        DecodeConfig {
            repetition_penalty: 1.0,
            ..base
        },
        DecodeConfig { top_k: 0, ..base },
    ];
    let mut lm = Stage1Lm::from_model(tiny_model(&fx)).unwrap();
    for (i, d) in variants.iter().enumerate() {
        let got = render(&mut lm, &prompts(&fx), d, seed(&fx));
        assert_ne!(got.segments, want, "variant {i} must change the stream");
    }
    // …and the seed is the render's only randomness.
    let again = render(&mut lm, &prompts(&fx), &base, seed(&fx));
    assert_eq!(again.segments, want);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::each_decode_knob_moves_the_stream");
}

#[test]
fn smart_context_matches_the_reference_shorten_input() {
    for case in fixture()["shortenCases"].as_array().unwrap() {
        // Stage 1 shortens through the canonical `tokenizer::shorten_context`; this fixture (from
        // the stage-1 reference producer) is a second, independent parity proof of it.
        let got = crate::tokenizer::shorten_context(
            &ids(&case["seq"]),
            case["maxContext"].as_u64().unwrap() as usize,
        );
        assert_eq!(got, ids(&case["out"]), "{}", case["name"]);
    }
}

#[test]
fn split_matches_the_reference_save() {
    for case in fixture()["splitCases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let got = split_raw_output(
            &ids(&case["raw"]),
            case["skipPairs"].as_u64().unwrap() as usize,
        );
        match case.get("error") {
            Some(e) => assert!(got.is_err(), "{name}: the reference refuses ({e})"),
            None => {
                let got = got.unwrap_or_else(|e| panic!("{name}: {e}"));
                assert_eq!(got.vocals, ids(&case["vocals"]), "{name}: vocals");
                assert_eq!(got.instrumental, ids(&case["instrumental"]), "{name}");
            }
        }
    }
}

#[test]
fn tiny_weights_match_the_reference_generator() {
    let fx = fixture();
    for (name, _, w) in tiny_weights(&fx) {
        let want = fx["tensorSums"][&name].as_f64().unwrap();
        let got: f64 = w.iter().map(|&x| f64::from(x)).sum();
        assert!(
            (got - want).abs() <= 1e-9 * want.abs().max(1.0),
            "{name}: sum {got} vs reference {want}"
        );
    }
}

/// Production wiring: `stage1::load` (the `StageSet::production` loader) loads a staged snapshot
/// through candle-llm's provider — no `Unsupported` refusal — and decodes inside the allow-list.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn production_load_decodes_a_staged_snapshot() {
    let fx = fixture();
    let root = tempfile::tempdir().unwrap();
    write_tiny_snapshot(&fx, root.path());
    let assets = Assets {
        stage1: root.path().into(),
        stage2: "/unused".into(),
        xcodec: "/unused".into(),
    };
    let mut lm = (StageSet::production().stage1)(&assets, None).expect("stage 1 loads");
    let decode = decode_config(&fx["decode"], true);
    lm.begin_render(7, bound(&prompts(&fx)[..1], &decode))
        .unwrap();
    lm.begin_segment(&SegmentStart {
        index: 0,
        prompt: &prompts(&fx)[0],
        guidance_scale: decode.guidance.scale_for(0),
        decode: &decode,
    })
    .unwrap();
    for _ in 0..8 {
        match lm.step().unwrap() {
            Stage1Step::Token(t) => {
                assert!((CODEC_OFFSET..=crate::tokens::STAGE1_ALLOW_MAX).contains(&t))
            }
            Stage1Step::EndOfAudio => panic!("<EOA> before the min-new-tokens floor"),
        }
    }
    lm.end_segment().unwrap();

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::production_load_decodes_a_staged_snapshot");
}

/// A prompt builder that returns the fixture's blocks, so the engine drives the reference prompts.
struct FixturePrompts(Vec<Vec<u32>>);

impl PromptTokenizer for FixturePrompts {
    fn build(&self, _: &PromptInput<'_>) -> gen_core::Result<Stage1Prompt> {
        Ok(Stage1Prompt {
            segments: self
                .0
                .iter()
                .enumerate()
                .map(|(i, ids)| SegmentPrompt {
                    label: format!("s{i}"),
                    ids: ids.clone(),
                })
                .collect(),
        })
    }
}

/// Stage 1 wrapped to count steps and trip `cancel` on the `trip_at`-th.
struct Tripping {
    inner: Stage1Lm,
    steps: std::sync::Arc<std::sync::Mutex<usize>>,
    trip: Option<(usize, CancelFlag)>,
}

impl Stage1Model for Tripping {
    fn begin_render(&mut self, seed: u64, max_positions: usize) -> gen_core::Result<()> {
        self.inner.begin_render(seed, max_positions)
    }
    fn begin_segment(&mut self, s: &SegmentStart<'_>) -> gen_core::Result<()> {
        self.inner.begin_segment(s)
    }
    fn step(&mut self) -> gen_core::Result<Stage1Step> {
        let mut steps = self.steps.lock().unwrap();
        *steps += 1;
        if let Some((at, flag)) = &self.trip {
            if *steps == *at {
                flag.cancel();
            }
        }
        self.inner.step()
    }
    fn end_segment(&mut self) -> gen_core::Result<()> {
        self.inner.end_segment()
    }
}

fn engine_with_tiny_stage1(
    trip: Option<(usize, CancelFlag)>,
) -> (
    YueEngine,
    YueRequest,
    std::sync::Arc<std::sync::Mutex<usize>>,
) {
    let fx = fixture();
    let blocks = prompts(&fx);
    let steps = std::sync::Arc::new(std::sync::Mutex::new(0));
    let mut stages = StageSet::stubs();
    stages.tokenizer = std::sync::Arc::new(move |_: &Assets| {
        Ok(Box::new(FixturePrompts(blocks.clone())) as Box<dyn PromptTokenizer>)
    });
    let (s, fx2) = (steps.clone(), fx.clone());
    stages.stage1 = std::sync::Arc::new(move |_: &Assets, _| {
        Ok(Box::new(Tripping {
            inner: Stage1Lm::from_model(tiny_model(&fx2))?,
            steps: s.clone(),
            trip: trip.clone(),
        }) as Box<dyn Stage1Model>)
    });
    let assets = Assets {
        stage1: "/unused".into(),
        stage2: "/unused".into(),
        xcodec: "/unused".into(),
    };
    let variant = Variant::ALL[0];
    let mut req = YueRequest::new("pop", "[verse]\na\n[chorus]\nb\n[bridge]\nc\n[outro]\nd");
    req.segments = 4;
    req.seed = seed(&fx);
    req.decode = decode_config(&fx["decode"], true);
    (YueEngine::new(variant, assets, None, stages), req, steps)
}

/// AC2: the segment loop over the real stage 1 reports one finished-segment event per segment
/// (carrying the reference's token counts) and renders through the downstream stages.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn engine_reports_each_segment_once_over_the_real_stage1() {
    let fx = fixture();
    let (engine, req, _) = engine_with_tiny_stage1(None);
    let mut events = Vec::new();
    let out = engine
        .render(&req, &CancelFlag::new(), &mut |e| events.push(e))
        .unwrap();
    assert!(!out.mix.is_empty());
    let finished: Vec<usize> = events
        .iter()
        .filter_map(|e| match e {
            YueEvent::SegmentFinished { tokens, .. } => Some(*tokens),
            _ => None,
        })
        .collect();
    // The engine counts generated audio tokens: neither a sampled nor a forced <EOA> is one.
    let want: Vec<usize> = fx["runs"]["guidance"]["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s.as_array().unwrap().len() - 1)
        .collect();
    assert_eq!(finished, want);
    let started = events
        .iter()
        .filter(|e| matches!(e, YueEvent::SegmentStarted { .. }))
        .count();
    assert_eq!(started, 4);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::engine_reports_each_segment_once_over_the_real_stage1");
}

/// AC2: a cancel raised mid-segment stops the real stage 1 within one decode step.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn cancel_stops_the_real_stage1_within_one_step() {
    let cancel = CancelFlag::new();
    let (engine, req, steps) = engine_with_tiny_stage1(Some((150, cancel.clone())));
    let err = engine.render(&req, &cancel, &mut |_| {}).unwrap_err();
    assert!(matches!(err, gen_core::Error::Canceled), "{err:?}");
    assert_eq!(
        *steps.lock().unwrap(),
        150,
        "no step after the one that saw the cancel"
    );

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::cancel_stops_the_real_stage1_within_one_step");
}

/// A guidance scale of exactly 1 is no guidance: it reproduces the unguided reference stream and
/// runs batch-of-1 (no unconditional row computed only to be discarded).
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn unit_guidance_scale_is_no_guidance_on_one_row() {
    let fx = fixture();
    let decode = DecodeConfig {
        guidance: Guidance::On {
            first: 1.0,
            rest: 1.0,
        },
        ..decode_config(&fx["decode"], false)
    };
    let mut lm = Stage1Lm::from_model(tiny_model(&fx)).unwrap();
    let got = render(&mut lm, &prompts(&fx), &decode, seed(&fx));
    assert_eq!(lm.cache_rows(), 1);
    let want: Vec<Vec<u32>> = fx["runs"]["noGuidance"]["segments"]
        .as_array()
        .unwrap()
        .iter()
        .map(ids)
        .collect();
    assert_eq!(got.segments, want);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::unit_guidance_scale_is_no_guidance_on_one_row");
}

/// The engine's split skips the prompt's ICL reference pair: a segment-0 prompt block carrying a
/// complete `<SOA>…<EOA>` reference block yields the same tracks as the reference `save` with
/// `range_begin = 1` (fixture case `icl_reference_pair_is_skipped`).
#[test]
fn engine_split_skips_the_icl_reference_pair() {
    let fx = fixture();
    let case = fx["splitCases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["name"] == "icl_reference_pair_is_skipped")
        .unwrap();
    let raw = ids(&case["raw"]);
    // The generated segment is everything after the last `<SOA><xcodec>` up to the final `<EOA>`.
    let last_soa = raw.iter().rposition(|&t| t == crate::tokens::SOA).unwrap();
    let block = raw[..last_soa + 2].to_vec();
    let generated = raw[last_soa + 2..raw.len() - 1].to_vec();
    let prompt = Stage1Prompt {
        segments: vec![SegmentPrompt {
            label: "verse".into(),
            ids: block,
        }],
    };
    let tracks = crate::engine::stage1_tracks(&prompt, &[generated]).unwrap();
    assert_eq!(tracks.vocals, ids(&case["vocals"]));
    assert_eq!(tracks.instrumental, ids(&case["instrumental"]));
}

/// A stage 1 that emits a fixed token list per segment, then `<EOA>`.
struct Scripted(Vec<u32>, usize);

impl Stage1Model for Scripted {
    fn begin_render(&mut self, _: u64, _: usize) -> gen_core::Result<()> {
        Ok(())
    }
    fn begin_segment(&mut self, _: &SegmentStart<'_>) -> gen_core::Result<()> {
        self.1 = 0;
        Ok(())
    }
    fn step(&mut self) -> gen_core::Result<Stage1Step> {
        self.1 += 1;
        Ok(match self.0.get(self.1 - 1) {
            Some(&t) => Stage1Step::Token(t),
            None => Stage1Step::EndOfAudio,
        })
    }
    fn end_segment(&mut self) -> gen_core::Result<()> {
        Ok(())
    }
}

/// A mid-track token beyond codebook 0 (which the allow-list admits) is refused before stage 2,
/// where the reference's `offset_tok_ids` asserts on it.
#[test]
fn engine_refuses_a_beyond_codebook0_code_before_stage2() {
    use crate::tokens::codec_token;
    let mut stages = StageSet::stubs();
    let tokens = vec![
        codec_token(0, 1),
        codec_token(0, 2),
        codec_token(1, 5),
        codec_token(0, 3),
    ];
    stages.stage1 = std::sync::Arc::new(move |_: &Assets, _| {
        Ok(Box::new(Scripted(tokens.clone(), 0)) as Box<dyn Stage1Model>)
    });
    let assets = Assets {
        stage1: "/unused".into(),
        stage2: "/unused".into(),
        xcodec: "/unused".into(),
    };
    let engine = YueEngine::new(Variant::ALL[0], assets, None, stages);
    let mut events = Vec::new();
    let err = engine
        .render(
            &YueRequest::new("pop", "[verse]\nla"),
            &CancelFlag::new(),
            &mut |e| events.push(e),
        )
        .unwrap_err();
    assert!(err.to_string().contains("outside codebook 0"), "{err}");
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, YueEvent::StageLoaded(crate::engine::Stage::Stage2))),
        "stage 2 must not load"
    );
}

/// OPT-20 (SW-7447) AC1: host-streamed YuE stage-1 decode (1-layer and 2-layer windows, both CFG
/// batch-of-2 and unguided batch-of-1, and via snapshot load) matches resident logits and token
/// streams while dropping peak device weight residency to 1 layer plus trunk.
#[test]
#[ignore = "model inference; explicit model workflow only"]
fn streamed_stage1_decode_matches_resident_and_bounds_device_weight_peak() {
    use super::LayerResidency;

    let fx = fixture();
    let prompts = prompts(&fx);
    let seed = seed(&fx);
    let guided = decode_config(&fx["runs"]["budgetOnly"]["decode"], true);
    let unguided = decode_config(&fx["runs"]["budgetOnly"]["decode"], false);

    let mut resident = Stage1Lm::from_model(tiny_model(&fx)).unwrap();
    let resident_wr = resident.weight_residency();
    assert_eq!(resident.residency(), LayerResidency::Resident);
    assert_eq!(resident_wr.stream_window, None);
    assert_eq!(resident_wr.host_bytes, 0);

    let ref_guided = render(&mut resident, &prompts, &guided, seed);
    let ref_unguided = render(&mut resident, &prompts, &unguided, seed);

    for window in [1usize, 2] {
        let mut streamed = Stage1Lm::from_model(tiny_model(&fx))
            .unwrap()
            .with_host_streaming(window)
            .unwrap();
        let wr = streamed.weight_residency();
        assert_eq!(
            streamed.residency(),
            LayerResidency::HostStreamed { window }
        );
        assert_eq!(wr.stream_window, Some(window));
        assert_eq!(wr.all_layers_bytes, resident_wr.all_layers_bytes);
        assert_eq!(
            wr.peak_device_bytes,
            wr.trunk_device_bytes + wr.peak_window_layer_bytes
        );
        assert_eq!(wr.host_bytes, wr.trunk_host_bytes + wr.all_layers_bytes);
        if window < wr.num_layers {
            assert!(
                wr.peak_device_bytes < resident_wr.peak_device_bytes,
                "window={window}: streamed peak {} must be below resident {}",
                wr.peak_device_bytes,
                resident_wr.peak_device_bytes
            );
        }

        for (label, cfg, expected) in [
            ("guided", &guided, &ref_guided),
            ("unguided", &unguided, &ref_unguided),
        ] {
            let got = render(&mut streamed, &prompts, cfg, seed);
            assert_eq!(
                got.segments, expected.segments,
                "window={window} {label}: streamed token stream diverged"
            );
            assert_eq!(
                got.sequence, expected.sequence,
                "window={window} {label}: streamed full sequence diverged"
            );
            assert_eq!(got.first_scores.len(), expected.first_scores.len());
            let max_diff = got
                .first_scores
                .iter()
                .zip(&expected.first_scores)
                .flat_map(|(a, b)| a.iter().zip(b).map(|(x, y)| (x - y).abs()))
                .fold(0.0f32, f32::max);
            assert!(
                max_diff <= SCORE_TOLERANCE,
                "window={window} {label}: streamed logits max |Δ| = {max_diff:e}"
            );
        }
    }

    // Exercise the snapshot load path (`Stage1Lm::load_with_residency_on_device`) at window=1.
    let root = tempfile::tempdir().unwrap();
    write_tiny_snapshot(&fx, root.path());
    let mut from_disk = Stage1Lm::load_with_residency_on_device(
        root.path(),
        None,
        LayerResidency::SINGLE_LAYER,
        &Device::Cpu,
        None,
    )
    .unwrap();
    let disk_wr = from_disk.weight_residency();
    assert_eq!(disk_wr.stream_window, Some(1));
    assert_eq!(
        disk_wr.peak_window_layer_bytes * (disk_wr.num_layers as u64),
        disk_wr.all_layers_bytes
    );
    assert!(disk_wr.peak_device_bytes < resident_wr.peak_device_bytes);
    let got_disk = render(&mut from_disk, &prompts, &guided, seed);
    assert_eq!(got_disk.segments, ref_guided.segments);
    assert_eq!(got_disk.sequence, ref_guided.sequence);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::streamed_stage1_decode_matches_resident_and_bounds_device_weight_peak");
}

/// OPT-19 (SW-7446) AC1/AC2 portable synthetic parity proof: drives YuE Stage 1's `B=1`
/// (`Stage1B1GraphModel`) and batched `B=2` CFG (`Stage1CfgGraphModel` /
/// `CausalLm::decode_logits_cfg_device_step`) adapters through `candle-llm`'s `GraphRunner`,
/// matching eager `CausalLm::decode_logits` logits within `1e-4`, and verifies off-CUDA /
/// `HostStreamed` `Stage1Lm` skips CUDA graphs with zero workspace bytes.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn cuda_graph_device_step_b1_and_cfg_match_eager_logits() {
    use candle_audio::cuda_graph::CudaGraphPolicy;
    use candle_llm::decode::{GraphRunner, StepModel, StepRequest};
    use candle_llm::primitives::{DecodeCache, KvCache, SendStaticStepKvCache, StaticKvCache};

    use super::lm::{Stage1B1GraphModel, Stage1CfgGraphCache, Stage1CfgGraphModel};

    let fx = fixture();
    let model = tiny_model(&fx);
    let prompt = &prompts(&fx)[0];
    let step_tokens = [
        CODEC_OFFSET + 3,
        CODEC_OFFSET + 17,
        CODEC_OFFSET + 42,
        CODEC_OFFSET + 5,
    ];
    let capacity = prompt.len() + step_tokens.len() + 2;

    // 1. B=1: `Stage1B1GraphModel` + `GraphRunner` vs eager `StaticKvCache` + `decode_logits`.
    let layout = model.kv_layout();
    let shape = layout.layers.iter().flatten().next().unwrap();
    let mut eager_b1 = StaticKvCache::with_value_dim(
        layout.layers.len(),
        1,
        shape.kv_heads,
        shape.key_dim,
        shape.value_dim,
        capacity,
        layout.dtype,
        &shape.device,
    )
    .unwrap();
    let prompt_ids = Tensor::from_vec(prompt.clone(), (1, prompt.len()), &Device::Cpu).unwrap();
    let _ = model
        .decode_logits(&prompt_ids, &mut eager_b1 as &mut dyn KvCache, 0)
        .unwrap();

    let mut graph_b1 = SendStaticStepKvCache::try_new(
        model
            .new_static_cache(capacity)
            .unwrap()
            .with_device_positions()
            .unwrap(),
    )
    .unwrap();
    let b1_model = Stage1B1GraphModel(&model);
    let prompt_i32: Vec<i32> = prompt.iter().map(|&t| t as i32).collect();
    let _ = b1_model
        .forward_step(&mut graph_b1, StepRequest::last(&prompt_i32).as_prefill())
        .unwrap();
    let b1_runner = GraphRunner::new(&b1_model);
    for (i, &tok) in step_tokens.iter().enumerate() {
        let pos = prompt.len() as i32 + i as i32;
        let ids = Tensor::from_vec(vec![tok], (1, 1), &Device::Cpu).unwrap();
        let want = model
            .decode_logits(&ids, &mut eager_b1 as &mut dyn KvCache, pos)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let got = b1_runner
            .forward_step(&mut graph_b1, StepRequest::last(&[tok as i32]))
            .unwrap()
            .logits
            .to_vec2::<f32>()
            .unwrap();
        let max_diff = want[0]
            .iter()
            .zip(&got[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "Stage 1 B=1 step {i} logits diverged: max |Δ| = {max_diff}"
        );
    }

    // 2. B=2 CFG: `Stage1CfgGraphModel` + `GraphRunner` vs independent eager pos & neg caches
    //    (pos prefilled on full `prompt`, neg prefilled on `prompt[last]` only).
    let mut eager_pos = StaticKvCache::with_value_dim(
        layout.layers.len(),
        1,
        shape.kv_heads,
        shape.key_dim,
        shape.value_dim,
        capacity,
        layout.dtype,
        &shape.device,
    )
    .unwrap();
    let mut eager_neg = StaticKvCache::with_value_dim(
        layout.layers.len(),
        1,
        shape.kv_heads,
        shape.key_dim,
        shape.value_dim,
        capacity,
        layout.dtype,
        &shape.device,
    )
    .unwrap();
    let _ = model
        .decode_logits(&prompt_ids, &mut eager_pos as &mut dyn KvCache, 0)
        .unwrap();
    let last_prompt = *prompt.last().unwrap();
    let neg_prompt_ids = Tensor::from_vec(vec![last_prompt], (1, 1), &Device::Cpu).unwrap();
    let _ = model
        .decode_logits(&neg_prompt_ids, &mut eager_neg as &mut dyn KvCache, 0)
        .unwrap();

    let mut g_pos = SendStaticStepKvCache::try_new(
        model
            .new_static_cache(capacity)
            .unwrap()
            .with_device_positions()
            .unwrap(),
    )
    .unwrap();
    let mut g_neg = SendStaticStepKvCache::try_new(
        model
            .new_static_cache(capacity)
            .unwrap()
            .with_device_positions()
            .unwrap(),
    )
    .unwrap();
    let _ = b1_model
        .forward_step(&mut g_pos, StepRequest::last(&prompt_i32).as_prefill())
        .unwrap();
    let _ = b1_model
        .forward_step(
            &mut g_neg,
            StepRequest::last(&[last_prompt as i32]).as_prefill(),
        )
        .unwrap();
    let mut cfg_cache = Stage1CfgGraphCache::new(g_pos, g_neg, &Device::Cpu).unwrap();
    let cfg_model = Stage1CfgGraphModel(&model);
    let cfg_runner = GraphRunner::new(&cfg_model);
    for (i, &tok) in step_tokens.iter().enumerate() {
        let pos_off = prompt.len() as i32 + i as i32;
        let neg_off = 1 + i as i32;
        let ids = Tensor::from_vec(vec![tok], (1, 1), &Device::Cpu).unwrap();
        let want_pos = model
            .decode_logits(&ids, &mut eager_pos as &mut dyn KvCache, pos_off)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let want_neg = model
            .decode_logits(&ids, &mut eager_neg as &mut dyn KvCache, neg_off)
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let got = cfg_runner
            .forward_step(&mut cfg_cache, StepRequest::last(&[tok as i32]))
            .unwrap()
            .logits
            .to_vec2::<f32>()
            .unwrap();
        for (branch, want, got_row) in [
            ("pos", &want_pos[0], &got[0]),
            ("neg", &want_neg[0], &got[1]),
        ] {
            let max_diff = want
                .iter()
                .zip(got_row)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "Stage 1 B=2 CFG step {i} {branch} logits diverged: max |Δ| = {max_diff}"
            );
        }
    }
    assert_eq!(cfg_cache.len(), (prompt.len() + step_tokens.len()) as i32);

    // 3. Full `Stage1Lm` on CPU skips CUDA graphs cleanly with zero workspace bytes.
    let guided = decode_config(&fx["runs"]["budgetOnly"]["decode"], true);
    let mut lm_auto = Stage1Lm::from_model(tiny_model(&fx))
        .unwrap()
        .with_cuda_graphs(CudaGraphPolicy::Auto);
    let mut lm_off = Stage1Lm::from_model(tiny_model(&fx))
        .unwrap()
        .with_cuda_graphs(CudaGraphPolicy::Disabled);
    let r_auto = render(&mut lm_auto, &prompts(&fx), &guided, seed(&fx));
    let r_off = render(&mut lm_off, &prompts(&fx), &guided, seed(&fx));
    assert_eq!(r_auto.segments, r_off.segments);
    assert!(!lm_auto.last_cuda_graph_plan().unwrap().engaged());
    assert_eq!(lm_auto.cuda_graph_workspace_bytes(), 0);
    assert_eq!(lm_auto.captured_cuda_graphs(), 0);

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::cuda_graph_device_step_b1_and_cfg_match_eager_logits");
}

/// OPT-19 (SW-7446) AC1/AC2 CUDA capture & replay proof for YuE Stage 1 (B=1 and B=2 CFG).
#[cfg(feature = "cuda")]
mod cuda {
    use super::*;
    use candle_audio::cuda_graph::CudaGraphPolicy;

    fn tiny_model_on(fx: &Value, device: &Device) -> CausalLm {
        let weights = Weights::from_map(tiny_tensors(fx, device), device.clone());
        let cfg = ModelConfig::from_json(&fx["config"]).unwrap();
        let dtype = candle_llm::compute_dtype(device);
        CausalLm::from_weights_dtype(&weights, "", cfg, None, dtype).unwrap()
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn cuda_graph_capture_and_replay_stage1_b1_and_cfg_match_eager_on_cuda() {
        let _scope = candle_llm::decode::cuda_graphs_scope(Some(true));
        let device = candle_llm::select_device().expect("CUDA own-stream device");
        assert!(device.is_cuda(), "expected CUDA device, got {device:?}");

        let fx = fixture();
        let prompts = prompts(&fx);
        let seed = seed(&fx);
        // Bar `<EOA>` across all 8 steps (`min_new_tokens = 8`) so WarmUp + Capture + VerifyReplay
        // + Replays always execute, and use greedy decoding (`temperature = 0.0`) alongside direct
        // per-step score comparisons (`< 1e-2`) so BF16 rounding cannot trigger a stochastic flake.
        let mut guided = decode_config(&fx["runs"]["budgetOnly"]["decode"], true);
        guided.max_new_tokens = 8;
        guided.min_new_tokens = 8;
        guided.temperature = 0.0;
        let mut unguided = decode_config(&fx["runs"]["budgetOnly"]["decode"], false);
        unguided.max_new_tokens = 8;
        unguided.min_new_tokens = 8;
        unguided.temperature = 0.0;

        for (label, cfg) in [("b1", &unguided), ("cfg_b2", &guided)] {
            let mut eager = Stage1Lm::from_model(tiny_model_on(&fx, &device))
                .unwrap()
                .with_cuda_graphs(CudaGraphPolicy::Disabled);
            eager.record_step_scores = true;
            let mut graphed = Stage1Lm::from_model(tiny_model_on(&fx, &device))
                .unwrap()
                .with_cuda_graphs(CudaGraphPolicy::Auto)
                .with_cuda_graph_budget(Some(512 * 1024 * 1024));
            graphed.record_step_scores = true;
            let r_eager = render(&mut eager, &prompts, cfg, seed);
            let r_graph = render(&mut graphed, &prompts, cfg, seed);

            assert!(
                graphed.last_cuda_graph_plan().unwrap().engaged(),
                "{label}: expected CUDA graph engaged"
            );
            assert!(
                graphed.captured_cuda_graphs() >= 1,
                "{label}: expected >= 1 captured graph"
            );
            assert!(
                r_graph.segments.iter().all(|s| s.len() == 9),
                "{label}: expected 8 generated tokens + forced <EOA> per segment"
            );
            assert_eq!(
                graphed.step_scores.len(),
                eager.step_scores.len(),
                "{label}: step score count mismatch"
            );
            assert_eq!(
                graphed.step_scores.len(),
                prompts.len() * 8,
                "{label}: expected 8 recorded decode steps per segment"
            );
            for (step, (g, e)) in graphed
                .step_scores
                .iter()
                .zip(&eager.step_scores)
                .enumerate()
            {
                let max_diff = g
                    .iter()
                    .zip(e)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    max_diff < 1e-2,
                    "{label} step {step}: graphed scores diverged from eager: max |Δ| = {max_diff}"
                );
            }
            assert_eq!(
                r_graph.segments, r_eager.segments,
                "{label}: tokens diverged"
            );
            assert_eq!(eager.cuda_graph_workspace_bytes(), 0, "{label}");

            // Tight budget skips cleanly with zero workspace bytes.
            let mut tight = Stage1Lm::from_model(tiny_model_on(&fx, &device))
                .unwrap()
                .with_cuda_graphs(CudaGraphPolicy::Auto)
                .with_cuda_graph_budget(Some(1));
            let r_tight = render(&mut tight, &prompts, cfg, seed);
            assert!(!tight.last_cuda_graph_plan().unwrap().engaged(), "{label}");
            assert_eq!(tight.cuda_graph_workspace_bytes(), 0, "{label}");
            assert_eq!(tight.captured_cuda_graphs(), 0, "{label}");
            assert_eq!(r_tight.segments, r_eager.segments, "{label}");
        }

        // HostStreamed optimized composition skips cleanly with zero workspace bytes.
        let mut streamed = Stage1Lm::from_model(tiny_model(&fx))
            .unwrap()
            .with_host_streaming_on_device(&device, 1)
            .unwrap();
        let _ = render(&mut streamed, &prompts, &guided, seed);
        assert!(!streamed.last_cuda_graph_plan().unwrap().engaged());
        assert_eq!(streamed.cuda_graph_workspace_bytes(), 0);
        assert_eq!(streamed.captured_cuda_graphs(), 0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED stage1::parity::cuda::cuda_graph_capture_and_replay_stage1_b1_and_cfg_match_eager_on_cuda");
    }
}
