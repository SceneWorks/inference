//! The in-job MOSS prompt enhancer: ComfyUI's MOSS templates' `TextGenerate` stage, run on the
//! text encoder the job already holds.
//!
//! MOSS's `text_encoder/` is the stock Qwen3.5-9B body without its language-model head. With the
//! stock `lm_head` attached once (it then stays resident with the encoder), the same loaded model
//! rewrites each short prompt into the long finished-image caption MOSS was trained on, and the
//! job encodes that caption in the same load: no second model, no load or unload per request.
//!
//! A request that carries recorded captions (a replay) encodes them as given and generates
//! nothing, so a replay reproduces the render instead of rolling a new caption.

use crate::loader::Sources;
use candle_gen::gen_core::{
    self, CancelFlag, GenerationRequest, Progress, PromptEnhancementReport,
};
use candle_gen::{CandleError, Result};
use candle_llm::decode::{
    cuda_graphs_enabled, generate_with_sampler, FinishReason, GenerationConfig, GraphRunner,
    SpeculativePrompt, StepModel, StreamEvent,
};
use candle_llm::models::qwen35::{Qwen35Cache, Qwen35Config, Qwen35Model};
use candle_llm::primitives::{MinPSampler, SamplingParams};
use gen_core_moss_image::moss_image::*;
use sha2::{Digest, Sha256};
use std::time::Instant;

/// The report `mode` of a caption this job generated.
pub(crate) const MODE_GENERATED: &str = "moss_caption";
/// The report `mode` of a caption a replay carried.
pub(crate) const MODE_RECORDED: &str = "moss_recorded_caption";
/// The fallback reason when generation produced no caption text.
pub(crate) const EMPTY_CAPTION: &str = "moss_enhancer_empty_caption";

/// The sampling a generated enhancement runs with: the shared `enhance_*` request fields plus
/// MOSS's own knobs, every default ComfyUI's.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Settings {
    pub sampling: bool,
    pub temperature: f32,
    pub top_k: u32,
    pub top_p: f32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub max_new_tokens: u32,
    pub seed: u64,
    pub thinking: bool,
    pub system_prompt: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Plan {
    /// Captions a replay carried, one per prompt.
    Recorded(Vec<String>),
    Generate(Settings),
}

/// What a request asks of the enhancer, checked before any model work. `None` when enhancement
/// is off. Knobs without `enhance_prompt` are refused rather than ignored.
pub(crate) fn plan(req: &GenerationRequest, prompts: usize) -> gen_core::Result<Option<Plan>> {
    let options = req
        .extensions
        .moss_image
        .as_ref()
        .and_then(|moss| moss.options.as_ref())
        .and_then(|options| options.prompt_enhancer.clone());
    if !req.enhance_prompt {
        if options.is_some() {
            return Err(gen_core::Error::Unsupported(
                "moss_image.prompt_enhancer requires enhance_prompt=true".into(),
            ));
        }
        return Ok(None);
    }
    let enhancer = options.unwrap_or_default();
    enhancer
        .validate()
        .map_err(|e| gen_core::Error::Unsupported(e.to_string()))?;
    if !enhancer.captions.is_empty() {
        if enhancer.captions.len() != prompts {
            return Err(gen_core::Error::Unsupported(format!(
                "moss_image.prompt_enhancer.captions has {} captions for {prompts} prompts",
                enhancer.captions.len()
            )));
        }
        return Ok(Some(Plan::Recorded(enhancer.captions)));
    }
    let max_new_tokens = req
        .enhance_max_tokens
        .unwrap_or(MOSS_PROMPT_ENHANCER_MAX_TOKENS);
    if !(1..=MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT).contains(&max_new_tokens) {
        return Err(gen_core::Error::Unsupported(format!(
            "enhance_max_tokens {max_new_tokens} outside 1..={MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT}"
        )));
    }
    Ok(Some(Plan::Generate(Settings {
        sampling: enhancer.sampling,
        temperature: req
            .enhance_temperature
            .unwrap_or(MOSS_PROMPT_ENHANCER_TEMPERATURE),
        top_k: enhancer.top_k,
        top_p: enhancer.top_p,
        min_p: enhancer.min_p,
        repetition_penalty: enhancer.repetition_penalty,
        presence_penalty: enhancer.presence_penalty,
        max_new_tokens,
        // The render's seed by default, so one seed reproduces caption and image together.
        seed: enhancer.seed.or(req.seed).unwrap_or_else(rand::random),
        thinking: enhancer.thinking,
        system_prompt: enhancer.effective_system_prompt().map(str::to_owned),
    })))
}

/// What generating captions adds to a request's structural peak. `head` is a weight of the
/// conditioning component: it stays attached for the whole request, and past it on a resident
/// encoder, so it is priced whether or not it is already loaded, and the residency credit is the
/// only place a warm head is subtracted. `workspace` is live only while the captions decode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct MemoryDemand {
    pub head: u64,
    pub workspace: u64,
}

/// The texts a request conditions on, in prompt order: the batch whenever there is one, however
/// short. Execution and [`memory_demand`] both read them here.
pub(crate) fn request_prompts(req: &GenerationRequest) -> &[String] {
    if req.prompt_batch.is_empty() {
        std::slice::from_ref(&req.prompt)
    } else {
        &req.prompt_batch
    }
}

/// The enhancer's memory for `req`, or `None` when it generates no caption. Reads no weights. A
/// byte-level BPE token covers at least one byte, so the chat text's byte length bounds its prompt
/// tokens without tokenizing. Prompts decode one at a time, so the longest sets the workspace.
pub(crate) fn memory_demand(
    text: &Qwen35Config,
    req: &GenerationRequest,
    on_cpu: bool,
) -> gen_core::Result<Option<MemoryDemand>> {
    let prompts = request_prompts(req);
    let Some(Plan::Generate(settings)) = plan(req, prompts.len())? else {
        return Ok(None);
    };
    let template = chat_text(settings.system_prompt.as_deref(), "", settings.thinking).len();
    let longest = prompts.iter().map(String::len).max().unwrap_or(0);
    let full_layers = (0..text.num_layers).filter(|&i| !text.is_linear(i)).count() as u64;
    Ok(Some(generation_demand(
        text.vocab_size.max(0) as u64,
        text.hidden_size.max(0) as u64,
        full_layers,
        (text.num_kv_heads.max(0) as u64) * (text.head_dim.max(0) as u64),
        (template as u64).saturating_add(longest as u64),
        u64::from(settings.max_new_tokens),
        on_cpu,
    )))
}

/// `on_cpu` sets the width of the head and the decode: the encoder computes in FP32 on a CPU and in
/// BF16 on an accelerator, as `Sources::text_cancellable` and `Sources::enhancer_head_weight` load.
fn generation_demand(
    vocab: u64,
    hidden: u64,
    full_layers: u64,
    kv_width: u64,
    prompt_tokens: u64,
    max_new_tokens: u64,
    on_cpu: bool,
) -> MemoryDemand {
    let element = if on_cpu { 4 } else { 2 };
    // K and V per full-attention layer and position, allocated once for the prompt and budget.
    let kv = (full_layers * 2 * kv_width * element)
        .saturating_mul(prompt_tokens.saturating_add(max_new_tokens));
    // The prompt runs through the encoder's own body, so its activations take the same per-token
    // envelope as `memory_strategy`'s text workspace.
    let prefill = prompt_tokens.saturating_mul(hidden * element * 32);
    // Logits in the compute dtype and as the host sampler's f32 row, twice for the step outputs.
    let logits = vocab * (element + 4) * 2;
    MemoryDemand {
        head: vocab * hidden * element,
        // The slack covers the fixed-size Gated DeltaNet states and the step temporaries.
        workspace: kv
            .saturating_add(prefill)
            .saturating_add(logits)
            .saturating_add(256 << 20),
    }
}

/// The chat prompt ComfyUI's `TextGenerate` sends a Qwen3.5 with `use_default_template`: an
/// optional system turn, the user turn, and the generation prompt with thinking closed (or left
/// open when `thinking`).
pub(crate) fn chat_text(system: Option<&str>, prompt: &str, thinking: bool) -> String {
    let mut text = String::new();
    if let Some(system) = system {
        text.push_str("<|im_start|>system\n");
        text.push_str(system);
        text.push_str("<|im_end|>\n");
    }
    text.push_str("<|im_start|>user\n");
    text.push_str(prompt);
    text.push_str("<|im_end|>\n<|im_start|>assistant\n");
    text.push_str(if thinking {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    text
}

/// The caption in a generated reply, as ComfyUI splits it: the text after the first `</think>`;
/// without one, the whole reply, unless the prompt opened a thinking block that the budget cut
/// off (then there is no caption).
pub(crate) fn caption_from(reply: &str, thinking: bool) -> String {
    match reply.split_once("</think>") {
        Some((_, after)) => after.trim().to_owned(),
        None if thinking => String::new(),
        None => reply.trim().to_owned(),
    }
}

/// One request's enhancement: the texts to encode, in prompt order, its receipt, and the
/// per-prompt reports for the request's prompt-enhancement sink.
pub(crate) struct Enhanced {
    pub captions: Vec<String>,
    pub receipt: MossPromptEnhancementReceipt,
    pub reports: Vec<PromptEnhancementReport>,
}

fn sha(text: &str) -> String {
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

fn llm_error(e: candle_llm::Error) -> CandleError {
    match e {
        candle_llm::Error::Canceled => CandleError::Canceled,
        other => CandleError::Msg(format!("MOSS prompt enhancer: {other}")),
    }
}

/// Run `plan` over `prompts`. A generating plan attaches the head to `encoder` if it has none
/// (it stays attached while the encoder is resident) and decodes one caption per prompt.
pub(crate) fn run(
    sources: &Sources,
    encoder: &mut Qwen35Model,
    prompts: &[String],
    plan: &Plan,
    cancel: &CancelFlag,
    on_progress: &mut dyn FnMut(Progress),
) -> Result<Enhanced> {
    let settings = match plan {
        Plan::Recorded(captions) => {
            return Ok(Enhanced {
                receipt: MossPromptEnhancementReceipt {
                    source: MossPromptEnhancementSource::Recorded,
                    captions: prompts
                        .iter()
                        .zip(captions)
                        .map(|(prompt, caption)| MossPromptEnhancementCaptionReceipt {
                            original_sha256: sha(prompt),
                            caption_sha256: sha(caption),
                            prompt_tokens: 0,
                            generated_tokens: 0,
                            truncated: false,
                            prefill_ms: 0,
                            decode_ms: 0,
                        })
                        .collect(),
                    settings: None,
                },
                reports: prompts
                    .iter()
                    .zip(captions)
                    .map(|(prompt, caption)| {
                        PromptEnhancementReport::enhanced(prompt.clone(), caption.clone())
                            .with_mode(MODE_RECORDED)
                    })
                    .collect(),
                captions: captions.clone(),
            })
        }
        Plan::Generate(settings) => settings,
    };
    let head_asset = sources.enhancer_head.as_ref();
    let head_started = Instant::now();
    if !encoder.has_lm_head() {
        crate::transformer::check_cancel(cancel)?;
        let weight = sources.enhancer_head_weight(encoder.device(), cancel)?;
        encoder.attach_lm_head(weight).map_err(llm_error)?;
    }
    let head_attach_ms = head_started.elapsed().as_millis() as u64;
    let head = head_asset
        .ok_or_else(|| {
            CandleError::Unsupported(
                "MOSS prompt enhancer head is attached without its authenticated source".into(),
            )
        })?
        .receipt()?;
    let tokenizer = crate::text_encoder::tokenizer(sources, u32::MAX)?;
    let stop_tokens = ["<|im_end|>", "<|endoftext|>"]
        .iter()
        .map(|t| {
            tokenizer
                .token_to_id(t)
                .map(|id| id as i32)
                .ok_or_else(|| CandleError::Msg(format!("MOSS tokenizer has no {t} stop token")))
        })
        .collect::<Result<Vec<_>>>()?;
    let params = SamplingParams {
        temperature: if settings.sampling {
            settings.temperature
        } else {
            0.0
        },
        top_p: settings.top_p,
        top_k: settings.top_k as usize,
        repetition_penalty: settings.repetition_penalty,
        // ComfyUI penalizes every token already in the sequence.
        repetition_context: usize::MAX,
        presence_penalty: settings.presence_penalty,
        presence_penalty_generated_only: false,
        presence_penalty_prompt_len: 0,
    };
    let config = GenerationConfig {
        max_new_tokens: settings.max_new_tokens as usize,
        sampling: params,
        seed: Some(settings.seed),
        stop_tokens,
    };
    // The graph runner replays captured decode steps on a stream that allows capture and falls
    // back to eager steps, naming why, everywhere else; the record says which happened.
    let graphs = GraphRunner::new(&*encoder);
    let stepper: &dyn StepModel<Cache = Qwen35Cache> = if cuda_graphs_enabled() {
        &graphs
    } else {
        &*encoder
    };
    let mut captions = Vec::with_capacity(prompts.len());
    let mut receipts = Vec::with_capacity(prompts.len());
    let mut reports = Vec::with_capacity(prompts.len());
    let mut cuda_graphs = Vec::new();
    let mut sampler_label = String::from("none");
    for (index, prompt) in prompts.iter().enumerate() {
        crate::transformer::check_cancel(cancel)?;
        let text = chat_text(settings.system_prompt.as_deref(), prompt, settings.thinking);
        let ids = tokenizer.encode_ids(&text, false)?;
        // Each prompt draws its own stream from the one seed, so a batch never repeats a caption.
        let mut sampler = MinPSampler::new(
            params,
            settings.min_p,
            settings.seed.wrapping_add(index as u64),
        )
        .map_err(llm_error)?;
        on_progress(Progress::Upsampling {
            tokens: 0,
            max_tokens: settings.max_new_tokens,
        });
        let started = Instant::now();
        let mut first_token = None;
        let mut generated = 0u32;
        let mut on_event = |event: StreamEvent| {
            if let StreamEvent::Token { .. } = event {
                first_token.get_or_insert_with(Instant::now);
                generated += 1;
                on_progress(Progress::Upsampling {
                    tokens: generated,
                    max_tokens: settings.max_new_tokens,
                });
            }
        };
        let run = generate_with_sampler(
            stepper,
            SpeculativePrompt::Tokens(&ids),
            &config,
            cancel,
            &mut on_event,
            None,
            None,
            &mut sampler,
        )
        .map_err(llm_error)?;
        let finished = Instant::now();
        if run.output.finish_reason == FinishReason::Cancelled || cancel.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        let first = first_token.unwrap_or(finished);
        let reply = tokenizer.decode(
            &run.output
                .tokens
                .iter()
                .map(|&t| t as u32)
                .collect::<Vec<_>>(),
            false,
        )?;
        let caption = caption_from(&reply, settings.thinking);
        let (caption, report) = if caption.is_empty() {
            (
                prompt.clone(),
                PromptEnhancementReport::fallback(prompt.clone(), EMPTY_CAPTION),
            )
        } else {
            (
                caption.clone(),
                PromptEnhancementReport::enhanced(prompt.clone(), caption)
                    .with_mode(MODE_GENERATED),
            )
        };
        receipts.push(MossPromptEnhancementCaptionReceipt {
            original_sha256: sha(prompt),
            caption_sha256: sha(&caption),
            prompt_tokens: ids.len() as u32,
            generated_tokens: run.output.tokens.len() as u32,
            truncated: run.output.finish_reason == FinishReason::MaxTokens,
            prefill_ms: first.duration_since(started).as_millis() as u64,
            decode_ms: finished.duration_since(first).as_millis() as u64,
        });
        cuda_graphs.push(run.record.cuda_graphs.describe());
        sampler_label = run.record.sampler.label();
        captions.push(caption);
        reports.push(report);
    }
    cuda_graphs.dedup();
    Ok(Enhanced {
        captions,
        receipt: MossPromptEnhancementReceipt {
            source: MossPromptEnhancementSource::Generated,
            captions: receipts,
            settings: Some(MossPromptEnhancementSettings {
                sampling: settings.sampling,
                temperature: settings.temperature,
                top_k: settings.top_k,
                top_p: settings.top_p,
                min_p: settings.min_p,
                repetition_penalty: settings.repetition_penalty,
                presence_penalty: settings.presence_penalty,
                max_new_tokens: settings.max_new_tokens,
                seed: settings.seed,
                thinking: settings.thinking,
                system_prompt_sha256: settings.system_prompt.as_deref().map(sha),
                head,
                head_attach_ms,
                cuda_graphs: cuda_graphs.join("; "),
                sampler: sampler_label,
            }),
        },
        reports,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_text_matches_comfy_default_template() {
        assert_eq!(
            chat_text(Some("SYS"), "a cat", false),
            "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\na cat<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(
            chat_text(None, "a cat", true),
            "<|im_start|>user\na cat<|im_end|>\n<|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn caption_split_follows_comfy() {
        assert_eq!(caption_from("  A red fox.\n", false), "A red fox.");
        assert_eq!(
            caption_from("plan</think>\n\nA red fox.", true),
            "A red fox."
        );
        // A thinking reply the budget cut off has no caption.
        assert_eq!(caption_from("still planning", true), "");
        assert_eq!(caption_from("</think>A fox.", false), "A fox.");
    }

    fn request(enhance: bool, enhancer: Option<MossPromptEnhancer>) -> GenerationRequest {
        let mut req = GenerationRequest {
            prompt: "a cat".into(),
            seed: Some(7),
            enhance_prompt: enhance,
            ..Default::default()
        };
        req.extensions.moss_image_mut().options = Some(MossImageOptions {
            prompt_enhancer: enhancer,
            ..Default::default()
        });
        req
    }

    #[test]
    fn plan_defaults_to_comfy_settings_and_the_render_seed() {
        assert_eq!(plan(&request(false, None), 1).unwrap(), None);
        let Some(Plan::Generate(s)) = plan(&request(true, None), 1).unwrap() else {
            panic!("generating plan");
        };
        assert_eq!(
            s,
            Settings {
                sampling: true,
                temperature: 0.7,
                top_k: 64,
                top_p: 0.95,
                min_p: 0.05,
                repetition_penalty: 1.0,
                presence_penalty: 0.0,
                max_new_tokens: 4096,
                seed: 7,
                thinking: false,
                system_prompt: Some(MOSS_PROMPT_ENHANCER_SYSTEM_PROMPT.into()),
            }
        );
    }

    #[test]
    fn plan_honours_every_knob_and_replays_recorded_captions() {
        let mut req = request(
            true,
            Some(MossPromptEnhancer {
                system_prompt: Some(String::new()),
                sampling: false,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.0,
                repetition_penalty: 1.3,
                presence_penalty: 0.5,
                seed: Some(99),
                thinking: true,
                ..Default::default()
            }),
        );
        req.enhance_temperature = Some(1.9);
        req.enhance_max_tokens = Some(32768);
        let Some(Plan::Generate(s)) = plan(&req, 1).unwrap() else {
            panic!("generating plan");
        };
        assert_eq!(
            (
                s.sampling,
                s.temperature,
                s.top_k,
                s.seed,
                s.thinking,
                s.max_new_tokens
            ),
            (false, 1.9, 0, 99, true, 32768)
        );
        assert_eq!(s.system_prompt, None);
        let recorded = request(
            true,
            Some(MossPromptEnhancer {
                captions: vec!["A long caption.".into()],
                ..Default::default()
            }),
        );
        assert_eq!(
            plan(&recorded, 1).unwrap(),
            Some(Plan::Recorded(vec!["A long caption.".into()]))
        );
        assert!(plan(&recorded, 2).is_err(), "one caption per prompt");
    }

    #[test]
    fn plan_refuses_knobs_without_enhancement_and_structural_nonsense() {
        assert!(plan(&request(false, Some(MossPromptEnhancer::default())), 1).is_err());
        for bad in [
            MossPromptEnhancer {
                top_p: 1.5,
                ..Default::default()
            },
            MossPromptEnhancer {
                min_p: -0.1,
                ..Default::default()
            },
            MossPromptEnhancer {
                repetition_penalty: 0.0,
                ..Default::default()
            },
            MossPromptEnhancer {
                captions: vec!["  ".into()],
                ..Default::default()
            },
        ] {
            assert!(plan(&request(true, Some(bad)), 1).is_err());
        }
        let mut too_long = request(true, None);
        too_long.enhance_max_tokens = Some(MOSS_PROMPT_ENHANCER_MAX_TOKENS_LIMIT + 1);
        assert!(plan(&too_long, 1).is_err());
    }

    #[test]
    fn generation_demand_prices_head_kv_prefill_and_logits() {
        // Qwen3.5-9B: 8 full-attention layers, 4 KV heads x 256. BF16 on an accelerator, FP32 on a
        // CPU; the sampler's logits row is f32 on both.
        for (on_cpu, element, head) in [(false, 2, 2_034_237_440), (true, 4, 4_068_474_880)] {
            let demand = generation_demand(248_320, 4096, 8, 4 * 256, 500, 4096, on_cpu);
            assert_eq!(demand.head, head);
            let kv = 8 * 2 * 4 * 256 * element * (500 + 4096);
            let prefill = 500 * 4096 * element * 32;
            assert_eq!(
                demand.workspace,
                kv + prefill + 248_320 * (element + 4) * 2 + (256 << 20)
            );
        }
    }

    #[test]
    fn memory_demand_measures_the_prompts_that_run() {
        let text = crate::tests::synthetic_sources().text_config;
        let demand = |prompt: &str, batch: &[&str]| {
            let req = GenerationRequest {
                prompt: prompt.into(),
                prompt_batch: batch.iter().map(|p| (*p).into()).collect(),
                ..request(true, None)
            };
            memory_demand(&text, &req, false).unwrap().unwrap()
        };
        let long = "a long prompt ".repeat(100);
        // A one-entry batch replaces the prompt, so it sets the size in both directions.
        assert_eq!(demand("", &[&long]), demand(&long, &[]));
        assert_eq!(demand(&long, &["a cat"]), demand("a cat", &[]));
        assert!(demand("", &[&long]).workspace > demand("", &["a cat"]).workspace);
        assert_eq!(demand("", &["a cat", &long]), demand(&long, &[]));
    }

    #[test]
    fn only_a_generating_request_has_memory_demand() {
        let text = crate::tests::synthetic_sources().text_config;
        assert_eq!(
            memory_demand(&text, &request(false, None), false).unwrap(),
            None
        );
        let recorded = request(
            true,
            Some(MossPromptEnhancer {
                captions: vec!["A long caption.".into()],
                ..Default::default()
            }),
        );
        assert_eq!(memory_demand(&text, &recorded, false).unwrap(), None);
        // An invalid plan refuses at admission instead of being priced as no enhancement.
        assert!(memory_demand(
            &text,
            &request(false, Some(MossPromptEnhancer::default())),
            false
        )
        .is_err());
    }
}
