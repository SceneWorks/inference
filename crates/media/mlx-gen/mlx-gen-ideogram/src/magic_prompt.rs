//! Independent native Qwen3-VL instance for the official Ideogram 4.6 Magic Prompt adapter.

use std::collections::HashMap;
use std::path::Path;

use gen_core_family::ideogram_4_6::magic_prompt::{
    prepare_reference, MagicPromptAdapterConfig, MagicPromptAssetRole as Asset, MagicPromptAssets,
    MagicPromptSampling, MagicPromptTurn, ADAPTER_KEY_PREFIX, LM_HEAD_WEIGHT_KEY,
};
use mlx_gen::weights::Weights;
use mlx_gen::{CancelFlag, Error, Progress, Result};
use mlx_llm::core_llm::{
    self, vision_preprocess::Qwen35ImageProcessor, ComputePrecision, Content, FinishReason,
    ImageRef, JinjaChatTemplate, Message, Sampling, Speculative, TextLlm, TextLlmRequest,
    Tokenizer,
};
use mlx_llm::{
    CausalLm, EncoderLoadOptions, LlamaProvider, ModelConfig, Qwen35VisionConfig, Qwen35VisionModel,
};
use mlx_rs::{Array, Dtype};
use serde_json::Value;

use crate::loader::ComponentSource;

const LANGUAGE_PREFIX: &str = "language_model";
const VISION_PREFIX: &str = "visual";
const PROJECTION_COUNT: usize = 368;

type PeftFactors = HashMap<String, (Array, Array, f32)>;

pub(crate) struct MagicPromptModel {
    model: LlamaProvider,
    tokenizer: Tokenizer,
    stop_tokens: [i32; 2],
}

impl MagicPromptModel {
    pub(crate) fn load(
        text_source: &ComponentSource,
        text_config: &mlx_gen::gen_core::PinnedWeightsFile,
        assets: &MagicPromptAssets,
        stop_tokens: [i32; 2],
        cancel: &CancelFlag,
    ) -> Result<Self> {
        cancel.check_or(|| Error::Canceled)?;
        let processor = Qwen35ImageProcessor {
            patch_size: assets.processor.patch_size,
            temporal_patch_size: assets.processor.temporal_patch_size,
            merge_size: assets.processor.merge_size,
            min_pixels: assets.processor.min_pixels,
            max_pixels: assets.processor.max_pixels,
            ..Qwen35ImageProcessor::default()
        };
        let tokenizer = Tokenizer::from_file(assets.path(Asset::Tokenizer)?).map_err(llm_error)?;
        let template_path = assets.path(Asset::ChatTemplate)?;
        let template_source = std::fs::read_to_string(template_path)?;
        #[cfg(feature = "model-inference-proof")]
        mlx_gen::gen_core::model_input_proof::record_reader_paths(
            "mlx-gen-ideogram::magic_prompt::load/chat_template",
            mlx_gen::gen_core::model_input_proof::InputRole::Tokenizer,
            &[template_path],
        );
        let template = JinjaChatTemplate::new(template_source);
        let config = text_config.read_unchanged(read_json)?;
        let vision_config = Qwen35VisionConfig::from_json(&config).map_err(mlx_llm_error)?;
        let config = ModelConfig::from_json(&config).map_err(mlx_llm_error)?;
        let adapter_path = assets.path(Asset::AdapterWeights)?;
        let head_path = assets.path(Asset::LmHead)?;
        let adapter_bytes = std::fs::metadata(adapter_path)?.len();
        let head_bytes = std::fs::metadata(head_path)?.len();
        let required = text_source
            .file_bytes()?
            .checked_add(adapter_bytes)
            .and_then(|sum| sum.checked_add(head_bytes))
            .ok_or_else(|| Error::Msg("Ideogram Magic Prompt weight bytes overflow".into()))?;
        let available = core_llm::effective_memory_budget(
            core_llm::available_host_memory_bytes(),
            core_llm::operational_memory_override().map_err(llm_error)?,
        )
        .map_err(llm_error)?;
        core_llm::admit_load_memory(required, available).map_err(llm_error)?;

        let mut base = text_source.open_cancelable(cancel)?;
        let adapter = Weights::from_file_cancelable(adapter_path, cancel)?;
        let factors = bind_factors(&base, &adapter, assets.adapter)?;
        // Both files are separate proof inputs. Materialize their accessed handles through
        // their own maps so attaching the head and residuals retains actual reader receipts.
        adapter.materialize_accessed_cancelable(cancel)?;
        drop(adapter);
        cancel.check_or(|| Error::Canceled)?;
        let head = Weights::from_file_cancelable(head_path, cancel)?;
        let weight = head.require(LM_HEAD_WEIGHT_KEY)?;
        if config.tie_word_embeddings
            || head.keys().count() != 1
            || weight.dtype() != Dtype::Bfloat16
            || weight.shape() != [config.vocab_size, config.hidden_size]
        {
            return Err(Error::Msg(
                "Ideogram Magic Prompt has an invalid BF16 generation head".into(),
            ));
        }
        head.materialize_accessed_cancelable(cancel)?;
        base.insert(LM_HEAD_WEIGHT_KEY, weight.clone());
        drop(head);
        let mut weights = base.into_language_weights().with_peft_lora(factors);
        let options = EncoderLoadOptions::full()
            .with_weight_prefix(LANGUAGE_PREFIX)
            .with_compute_precision(ComputePrecision::BF16);
        let language = CausalLm::from_weights_with_options_and_cancel(
            &weights,
            LANGUAGE_PREFIX,
            config,
            None,
            &options,
            Some(cancel),
        )
        .map_err(mlx_llm_error)?;
        cancel.check_or(|| Error::Canceled)?;
        // The decoder retains its own handles. Drain its verified source rows so the
        // vision constructor verifies only the newly bound vision weights.
        weights.remove_accessed();
        let vision = Qwen35VisionModel::from_hf_bf16_weights(
            &weights,
            VISION_PREFIX,
            vision_config,
            Some(cancel),
        )
        .map_err(mlx_llm_error)?;
        weights.verify_peft_lora_bound().map_err(mlx_llm_error)?;
        cancel.check_or(|| Error::Canceled)?;
        let model = LlamaProvider::from_qwen3_vl_parts(
            language,
            vision,
            processor,
            tokenizer.clone(),
            template,
            stop_tokens.to_vec(),
        )
        .map_err(llm_error)?;
        Ok(Self {
            model,
            tokenizer,
            stop_tokens,
        })
    }

    pub(crate) fn generate(
        &self,
        turn: MagicPromptTurn<'_>,
        sampling: MagicPromptSampling,
        cancel: &CancelFlag,
        progress: &mut dyn FnMut(Progress),
    ) -> Result<String> {
        cancel.check_or(|| Error::Canceled)?;
        if sampling.stop_tokens != self.stop_tokens {
            return Err(Error::Msg(
                "Ideogram Magic Prompt stop tokens changed between stages".into(),
            ));
        }
        let mut user = Message::user(turn.user);
        let text = user
            .content
            .pop()
            .expect("user turn contains one text part");
        for reference in turn.references {
            cancel.check_or(|| Error::Canceled)?;
            let prepared = prepare_reference(reference.image)?;
            user.content.push(Content::Image(ImageRef {
                width: prepared.width,
                height: prepared.height,
                pixels: prepared.into_owned().pixels,
            }));
        }
        user.content.push(text);

        let max_tokens = sampling.max_new_tokens;
        let request = TextLlmRequest {
            messages: vec![Message::system(turn.system), user],
            seed: sampling.seed,
            max_new_tokens: max_tokens,
            sampling: Sampling {
                temperature: sampling.temperature,
                top_k: sampling.top_k,
                top_p: sampling.top_p,
                ..Sampling::default()
            },
            speculative: Some(Speculative::Off),
            cancel: cancel.clone(),
            ..TextLlmRequest::default()
        };
        progress(Progress::Upsampling {
            tokens: 0,
            max_tokens,
        });
        let mut ids = Vec::new();
        let output = self
            .model
            .generate(&request, &mut |event| {
                if let core_llm::StreamEvent::Token { id, .. } = event {
                    ids.push(id);
                    progress(Progress::Upsampling {
                        tokens: ids.len() as u32,
                        max_tokens,
                    });
                }
            })
            .map_err(llm_error)?;
        cancel.check_or(|| Error::Canceled)?;
        match output.finish_reason {
            Some(FinishReason::Stop) => self.tokenizer.decode(&ids, true).map_err(llm_error),
            Some(FinishReason::Length) => Err(Error::Msg(format!(
                "Ideogram Magic Prompt hit max_new_tokens={max_tokens}; the response is cut off"
            ))),
            Some(FinishReason::Cancelled) => Err(Error::Canceled),
            _ => Err(Error::Msg(
                "Ideogram Magic Prompt returned no complete response".into(),
            )),
        }
    }

    pub(crate) fn release(self) -> Result<()> {
        let fence = self.model.synchronize_before_release().map_err(llm_error);
        drop(self);
        mlx_gen::residency::drain_allocator_cache();
        fence
    }
}

fn bind_factors(
    base: &Weights,
    adapter: &Weights,
    config: MagicPromptAdapterConfig,
) -> Result<PeftFactors> {
    let rank = i32::try_from(config.rank).map_err(|_| {
        Error::Msg("Ideogram Magic Prompt adapter rank overflows its tensor axis".into())
    })?;
    let scale = config.scale();
    let targets = peft_targets();
    if targets.len() != PROJECTION_COUNT || adapter.keys().count() != 2 * PROJECTION_COUNT {
        return Err(Error::Msg(format!(
            "Ideogram Magic Prompt expects {PROJECTION_COUNT} paired PEFT projections"
        )));
    }
    targets
        .into_iter()
        .map(|target| {
            let key = format!("{target}.weight");
            let target_weight = base.require(&key)?;
            let a = adapter.require(&format!("{ADAPTER_KEY_PREFIX}{target}.lora_A.weight"))?;
            let b = adapter.require(&format!("{ADAPTER_KEY_PREFIX}{target}.lora_B.weight"))?;
            let &[output, input] = target_weight.shape() else {
                return Err(Error::Msg(format!(
                    "Magic Prompt target {target} must be a matrix"
                )));
            };
            if target_weight.dtype() != Dtype::Bfloat16
                || a.dtype() != Dtype::Float32
                || b.dtype() != Dtype::Float32
                || a.shape() != [rank, input]
                || b.shape() != [output, rank]
            {
                return Err(Error::Msg(format!(
                    "Magic Prompt has invalid rank-{rank} F32 factors for BF16 projection {target}"
                )));
            }
            Ok((key, (a.clone(), b.clone(), scale)))
        })
        .collect()
}

fn peft_targets() -> Vec<String> {
    let mut targets = Vec::with_capacity(PROJECTION_COUNT);
    for layer in 0..36 {
        for name in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            targets.push(format!("{LANGUAGE_PREFIX}.layers.{layer}.{name}"));
        }
    }
    for layer in 0..27 {
        for name in ["attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"] {
            targets.push(format!("{VISION_PREFIX}.blocks.{layer}.{name}"));
        }
    }
    for merger in std::iter::once("merger".to_owned())
        .chain((0..3).map(|i| format!("deepstack_merger_list.{i}")))
    {
        for name in ["linear_fc1", "linear_fc2"] {
            targets.push(format!("{VISION_PREFIX}.{merger}.{name}"));
        }
    }
    targets
}

fn read_json(path: &Path) -> Result<Value> {
    let value = serde_json::from_slice(&std::fs::read(path)?).map_err(|err| {
        Error::Msg(format!(
            "Ideogram Magic Prompt config {}: {err}",
            path.display()
        ))
    })?;
    #[cfg(feature = "model-inference-proof")]
    mlx_gen::gen_core::model_input_proof::record_reader_paths(
        "mlx-gen-ideogram::magic_prompt::read_json",
        mlx_gen::gen_core::model_input_proof::InputRole::Configuration,
        &[path],
    );
    Ok(value)
}

fn llm_error(error: core_llm::Error) -> Error {
    match error {
        core_llm::Error::Canceled => Error::Canceled,
        core_llm::Error::Unsupported(message) => Error::Unsupported(message),
        error => Error::Msg(format!("Ideogram Magic Prompt: {error}")),
    }
}

fn mlx_llm_error(error: mlx_llm::Error) -> Error {
    match error {
        mlx_llm::Error::Canceled => Error::Canceled,
        mlx_llm::Error::Unsupported(message) => Error::Unsupported(message),
        error => Error::Msg(format!("Ideogram Magic Prompt: {error}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn magic_prompt_adapter_targets_cover_all_pinned_projection_groups() {
        let keys = peft_targets().into_iter().collect::<BTreeSet<_>>();
        assert_eq!(keys.len(), 368);
        for (prefix, count) in [
            ("language_model.layers.", 252),
            ("visual.blocks.", 108),
            ("visual.deepstack_merger_list.", 6),
            ("visual.merger.", 2),
        ] {
            assert_eq!(
                keys.iter().filter(|key| key.starts_with(prefix)).count(),
                count
            );
        }
    }
}
