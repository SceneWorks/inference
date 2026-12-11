//! Request-local Qwen3-VL generation for the official Ideogram 4.6 Magic Prompt adapter.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_gen::candle_core::safetensors::MmapedSafetensors;
use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_layers::adapt::PeftLoraLinear;
use candle_gen::candle_nn::{linear::NativeLinearWeight, VarBuilder};
use candle_gen::gen_core::{self, CancelFlag};
use candle_llm::core_llm::{ComputePrecision, JinjaChatTemplate, RenderOptions};
use candle_llm::decode::{
    cancel::with_cancel_scope, generate_step_from_prefill, FinishReason, GenerationConfig,
    StepModel, StreamEvent,
};
use candle_llm::image::{Qwen35ImageProcessor, Qwen35Preprocess};
use candle_llm::models::{Qwen35VisionConfig, Qwen35VisionModel};
use candle_llm::primitives::sampler::SamplingParams;
use candle_llm::primitives::weights::Weights;
use candle_llm::{CausalLm, EncoderLoadOptions};
use gen_core_family::ideogram_4_6::magic_prompt::{
    prepare_reference, MagicPromptAssetRole as Asset, MagicPromptAssets, MagicPromptSampling,
    MagicPromptTurn, ADAPTER_KEY_PREFIX, LM_HEAD_WEIGHT_KEY,
};
use gen_core_tokenizer::{ChatTemplate, TextTokenizer, TokenizerConfig};

use super::SynchronizedPhase;
use crate::config::Ideogram4TextEncoderConfig;
use crate::loader::DEV_TEXT;
use crate::text_encoder::{qwen3_vl_config, LANGUAGE_NORMS, LANGUAGE_PROJECTIONS};

const IMAGE_PAD: i32 = 151655;
const CONTEXT_LENGTH: usize = 262_144;

fn error(message: impl std::fmt::Display) -> gen_core::Error {
    gen_core::Error::Msg(format!("Ideogram 4.6 Magic Prompt: {message}"))
}

fn llm_error(err: candle_llm::Error) -> gen_core::Error {
    match err {
        candle_llm::Error::Canceled => gen_core::Error::Canceled,
        other => error(other),
    }
}

fn language_targets(layers: usize) -> impl Iterator<Item = String> {
    (0..layers).flat_map(|layer| {
        LANGUAGE_PROJECTIONS.map(move |name| format!("language_model.layers.{layer}.{name}"))
    })
}

fn vision_targets(config: &Qwen35VisionConfig) -> impl Iterator<Item = String> {
    let blocks = (0..config.depth).flat_map(|layer| {
        ["attn.qkv", "attn.proj", "mlp.linear_fc1", "mlp.linear_fc2"]
            .map(move |name| format!("visual.blocks.{layer}.{name}"))
    });
    let mergers = std::iter::once("visual.merger".to_owned()).chain(
        (0..config.deepstack_visual_indexes.len())
            .map(|layer| format!("visual.deepstack_merger_list.{layer}")),
    );
    blocks
        .chain(mergers.flat_map(|name| ["linear_fc1", "linear_fc2"].map(|m| format!("{name}.{m}"))))
}

fn factor_keys(target: &str) -> [String; 2] {
    ["A", "B"].map(|part| format!("{ADAPTER_KEY_PREFIX}{target}.lora_{part}.weight"))
}

struct Adapter<'a> {
    factors: &'a MmapedSafetensors,
    rank: usize,
    scale: f64,
}

impl Adapter<'_> {
    fn validate(
        &self,
        language_config: &Ideogram4TextEncoderConfig,
        vision_config: &Qwen35VisionConfig,
    ) -> gen_core::Result<()> {
        let targets =
            language_targets(language_config.num_layers).chain(vision_targets(vision_config));
        let mut expected_count = 0;
        for target in targets {
            for (index, key) in factor_keys(&target).into_iter().enumerate() {
                let view = self.factors.get(&key).map_err(error)?;
                let rank_axis = index;
                if view.dtype() != safetensors::Dtype::F32
                    || view.shape().len() != 2
                    || view.shape()[rank_axis] != self.rank
                {
                    return Err(error(format!("invalid LoRA factor {key}")));
                }
                expected_count += 1;
            }
        }
        if self.factors.tensors().len() != expected_count {
            return Err(error(format!(
                "expected exactly {expected_count} LoRA factors"
            )));
        }
        Ok(())
    }

    fn projection(
        &self,
        vb: &VarBuilder<'_>,
        target: &str,
        cancel: &CancelFlag,
    ) -> gen_core::Result<(String, Arc<dyn NativeLinearWeight>)> {
        cancel.check()?;
        let key = format!("{target}.weight");
        let base = vb.get_unchecked(&key).map_err(error)?;
        let (out, input) = base.dims2().map_err(error)?;
        let [a_key, b_key] = factor_keys(target);
        let a = self.factors.load(&a_key, vb.device()).map_err(error)?;
        let b = self.factors.load(&b_key, vb.device()).map_err(error)?;
        if a.dims() != [self.rank, input] || b.dims() != [out, self.rank] {
            return Err(error(format!(
                "LoRA factors do not fit {target} ({out}×{input})"
            )));
        }
        Ok((
            key,
            Arc::new(PeftLoraLinear::new(base, a, b, self.scale).map_err(error)?),
        ))
    }
}

struct RequestModels {
    lm: CausalLm,
    vision: Option<Qwen35VisionModel>,
}

fn load_models(
    root: &Path,
    assets: &MagicPromptAssets,
    has_references: bool,
    device: &Device,
    cancel: &CancelFlag,
) -> gen_core::Result<RequestModels> {
    cancel.check()?;
    let language_config = Ideogram4TextEncoderConfig::qwen3_vl_8b();
    let vision_config = Qwen35VisionConfig::qwen3_vl();
    let factors =
        candle_gen::loader::mmap_safetensors(assets.path(Asset::AdapterWeights)?).map_err(error)?;
    let adapter = Adapter {
        factors: &factors,
        rank: assets.adapter.rank,
        scale: f64::from(assets.adapter.scale()),
    };
    adapter.validate(&language_config, &vision_config)?;
    let vb = DEV_TEXT.var_builder(root, device)?;
    let head_file =
        candle_gen::loader::mmap_safetensors(assets.path(Asset::LmHead)?).map_err(error)?;
    let head = head_file.get(LM_HEAD_WEIGHT_KEY).map_err(error)?;
    if head_file.tensors().len() != 1
        || head.dtype() != safetensors::Dtype::BF16
        || head.shape() != [language_config.vocab_size, language_config.hidden_size]
    {
        return Err(error("invalid official BF16 lm_head.weight"));
    }

    let language_projections = language_targets(language_config.num_layers)
        .map(|target| adapter.projection(&vb, &target, cancel))
        .collect::<gen_core::Result<HashMap<_, _>>>()?;
    let mut language_tensors = HashMap::new();
    for layer in 0..language_config.num_layers {
        cancel.check()?;
        for norm in LANGUAGE_NORMS {
            let key = format!("language_model.layers.{layer}.{norm}");
            let value = vb.get_unchecked(&key).map_err(error)?;
            language_tensors.insert(key, value);
        }
    }
    for name in [
        "language_model.embed_tokens.weight",
        "language_model.norm.weight",
    ] {
        language_tensors.insert(name.to_owned(), vb.get_unchecked(name).map_err(error)?);
    }
    cancel.check()?;
    language_tensors.insert(
        LM_HEAD_WEIGHT_KEY.to_owned(),
        head_file.load(LM_HEAD_WEIGHT_KEY, device).map_err(error)?,
    );
    let language_weights =
        Weights::from_map_with_native(language_tensors, language_projections, device.clone());
    let mut model_config = qwen3_vl_config(&language_config);
    model_config.mrope_section = Some([24, 20, 20]);
    model_config.max_position_embeddings = CONTEXT_LENGTH as i32;
    let lm = CausalLm::from_weights_on_device_with_options(
        &language_weights,
        "language_model",
        model_config,
        None,
        DType::BF16,
        device,
        &EncoderLoadOptions::full()
            .with_weight_prefix("language_model")
            .with_compute_precision(ComputePrecision::BF16),
    )
    .map_err(llm_error)?;
    let vision = if has_references {
        let vision_projections = vision_targets(&vision_config)
            .map(|target| adapter.projection(&vb, &target, cancel))
            .collect::<gen_core::Result<HashMap<_, _>>>()?;
        let mut vision_tensors = HashMap::new();
        for key in Qwen35VisionModel::required_keys("visual", &vision_config) {
            if !vision_projections.contains_key(&key) {
                cancel.check()?;
                vision_tensors.insert(key.clone(), vb.get_unchecked(&key).map_err(error)?);
            }
        }
        let vision_weights =
            Weights::from_map_with_native(vision_tensors, vision_projections, device.clone());
        Some(
            Qwen35VisionModel::from_weights_dtype(
                &vision_weights,
                "visual",
                vision_config,
                DType::BF16,
            )
            .map_err(llm_error)?,
        )
    } else {
        None
    };
    cancel.check()?;
    Ok(RequestModels { lm, vision })
}

pub(crate) struct Runtime {
    models: SynchronizedPhase<RequestModels>,
    tokenizer: TextTokenizer,
    template: JinjaChatTemplate,
    processor: Qwen35ImageProcessor,
    device: Device,
}

impl Runtime {
    pub(crate) fn load(
        root: &Path,
        assets: &MagicPromptAssets,
        has_references: bool,
        device: &Device,
        cancel: &CancelFlag,
    ) -> gen_core::Result<Self> {
        cancel.check()?;
        let tokenizer = TextTokenizer::from_file(
            assets.path(Asset::Tokenizer)?,
            TokenizerConfig {
                max_length: CONTEXT_LENGTH,
                pad_token_id: crate::config::PAD_TOKEN_ID,
                chat_template: ChatTemplate::None,
                pad_to_max_length: false,
            },
        )
        .map_err(error)?;
        for (token, id) in [
            ("<|image_pad|>", IMAGE_PAD),
            ("<|im_end|>", 151645),
            ("<|endoftext|>", 151643),
        ] {
            if tokenizer.token_to_id(token) != Some(id as u32) {
                return Err(error(format!("unexpected tokenizer id for {token}")));
            }
        }
        let template = JinjaChatTemplate::from_template_file(assets.path(Asset::ChatTemplate)?)
            .map_err(error)?;
        let models = SynchronizedPhase::new(
            load_models(root, assets, has_references, device, cancel)?,
            device.clone(),
            "Magic Prompt adapter and Qwen3-VL",
        );
        crate::observe_component_precision("magic_prompt_qwen3_vl", device, DType::BF16);
        Ok(Self {
            models,
            tokenizer,
            template,
            processor: Qwen35ImageProcessor {
                patch_size: assets.processor.patch_size,
                temporal_patch_size: assets.processor.temporal_patch_size,
                merge_size: assets.processor.merge_size,
                min_pixels: assets.processor.min_pixels,
                max_pixels: assets.processor.max_pixels,
                ..Default::default()
            },
            device: device.clone(),
        })
    }

    pub(crate) fn release(self) -> gen_core::Result<()> {
        Ok(self.models.release()?)
    }

    pub(crate) fn generate(
        &self,
        turn: MagicPromptTurn<'_>,
        sampling: MagicPromptSampling,
        cancel: &CancelFlag,
        on_token: &mut dyn FnMut(),
    ) -> gen_core::Result<String> {
        cancel.check()?;
        let rendered = self
            .template
            .render_structured(
                &turn.template_messages(),
                &RenderOptions {
                    add_generation_prompt: true,
                    ..Default::default()
                },
            )
            .map_err(error)?;
        let mut references = Vec::with_capacity(turn.references.len());
        let mut grids = Vec::with_capacity(turn.references.len());
        for reference in turn.references {
            cancel.check()?;
            let image = prepare_reference(reference.image)?;
            let (height, width) = self
                .processor
                .smart_resize(image.height as usize, image.width as usize)
                .map_err(error)?;
            let patch = self.processor.patch_size;
            grids.push([1, (height / patch) as i32, (width / patch) as i32]);
            references.push(image);
        }
        let merge = self.processor.merge_size as i32;
        let ids = expand_image_slots(
            self.tokenizer.encode_ids(&rendered, false).map_err(error)?,
            &grids,
            merge,
        )?;
        let capacity = ids.len() + sampling.max_new_tokens as usize;
        if capacity > CONTEXT_LENGTH {
            return Err(error(format!(
                "prompt exceeds the {CONTEXT_LENGTH}-token Qwen3-VL context"
            )));
        }
        cancel.check()?;
        let lm = &self.models.lm;
        let ids_tensor =
            candle_llm::primitives::input_ids(&ids, &self.device).map_err(llm_error)?;
        let mut embeds = lm.embed_input_ids(&ids_tensor).map_err(llm_error)?;
        let mut deepstack = Vec::new();
        if !references.is_empty() {
            let vision = self
                .models
                .vision
                .as_ref()
                .ok_or_else(|| error("vision model was not loaded for an edit"))?;
            let mut features = Vec::with_capacity(references.len());
            // A tower frame attends only to its own patches. Retain each completed feature
            // sequence and release its larger FP32 input before processing the next reference.
            for (image, grid) in references.into_iter().zip(&grids) {
                cancel.check()?;
                let (pixels, prepared_grid) = self
                    .processor
                    .preprocess(
                        &image.pixels,
                        image.width as usize,
                        image.height as usize,
                        &self.device,
                    )
                    .map_err(llm_error)?;
                if prepared_grid.as_slice() != std::slice::from_ref(grid) {
                    return Err(error("prepared reference geometry changed"));
                }
                features.push(
                    with_cancel_scope(cancel, || {
                        vision.forward_with_deepstack(&pixels, &prepared_grid)
                    })
                    .map_err(llm_error)?,
                );
            }
            let pooled = features
                .iter()
                .map(|entry| &entry.pooler_output)
                .collect::<Vec<_>>();
            let pooled = Tensor::cat(&pooled, 0).map_err(error)?;
            embeds = lm
                .splice_vision_features(&embeds, &ids, &pooled, &[IMAGE_PAD])
                .map_err(llm_error)?;
            for tap in 0..features[0].deepstack_features.len() {
                let rows = features
                    .iter()
                    .map(|entry| &entry.deepstack_features[tap])
                    .collect::<Vec<_>>();
                deepstack.push(Tensor::cat(&rows, 0).map_err(error)?);
            }
        }
        cancel.check()?;
        let (t, h, w, delta) = lm
            .mrope_positions(&ids, &grids, IMAGE_PAD, merge)
            .map_err(llm_error)?;
        let mask = ids
            .iter()
            .map(|&token| token == IMAGE_PAD)
            .collect::<Vec<_>>();
        let mut cache = lm.new_cache_for(capacity, 0).map_err(llm_error)?;
        let logits = with_cancel_scope(cancel, || {
            lm.step_prefill_mrope_deepstack(&embeds, [&t, &h, &w], &mut cache, &mask, &deepstack)
        })
        .map_err(llm_error)?;
        cache.set_rope_delta(delta);
        drop((embeds, deepstack));

        let config = GenerationConfig {
            max_new_tokens: sampling.max_new_tokens as usize,
            stop_tokens: sampling.stop_tokens.to_vec(),
            seed: sampling.seed,
            sampling: SamplingParams {
                temperature: sampling.temperature,
                top_k: sampling.top_k,
                top_p: sampling.top_p,
                ..Default::default()
            },
        };
        let (output, _) = generate_step_from_prefill(
            lm,
            &mut cache,
            logits,
            &ids,
            &config,
            cancel,
            &mut |event| {
                if matches!(event, StreamEvent::Token { .. }) {
                    on_token();
                }
            },
            None,
        )
        .map_err(llm_error)?;
        cancel.check()?;
        match output.finish_reason {
            FinishReason::StopToken => {}
            FinishReason::MaxTokens => sampling.check_completion(&output.tokens)?,
            FinishReason::Cancelled => return Err(gen_core::Error::Canceled),
            FinishReason::Stopped => return Err(error("caption decode stopped before EOS")),
        }
        self.tokenizer
            .decode(
                &output
                    .tokens
                    .into_iter()
                    .map(|id| id as u32)
                    .collect::<Vec<_>>(),
                true,
            )
            .map_err(error)
    }
}

fn expand_image_slots(ids: Vec<i32>, grids: &[[i32; 3]], merge: i32) -> gen_core::Result<Vec<i32>> {
    let mut slots = grids.iter();
    let mut expanded = Vec::with_capacity(ids.len());
    for id in ids {
        if id == IMAGE_PAD {
            let [t, h, w] = slots
                .next()
                .copied()
                .ok_or_else(|| error("unexpected image placeholder in the prompt"))?;
            let count = t * (h / merge) * (w / merge);
            expanded.extend(std::iter::repeat_n(id, count as usize));
        } else {
            expanded.push(id);
        }
    }
    if slots.next().is_some() {
        return Err(error("chat template omitted a reference image placeholder"));
    }
    Ok(expanded)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_targets_cover_the_official_language_vision_and_merger_pairs() {
        let cfg = Ideogram4TextEncoderConfig::qwen3_vl_8b();
        let language = language_targets(cfg.num_layers).collect::<std::collections::HashSet<_>>();
        let vision = vision_targets(&Qwen35VisionConfig::qwen3_vl())
            .collect::<std::collections::HashSet<_>>();
        assert_eq!((language.len(), vision.len()), (252, 116));
        let keys = language
            .iter()
            .chain(&vision)
            .flat_map(|name| factor_keys(name))
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(keys.len(), 736);
        assert!(keys.contains(
            "base_model.model.model.visual.deepstack_merger_list.2.linear_fc2.lora_B.weight"
        ));
        assert!(keys.contains(
            "base_model.model.model.language_model.layers.35.mlp.down_proj.lora_A.weight"
        ));
    }

    #[test]
    fn peft_projection_binds_through_shared_weights_without_folding() {
        let device = Device::Cpu;
        let base = Tensor::zeros((4, 3), DType::BF16, &device).unwrap();
        let a = Tensor::zeros((2, 3), DType::F32, &device).unwrap();
        let b = Tensor::zeros((4, 2), DType::F32, &device).unwrap();
        let op = Arc::new(PeftLoraLinear::new(base, a, b, 0.25).unwrap());
        assert!(op.dense_weight().is_err());
        let projection = candle_llm::primitives::Projection::from_native(
            candle_gen::candle_nn::Linear::from_native(op, None),
        )
        .unwrap();
        assert_eq!(projection.dims(), (4, 3));
        assert_eq!(projection.resident_bytes(), Some(80));
        assert!(!projection.is_quantized());
    }

    #[test]
    fn image_placeholders_keep_each_ordered_slot_even_when_geometry_repeats() {
        let ids = vec![11, IMAGE_PAD, 12, IMAGE_PAD, 13, IMAGE_PAD, 14];
        let grids = [[1, 2, 2], [1, 4, 4], [1, 2, 2]];
        let expanded = expand_image_slots(ids.clone(), &grids, 2).unwrap();
        assert_eq!(
            expanded,
            [11, IMAGE_PAD, 12, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, IMAGE_PAD, 13, IMAGE_PAD, 14]
        );
        assert!(expand_image_slots(ids.clone(), &grids[..2], 2).is_err());
        assert!(expand_image_slots(ids, &[[1, 2, 2]; 4], 2).is_err());
    }
}
