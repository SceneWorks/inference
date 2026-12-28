//! JoyCaption — the LLaVA vision-language model, served through the engine's multimodal contract
//! (story 7157).
//!
//! `fancyfeast/llama-joycaption-beta-one-hf-llava` is a `LlavaForConditionalGeneration`: a SigLIP2
//! vision tower ([`crate::models::SiglipVisionTower`]) encodes the image, a two-layer GELU MLP
//! projector lifts the penultimate-layer patch features into the language hidden size, those 729
//! projected rows replace the expanded image-token placeholders in the prompt embeddings, and a
//! Llama-3.1 8B decoder ([`crate::models::CausalLm`], reused as-is) generates the caption.
//!
//! Only the **model** lives here — the vision tower, projector, image splice, the model's LLaVA
//! chat-input format, and generation (repetition penalty + stop tokens + cancellation). The
//! caption-type product templates stay with the consumer; this crate depends on nothing gen-ai.
//!
//! Numerics mirror the reference engine for output parity: the vision tower + projector run in f32
//! against the f32-preprocessed pixels (MLX promotes the bf16 weights), then the projected features
//! are cast to bf16 and spliced into the bf16 token embeddings before the bf16 Llama decode.

use crate::primitives::Projection;
use std::path::Path;

use mlx_rs::ops::concatenate_axis;
use mlx_rs::{Array, Dtype};
use serde_json::Value;

use core_llm::{
    Channel, Content, DecodeReport, Error as CoreError, FinishReason as CoreFinish,
    IncrementalDetok, LoadSpec, Result as CoreResult, StreamEvent as CoreEvent, TextLlm,
    TextLlmCapabilities, TextLlmDescriptor, TextLlmOutput, TextLlmRequest, Tokenizer, Usage,
};

use crate::config::ModelConfig;
use crate::decode::{
    generate_speculative, CancelFlag, EngineOptions, FinishReason, GenerationConfig, NoProposer,
    SpeculativePrompt, StreamEvent as DecodeEvent,
};
use crate::error::{to_core, Error, Result};
use crate::image::{SiglipImageProcessor, SiglipPreprocess};
use crate::models::siglip::{
    select_vision_feature, SiglipVisionConfig, SiglipVisionTower, StagedSiglipVision,
};
use crate::models::CausalLm;
use crate::primitives::nn::{gelu, gelu_tanh};
use crate::primitives::sampler::SamplingParams;
use crate::primitives::{input_ids, Weights};

/// The registry id of the JoyCaption provider.
pub const PROVIDER_ID: &str = "mlx-joycaption";

/// HF `image_token_index` — the single placeholder token expanded to the image rows.
pub const IMAGE_TOKEN_ID: i32 = 128077;
/// Number of SigLIP patch tokens spliced in for one image (27×27).
pub const IMAGE_SEQ_LENGTH: usize = 729;
/// The SigLIP hidden-state layer the projector reads (HF `vision_feature_layer`).
pub const VISION_FEATURE_LAYER: i32 = -2;

/// Generation stops on any of Llama-3's end tokens (`<|end_of_text|>`, `<|eom_id|>`, `<|eot_id|>`).
pub const STOP_TOKENS: &[i32] = &[128001, 128008, 128009];

/// JoyCaption's default system prompt.
pub const SYSTEM_PROMPT: &str = "You are a helpful image captioner.";
const CUTTING_KNOWLEDGE_DATE: &str = "December 2023";
const DEFAULT_DATE_STRING: &str = "26 July 2024";
const IMAGE_TOKEN: &str = "<|reserved_special_token_69|>";
const IMAGE_START_TOKEN: &str = "<|reserved_special_token_70|>";
const IMAGE_END_TOKEN: &str = "<|reserved_special_token_71|>";

/// Build the model's single-turn LLaVA chat input with the default system prompt.
pub fn build_chat_text(prompt: &str) -> String {
    build_chat_text_with_system(prompt, SYSTEM_PROMPT, DEFAULT_DATE_STRING, true)
}

/// Build the model's LLaVA chat input: a Llama-3 header-wrapped system + user turn, with the image
/// markers (`start | image | end`) prepended to the user text. Mirrors the model's processor format
/// exactly (it is the model's input contract, not product policy).
pub fn build_chat_text_with_system(
    prompt: &str,
    system_prompt: &str,
    date_string: &str,
    add_generation_prompt: bool,
) -> String {
    let user_prompt = prompt.replace(IMAGE_TOKEN, "");
    let user_prompt = user_prompt.trim_start();
    let mut text = format!(
        "<|start_header_id|>system<|end_header_id|>\n\n\
         Cutting Knowledge Date: {CUTTING_KNOWLEDGE_DATE}\n\
         Today Date: {date_string}\n\n\
         {system_prompt}<|eot_id|>\
         <|start_header_id|>user<|end_header_id|>\n\n\
         {IMAGE_START_TOKEN}{IMAGE_TOKEN}{IMAGE_END_TOKEN}{user_prompt}<|eot_id|>"
    );
    if add_generation_prompt {
        text.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    }
    text
}

/// The GELU variant a LLaVA checkpoint configures for its multimodal projector.
///
/// Keep this closed rather than accepting approximate aliases: these alternatives are numerically
/// different, and an unrecognized checkpoint must not silently load with the wrong projector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectorActivation {
    /// HF `gelu`: exact erf-GELU.
    GeluErf,
    /// HF `gelu_pytorch_tanh`: tanh-approximate GELU.
    GeluTanh,
}

impl ProjectorActivation {
    fn from_config(v: &Value) -> Result<Self> {
        match v.get("projector_hidden_act").and_then(Value::as_str) {
            Some("gelu") => Ok(Self::GeluErf),
            Some("gelu_pytorch_tanh") => Ok(Self::GeluTanh),
            Some(value) => Err(Error::Config(format!(
                "joycaption: unsupported projector_hidden_act {value:?}; expected \"gelu\" or \"gelu_pytorch_tanh\""
            ))),
            None => Err(Error::Config(
                "joycaption: config.json has no string projector_hidden_act".into(),
            )),
        }
    }

    fn apply(self, x: &Array) -> Result<Array> {
        match self {
            Self::GeluErf => gelu(x),
            Self::GeluTanh => gelu_tanh(
                x,
                crate::primitives::activation::ActivationRole::VisionEncoder,
            ),
        }
    }
}

/// The LLaVA multimodal projector: `linear_2(act(linear_1(x)))`, both layers with bias.
pub struct LlavaProjector {
    linear1: Projection,
    linear2: Projection,
    activation: ProjectorActivation,
}

impl LlavaProjector {
    /// Load HF `multi_modal_projector.{linear_1,linear_2}.{weight,bias}` (cast to bf16).
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        activation: ProjectorActivation,
    ) -> Result<Self> {
        let load = |layer: &str| -> Result<Projection> {
            let weight = format!("{prefix}.{layer}.weight");
            if let Some(native) = Projection::native(w, &weight, true)? {
                return Ok(native);
            }
            Ok(Projection::Dense {
                weight: w.require(&weight)?.as_dtype(Dtype::Bfloat16)?,
                bias: Some(
                    w.require(&format!("{prefix}.{layer}.bias"))?
                        .as_dtype(Dtype::Bfloat16)?,
                ),
            })
        };
        let model = Self {
            linear1: load("linear_1")?,
            linear2: load("linear_2")?,
            activation,
        };
        w.verify_accessed_gpu_view()?;
        Ok(model)
    }

    /// Project SigLIP features `[b, seq, 1152]` to language features `[b, seq, hidden]`. The f32
    /// input promotes the bf16 weights to f32, matching the reference.
    pub fn forward(&self, features: &Array) -> Result<Array> {
        let h = self.activation.apply(&self.linear1.forward(features)?)?;
        self.linear2.forward(&h)
    }
}

/// HF LLaVA prompt expansion: each `IMAGE_TOKEN_ID` becomes `IMAGE_SEQ_LENGTH` placeholders so the
/// projected image rows replace them one-for-one.
pub fn expand_image_tokens(ids: &[i32]) -> Vec<i32> {
    expand_image_tokens_with(ids, IMAGE_SEQ_LENGTH)
}

fn expand_image_tokens_with(ids: &[i32], image_seq_length: usize) -> Vec<i32> {
    let mut out = Vec::with_capacity(ids.len() + image_seq_length.saturating_sub(1));
    for &id in ids {
        if id == IMAGE_TOKEN_ID {
            out.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, image_seq_length));
        } else {
            out.push(id);
        }
    }
    out
}

/// Gather index that replaces each image-token row with the next projected image row: text position
/// `p` keeps row `p`; the `k`-th image token maps to row `n_text + k` (the appended features).
fn image_gather_index(ids: &[i32], n_vis: usize, n_text: usize) -> Result<Vec<i32>> {
    if ids.len() != n_text {
        return Err(Error::Msg(format!(
            "joycaption splice: ids length {} != embedding rows {n_text}",
            ids.len()
        )));
    }
    let count = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    if count != n_vis {
        return Err(Error::Msg(format!(
            "joycaption splice: {count} image tokens != {n_vis} projected image rows"
        )));
    }
    let mut out = Vec::with_capacity(n_text);
    let mut vi = 0i32;
    for (p, &id) in ids.iter().enumerate() {
        if id == IMAGE_TOKEN_ID {
            out.push(n_text as i32 + vi);
            vi += 1;
        } else {
            out.push(p as i32);
        }
    }
    Ok(out)
}

/// Replace the image-token rows of `embeds` (`[b, s, h]`) with `features` (`[b, n_vis, h]` or
/// `[n_vis, h]`), keeping all other rows. `expanded_ids` must already be image-token-expanded.
fn splice_image_features(embeds: &Array, expanded_ids: &[i32], features: &Array) -> Result<Array> {
    let sh = embeds.shape();
    let (b, s, h) = (sh[0], sh[1], sh[2]);
    let n_text = b * s;
    let fsh = features.shape();
    let feat = match *fsh {
        [fb, fs, fh] if fb == b && fh == h => features.reshape(&[fb * fs, h])?,
        [fs, fh] if fh == h => features.reshape(&[fs, h])?,
        _ => {
            return Err(Error::Msg(format!(
                "joycaption splice: features must be [b, n_vis, {h}] or [n_vis, {h}], got {fsh:?}"
            )))
        }
    };
    let n_vis = feat.shape()[0];
    let gather = image_gather_index(expanded_ids, n_vis as usize, n_text as usize)?;
    let embeds_flat = embeds.reshape(&[n_text, h])?;
    let src = concatenate_axis(&[&embeds_flat, &feat], 0)?;
    let idx = Array::from_slice(&gather, &[n_text]);
    Ok(src.take_axis(&idx, 0)?.reshape(&[b, s, h])?)
}

/// The result of a caption generation.
#[derive(Clone, Debug)]
pub struct JoyGeneration {
    /// Generated token ids (excludes the prompt and any stop token).
    pub tokens: Vec<i32>,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
    /// The measured decode report of the engine run (the provider adds the request's fallbacks).
    pub report: DecodeReport,
}

/// The loaded JoyCaption VLM: vision tower, projector, language decoder, and image preprocessor.
pub struct JoyCaptionModel {
    load_report: core_llm::LoadReport,
    vision: StagedSiglipVision,
    projector: LlavaProjector,
    language: CausalLm,
    processor: SiglipImageProcessor,
    image_seq_length: usize,
    offload_policy: core_llm::OffloadPolicy,
}

impl JoyCaptionModel {
    /// Load from a `LlavaForConditionalGeneration` snapshot directory. Parses the nested
    /// `text_config` for the Llama decoder and loads the LLaVA-prefixed weight tree.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_dir_with_policy(dir, core_llm::OffloadPolicy::Resident)
    }

    /// Like [`from_dir`](Self::from_dir), honoring `offload_policy`: under
    /// [`core_llm::OffloadPolicy::Sequential`], the SigLIP vision tower stays on disk until an
    /// image is encoded and is released immediately after visual projection before decoder prefill.
    pub fn from_dir_with_policy(
        dir: impl AsRef<Path>,
        offload_policy: core_llm::OffloadPolicy,
    ) -> Result<Self> {
        Self::from_dir_with_residency(dir, offload_policy, core_llm::LayerResidency::Resident)
    }

    /// Like [`from_dir_with_policy`](Self::from_dir_with_policy), additionally honoring
    /// `layer_residency` (`SW-7428` / `OPT-1`): under `Sequential`, decoder layers stream per pass
    /// instead of remaining resident.
    pub fn from_dir_with_residency(
        dir: impl AsRef<Path>,
        offload_policy: core_llm::OffloadPolicy,
        layer_residency: core_llm::LayerResidency,
    ) -> Result<Self> {
        let dir = dir.as_ref();
        let text = crate::__model_input_reader!(
            std::fs::read_to_string(dir.join("config.json")),
            "crates/llm/mlx-llm/src/joycaption.rs::from_dir::std::fs::read_to_string@10743",
            ArtifactInput,
            dir.join("config.json"),
            |__model_input_path| std::fs::read_to_string(__model_input_path)
        )?;
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| Error::Config(format!("joycaption config.json: {e}")))?;
        let tc = v
            .get("text_config")
            .ok_or_else(|| Error::Config("joycaption: config.json has no text_config".into()))?;
        let llama_cfg = ModelConfig::from_json(tc)?;
        let projector_activation = ProjectorActivation::from_config(&v)?;
        let vision_cfg = v
            .get("vision_config")
            .map(SiglipVisionConfig::from_json)
            .unwrap_or_default();

        let stage_vision = offload_policy.is_sequential();
        let stream_layers = layer_residency.is_sequential();
        let staged = if stage_vision {
            Some(StagedSiglipVision::on_demand(
                dir,
                "vision_tower.vision_model",
                vision_cfg,
            )?)
        } else {
            None
        };
        let source = crate::residency::StreamedWeightsSource::Dir(dir.to_path_buf());
        let w = if stream_layers {
            source.open_non_layer_excluding(|name| {
                stage_vision && name.starts_with("vision_tower.")
            })?
        } else if stage_vision {
            Weights::from_dir_without(dir, |name| name.starts_with("vision_tower."))?
        } else {
            Weights::from_dir(dir)?
        };
        let language = if stream_layers {
            let m =
                CausalLm::build_sequential_lazy(&w, source, "language_model", llama_cfg, None, 1)?;
            w.verify_accessed_gpu_view()?;
            m.materialize_weights()?;
            m
        } else {
            CausalLm::from_weights(&w, "language_model", llama_cfg)?
        };
        let vision = match staged {
            Some(vision) => vision,
            None => StagedSiglipVision::resident(SiglipVisionTower::from_weights(
                &w,
                "vision_tower.vision_model",
                vision_cfg,
            )?),
        };
        let projector =
            LlavaProjector::from_weights(&w, "multi_modal_projector", projector_activation)?;
        let processor = SiglipImageProcessor {
            size: vision_cfg.image_size as usize,
            ..SiglipImageProcessor::default()
        };
        Ok(Self {
            vision,
            projector,
            language,
            processor,
            image_seq_length: vision_cfg.num_patches() as usize,
            load_report: w.native_load_report(),
            offload_policy,
        })
    }

    /// Whether the SigLIP vision tower weights are currently resident in memory.
    pub fn vision_encoder_loaded(&self) -> bool {
        self.vision.is_loaded()
    }

    /// The decoder layer streaming observation record, or `None` when layers are resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.language.stream_observation()
    }

    /// The language config.
    pub fn language_config(&self) -> &ModelConfig {
        self.language.config()
    }

    /// Encode `pixels` (interleaved RGB8, `width*height*3` bytes) into projected image features
    /// `[1, IMAGE_SEQ_LENGTH, hidden]` (f32).
    pub fn image_features(&self, pixels: &[u8], width: usize, height: usize) -> Result<Array> {
        let _small_pieces = self
            .offload_policy
            .is_sequential()
            .then(crate::models::qwen35::qwen4::SmallPieces::begin);
        let release_guard = self
            .offload_policy
            .is_sequential()
            .then(|| self.vision.release_guard());
        let pix = self.processor.preprocess(pixels, width, height)?;
        let out = self.vision.get()?.forward(&pix)?;
        let feat = select_vision_feature(&out, VISION_FEATURE_LAYER)?;
        let projected = self.projector.forward(&feat)?;
        if self.offload_policy.is_sequential() {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new()
                .materialize(&projected)
                .map_err(|e| Error::Msg(format!("joycaption vision materialize: {e}")))?;
        }
        drop(release_guard);
        Ok(projected)
    }

    /// Generate a caption from a tokenized prompt (containing a single [`IMAGE_TOKEN_ID`]) and the
    /// projected image features. Emits each token through `on_token(id, step)`. The spliced prompt
    /// is prefilled here; the decode is the speculative engine's token-at-a-time loop
    /// ([`NoProposer`]), so the caption carries a measured [`DecodeReport`] (epic sc-24432).
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &self,
        prompt_ids: &[i32],
        image_features: &Array,
        params: &SamplingParams,
        max_new_tokens: usize,
        seed: Option<u64>,
        stop_tokens: &[i32],
        cancel: &CancelFlag,
        on_token: &mut dyn FnMut(i32, usize),
    ) -> Result<JoyGeneration> {
        if prompt_ids.is_empty() {
            return Err(Error::Msg("joycaption: empty prompt".into()));
        }
        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let prefill_cancel = crate::decode::cancel::watch_prefill(cancel);
        let _small_pieces = self
            .offload_policy
            .is_sequential()
            .then(crate::models::qwen35::qwen4::SmallPieces::begin);

        // Splice the (bf16) image rows into the (bf16) token embeddings, then decode in bf16.
        let expanded = expand_image_tokens_with(prompt_ids, self.image_seq_length);
        let ids_arr = input_ids(&expanded);
        let embeds = self.language.embed(&ids_arr)?;
        let feat_bf16 = image_features.as_dtype(Dtype::Bfloat16)?;
        let spliced = splice_image_features(&embeds, &expanded, &feat_bf16)?;

        let mut cache = self.language.new_cache();
        let logits = self
            .language
            .decode_logits_from_embeds(&spliced, &mut cache, 0)?;
        crate::decode::cancel::check_prefill()?;
        drop(prefill_cancel);
        let config = GenerationConfig {
            max_new_tokens,
            sampling: *params,
            seed,
            stop_tokens: stop_tokens.to_vec(),
        };
        let run = generate_speculative(
            &self.language,
            &mut NoProposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: None,
                history: &expanded,
                position_delta: 0,
            },
            &config,
            0,
            cancel,
            &mut |event| {
                if let DecodeEvent::Token { id, step } = event {
                    on_token(id, step);
                }
            },
            EngineOptions::default(),
        )?;
        Ok(JoyGeneration {
            tokens: run.output.tokens,
            finish_reason: run.output.finish_reason,
            report: run.report,
        })
    }
}

/// JoyCaption served as a multimodal [`core_llm::TextLlm`] provider.
pub struct JoyCaptionProvider {
    descriptor: TextLlmDescriptor,
    model: JoyCaptionModel,
    tokenizer: Tokenizer,
    /// The speculative option a request that leaves it unset runs with — the MLX row of the
    /// defaults table ([`core_llm::defaults::MLX`], E5). The captioner runs no proposer, so a
    /// non-`off` default is reported as the named no-proposer fallback, as an explicit one is.
    speculative_default: core_llm::Speculative,
}

impl JoyCaptionProvider {
    /// Load from a snapshot directory (config.json + tokenizer.json + shards).
    pub fn load(spec: &LoadSpec) -> CoreResult<Self> {
        let _load_cancel = core_llm::install_load_cancel(spec.cancel.clone());
        spec.verify_source_pins()?;
        spec.reject_tensor_parallel("mlx-joycaption")?;
        if spec.quantize.is_some() {
            return Err(CoreError::Unsupported(
                "joycaption: load-time quantization is not supported".into(),
            ));
        }
        let dir = spec.source_path();
        let model = JoyCaptionModel::from_dir_with_residency(
            dir,
            spec.offload_policy,
            spec.layer_residency,
        )
        .map_err(to_core)?;
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))?;
        spec.verify_source_pins()?;
        spec.reject_tensor_parallel("mlx-joycaption")?;
        Ok(Self {
            descriptor: descriptor(),
            model,
            tokenizer,
            speculative_default: core_llm::defaults::MLX.speculative,
        })
    }

    /// Whether the SigLIP vision tower weights are currently resident in memory.
    pub fn vision_encoder_loaded(&self) -> bool {
        self.model.vision_encoder_loaded()
    }

    /// The decoder layer streaming observation record, or `None` when layers are resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        self.model.stream_observation()
    }

    /// Render the request's messages into the model's LLaVA chat prompt + the single image.
    fn build_inputs<'a>(
        &self,
        req: &'a TextLlmRequest,
    ) -> CoreResult<(String, &'a core_llm::ImageRef)> {
        let mut image = None;
        let mut user_text = String::new();
        let mut system = None;
        for msg in &req.messages {
            for c in &msg.content {
                if let Content::Image(img) = c {
                    if image.is_some() {
                        return Err(CoreError::Unsupported(
                            "joycaption: exactly one image is supported".into(),
                        ));
                    }
                    image = Some(img);
                }
            }
            match msg.role {
                core_llm::Role::System => system = Some(msg.text_content()),
                _ => {
                    let t = msg.text_content();
                    if !t.is_empty() {
                        if !user_text.is_empty() {
                            user_text.push(' ');
                        }
                        user_text.push_str(&t);
                    }
                }
            }
        }
        let image = image
            .ok_or_else(|| CoreError::InvalidRequest("joycaption: request has no image".into()))?;
        let system = system.unwrap_or_else(|| SYSTEM_PROMPT.to_string());
        Ok((
            build_chat_text_with_system(&user_text, &system, DEFAULT_DATE_STRING, true),
            image,
        ))
    }
}

impl TextLlm for JoyCaptionProvider {
    fn load_report(&self) -> Option<core_llm::LoadReport> {
        Some(self.model.load_report.clone())
    }

    fn descriptor(&self) -> &TextLlmDescriptor {
        &self.descriptor
    }

    fn validate(&self, req: &TextLlmRequest) -> CoreResult<()> {
        self.descriptor
            .capabilities
            .validate_request(&self.descriptor.id, req)
    }

    fn plan_execution(
        &self,
        _request: &core_llm::TextLlmRequest,
    ) -> core_llm::Result<core_llm::ExecutionIdentity> {
        Ok(core_llm::token_execution::unavailable(
            "token_runtime_plan_unavailable",
            "Sampler fallback, prefix reuse and adaptive decode are observed only during execution",
            "completed_decode_path",
        ))
    }

    fn generate_with_execution_report(
        &self,
        request: &core_llm::TextLlmRequest,
        events: &mut dyn FnMut(core_llm::StreamEvent),
    ) -> core_llm::Result<core_llm::CompletedTextLlm> {
        let scope = core_llm::token_execution::TokenExecutionScope::new();
        scope.observe_numeric_policy(crate::provider::numeric_policy(
            &self.model.load_report,
            self.model.language.is_quantized(),
        ));
        let output = self.generate(request, &mut |event| {
            core_llm::token_execution::without_observations(|| events(event))
        })?;
        if request.cancel.is_cancelled() {
            return Err(core_llm::Error::Canceled);
        }
        scope.finish_text(output, self.descriptor())
    }

    fn generate(
        &self,
        req: &TextLlmRequest,
        on_event: &mut dyn FnMut(CoreEvent),
    ) -> CoreResult<TextLlmOutput> {
        let _progress = req.install_progress();
        self.validate(req)?;
        if req.cancel.is_cancelled() {
            return Err(CoreError::Canceled);
        }

        let (chat_text, image) = self.build_inputs(req)?;
        let prompt_ids: Vec<i32> = self
            .tokenizer
            .encode(&chat_text, false)?
            .into_iter()
            .map(|id| id as i32)
            .collect();
        // Prompt length the engine sees = expanded (image token → image_seq_length rows).
        let prompt_len =
            expand_image_tokens_with(&prompt_ids, self.model.image_seq_length).len() as u32;

        core_llm::report_generation_phase(core_llm::GenerationPhase::Prefilling);
        let features = {
            let _prefill_cancel = crate::decode::cancel::watch_prefill(&req.cancel);
            crate::decode::cancel::check_prefill().map_err(to_core)?;
            let features = self
                .model
                .image_features(&image.pixels, image.width as usize, image.height as usize)
                .map_err(to_core)?;
            crate::decode::cancel::check_prefill().map_err(to_core)?;
            features
        };

        let params = SamplingParams::from(&req.sampling);
        let max_new = req.max_new_tokens as usize;

        // Stream contract token events via incremental detokenization (re-decode, emit new suffix).
        // The `IncrementalDetok` guard holds back lossy U+FFFD placeholders so a multi-byte
        // character split across BPE tokens streams intact (no mid-char slice panic) — sc-12452.
        let tokenizer = &self.tokenizer;
        let mut acc: Vec<u32> = Vec::new();
        let mut detok = IncrementalDetok::new();
        let mut on_token = |id: i32, step: usize| {
            acc.push(id as u32);
            if let Ok(text) = tokenizer.decode(&acc, true) {
                if let Some(delta) = detok.push(&text) {
                    on_event(CoreEvent::Token {
                        id: id as u32,
                        text: delta.to_string(),
                        index: step,
                        channel: Channel::Content, // captioner: no reasoning mode
                    });
                }
            }
        };
        let gen = self
            .model
            .generate(
                &prompt_ids,
                &features,
                &params,
                max_new,
                req.seed,
                STOP_TOKENS,
                &req.cancel,
                &mut on_token,
            )
            .map_err(to_core)?;

        let gen_u32: Vec<u32> = gen.tokens.iter().map(|&i| i as u32).collect();
        let text = tokenizer.decode(&gen_u32, true)?;
        let finish = map_finish(gen.finish_reason);
        let usage = Usage {
            prompt_tokens: prompt_len,
            generated_tokens: gen.tokens.len() as u32,
        };
        // A captioner advertises no proposer and has no prefix cache: the request's speculative
        // fallback and the prefix-cache reason join the measured report in the shared words
        // Candle's LLaVA uses — never a silent downgrade (E2, E8).
        let report = gen
            .report
            .with_captioner_reasons(req.speculative_or(self.speculative_default))
            .with_captioner_tree_reason(req.speculative_verify);
        on_event(CoreEvent::Done {
            finish_reason: finish,
            usage,
        });
        Ok(caption_output(
            text,
            usage,
            Some(report),
            finish,
            req.kv_compression,
        ))
    }
}

/// The output of one caption: no reasoning or tools, its measured `decode` report, and — the
/// LLaVA wrapper having no compressed-KV table family — the dense KV-cache report for the
/// request's `policy` (sc-20683).
fn caption_output(
    text: String,
    usage: Usage,
    decode: Option<core_llm::DecodeReport>,
    finish: CoreFinish,
    policy: core_llm::KvCompressionPolicy,
) -> TextLlmOutput {
    TextLlmOutput {
        timings: None,
        text,
        thinking: None,
        tool_calls: Vec::new(),
        usage,
        mtp: None,
        decode,
        finish_reason: Some(finish),
        kv_cache: Some(core_llm::KvCacheReport::without_table_family(policy)),
        commentary: None,
        assistant_messages: Vec::new(),
        policy_trace: None,
    }
}

/// The JoyCaption provider descriptor (constructible without weights; used for registration).
pub fn descriptor() -> TextLlmDescriptor {
    TextLlmDescriptor {
        id: PROVIDER_ID.to_string(),
        family: "joycaption".to_string(),
        backend: "mlx".to_string(),
        capabilities: TextLlmCapabilities {
            max_context_tokens: 0,
            max_new_tokens: 0,
            supports_system_prompt: true,
            supports_vision: true,
            supports_video: false,
            // Text+vision captioner; no audio path at all.
            supports_audio: false,
            supports_thinking: false,
            supports_reasoning_effort: false,
            reasoning_efforts: Vec::new(),
            model_sampling_defaults: None,
            supports_preserve_thinking: false,
            supports_tools: false,
            mtp: None,
            speculative: Vec::new(),
            supported_constraints: Vec::new(),
            tree_verify: None,
            prefix_checkpoints: None,
            supports_lora_adapter: false,
            supports_developer: false,
            supports_commentary: false,
            always_on_reasoning: false,
            image_soft_token_budgets: Vec::new(),
        },
    }
}

fn map_finish(f: FinishReason) -> CoreFinish {
    match f {
        // `Stopped` (a host stop condition) maps to `Stop` like an EOS id; JoyCaption's loop never
        // produces it, but the mapping stays total.
        FinishReason::StopToken | FinishReason::Stopped => CoreFinish::Stop,
        FinishReason::MaxTokens => CoreFinish::Length,
        FinishReason::Cancelled => CoreFinish::Cancelled,
    }
}

/// Ordinary registration used by explicit runtime bundles.
pub const REGISTRATION: core_llm::TextLlmRegistration = core_llm::TextLlmRegistration {
    descriptor,
    load: load_registered,
    can_load,
    // No per-snapshot vision distinction: this dedicated vision provider's static descriptor
    // already declares `supports_vision=true` for every (LLaVA) snapshot its `can_load` claims,
    // so the core-llm gate's static fallback is correct. (`None` ⇒ unchanged prior behavior.)
    weightless_vision: None,
    // JoyCaption is a text+vision captioner with no audio path at all; the static descriptor's
    // `supports_audio=false` is correct for every snapshot it claims.
    weightless_audio: None,
};

fn load_registered(spec: &LoadSpec) -> CoreResult<Box<dyn TextLlm>> {
    Ok(Box::new(JoyCaptionProvider::load(spec)?))
}

/// Weightless model-first probe (story 7406): can the `mlx-joycaption` vision provider serve the
/// snapshot at `spec.source`? Reads **only** `config.json` and keys on the LLaVA structural
/// signature — a nested `text_config` (the language decoder) plus a `vision_config` (the SigLIP
/// tower) — which `JoyCaptionModel::from_dir` requires. Never opens a safetensors shard.
pub fn can_load(spec: &LoadSpec) -> bool {
    let dir = spec.source_path();
    let path = if dir.is_dir() {
        dir.join("config.json")
    } else {
        dir.to_path_buf()
    };
    let Ok(text) = std::fs::read_to_string(path) else {
        return false;
    };
    let Ok(v) = serde_json::from_str::<Value>(&text) else {
        return false;
    };
    can_load_value(&v)
}

/// Pure LLaVA-signature decision over a parsed `config.json` (split out for unit testing). Requires a
/// nested `text_config` (Llama decoder) + a `vision_config` (SigLIP tower) **and** the LLaVA / SigLIP
/// signature, so a *non*-LLaVA VLM (e.g. a Qwen-VL `qwen3_5` wrapper) is NOT claimed here and is
/// served text-only by `mlx-llama` instead (sc-7626).
pub(crate) fn can_load_value(v: &Value) -> bool {
    if v.get("text_config").is_none() || v.get("vision_config").is_none() {
        return false;
    }
    let arch_is_llava = v
        .get("architectures")
        .and_then(|a| a.as_array())
        .and_then(|a| a.first())
        .and_then(|s| s.as_str())
        .map(|s| s.to_lowercase().contains("llava"))
        .unwrap_or(false);
    let vision_is_siglip = v
        .get("vision_config")
        .and_then(|vc| vc.get("model_type"))
        .and_then(|s| s.as_str())
        .map(|s| s.to_lowercase().contains("siglip"))
        .unwrap_or(false);
    arch_is_llava || vision_is_siglip
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use serde_json::json;

    /// sc-20683: every caption reports the dense KV cache with the shared reason for its policy.
    #[test]
    fn caption_output_reports_the_dense_kv_cache_for_the_policy() {
        use core_llm::{
            KvCacheFallbackReason as Reason, KvCacheReport, KvCompressionPolicy as Policy,
        };
        for (policy, reason) in [
            (Policy::Off, Reason::PolicyDisabled),
            (Policy::Qualified, Reason::UnqualifiedModel),
        ] {
            let output = caption_output(
                String::new(),
                Usage::default(),
                None,
                CoreFinish::Stop,
                policy,
            );
            assert_eq!(output.kv_cache, Some(KvCacheReport::dense(reason, None)));
        }
    }

    #[test]
    fn can_load_claims_llava_not_qwen_vl() {
        // Real LLaVA (JoyCaption) signature: claimed.
        let llava = json!({
            "architectures": ["LlavaForConditionalGeneration"], "model_type": "llava",
            "text_config": { "model_type": "llama" },
            "vision_config": { "model_type": "siglip_vision_model" }
        });
        assert!(can_load_value(&llava));
        // Qwen-VL wrapper (Qwen3.6): NOT a LLaVA snapshot — declined so it routes to mlx-llama.
        let qwen_vl = json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5",
            "text_config": { "model_type": "qwen3_5_text" },
            "vision_config": { "model_type": "qwen3_5", "depth": 27 }
        });
        assert!(!can_load_value(&qwen_vl));
        // A plain text model (no vision_config) is never a JoyCaption candidate.
        assert!(!can_load_value(&json!({ "model_type": "qwen3" })));
    }

    #[test]
    fn chat_text_matches_llava_format() {
        let text = build_chat_text("Write a caption.");
        assert_eq!(
            text,
            "<|start_header_id|>system<|end_header_id|>\n\n\
             Cutting Knowledge Date: December 2023\n\
             Today Date: 26 July 2024\n\n\
             You are a helpful image captioner.<|eot_id|>\
             <|start_header_id|>user<|end_header_id|>\n\n\
             <|reserved_special_token_70|><|reserved_special_token_69|><|reserved_special_token_71|>Write a caption.<|eot_id|>\
             <|start_header_id|>assistant<|end_header_id|>\n\n"
        );
    }

    #[test]
    fn expand_replaces_image_token() {
        let ids = [1, IMAGE_TOKEN_ID, 2];
        let expanded = expand_image_tokens(&ids);
        assert_eq!(expanded.len(), 2 + IMAGE_SEQ_LENGTH);
        assert_eq!(expanded[0], 1);
        assert!(expanded[1..1 + IMAGE_SEQ_LENGTH]
            .iter()
            .all(|&t| t == IMAGE_TOKEN_ID));
        assert_eq!(*expanded.last().unwrap(), 2);
    }

    #[test]
    fn gather_index_maps_image_rows_to_appended_features() {
        // ids [10, IMG, IMG, 11], 4 text rows, 2 image rows appended at 4,5.
        let got = image_gather_index(&[10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 11], 2, 4).unwrap();
        assert_eq!(got, vec![0, 4, 5, 3]);
    }

    #[test]
    fn gather_index_rejects_count_mismatch() {
        assert!(image_gather_index(&[IMAGE_TOKEN_ID, 7], 2, 2).is_err());
    }

    #[test]
    fn splice_replaces_only_image_rows() {
        // [1,4,2]: rows for ids [5, IMG, IMG, 6]; features [1,2,2].
        let embeds =
            Array::from_slice(&[1.0f32, 1.0, 10.0, 10.0, 20.0, 20.0, 2.0, 2.0], &[1, 4, 2]);
        let ids = [5, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 6];
        let features = Array::from_slice(&[100.0f32, 101.0, 200.0, 201.0], &[1, 2, 2]);
        let got = splice_image_features(&embeds, &ids, &features).unwrap();
        assert_eq!(
            got.as_slice::<f32>(),
            &[1.0, 1.0, 100.0, 101.0, 200.0, 201.0, 2.0, 2.0]
        );
    }

    #[test]
    fn descriptor_declares_vision() {
        let d = descriptor();
        assert_eq!(d.id, PROVIDER_ID);
        assert!(d.capabilities.supports_vision);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn projector_activation_metadata_selects_distinct_gelu_functions() {
        let erf = ProjectorActivation::from_config(&json!({
            "projector_hidden_act": "gelu"
        }))
        .unwrap();
        let tanh = ProjectorActivation::from_config(&json!({
            "projector_hidden_act": "gelu_pytorch_tanh"
        }))
        .unwrap();
        assert_eq!(erf, ProjectorActivation::GeluErf);
        assert_eq!(tanh, ProjectorActivation::GeluTanh);

        // Identity projections make the output exactly the configured activation. These two GELU
        // definitions are deliberately close, so assert their known f32 values at x=1 rather than
        // merely checking the parsed enum variants.
        let projector = |activation| {
            let weights = Weights::from_map(HashMap::from([
                (
                    "multi_modal_projector.linear_1.weight".into(),
                    Array::from_slice(&[1.0f32], &[1, 1]),
                ),
                (
                    "multi_modal_projector.linear_1.bias".into(),
                    Array::from_slice(&[0.0f32], &[1]),
                ),
                (
                    "multi_modal_projector.linear_2.weight".into(),
                    Array::from_slice(&[1.0f32], &[1, 1]),
                ),
                (
                    "multi_modal_projector.linear_2.bias".into(),
                    Array::from_slice(&[0.0f32], &[1]),
                ),
            ]));
            LlavaProjector::from_weights(&weights, "multi_modal_projector", activation).unwrap()
        };
        let features = Array::from_slice(&[1.0f32], &[1, 1, 1]);
        let erf_out = projector(erf).forward(&features).unwrap().as_slice::<f32>()[0];
        let tanh_out = projector(tanh)
            .forward(&features)
            .unwrap()
            .as_slice::<f32>()[0];
        assert!((erf_out - 0.841_344_7).abs() < 1e-5, "erf GELU: {erf_out}");
        assert!((tanh_out - 0.841_192).abs() < 1e-5, "tanh GELU: {tanh_out}");
        assert!(
            (erf_out - tanh_out).abs() > 1e-4,
            "projector metadata must select distinct GELU functions"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED joycaption::tests::projector_activation_metadata_selects_distinct_gelu_functions");
    }

    #[test]
    fn projector_activation_metadata_rejects_unknown_or_missing_values() {
        for config in [
            json!({ "projector_hidden_act": "gelu_new" }),
            json!({ "projector_hidden_act": "silu" }),
            json!({}),
        ] {
            assert!(matches!(
                ProjectorActivation::from_config(&config),
                Err(Error::Config(_))
            ));
        }
    }

    // ---- The engine decode (epic sc-24432, story sc-24434) on a shape-valid synthetic VLM. ----

    use crate::decode::engine::tests::tiny_llama;
    use crate::synthetic::{word_tokenizer, Synth};

    /// Llama-3's vocabulary width, so the image placeholder id is a real embedding row.
    const VOCAB: i32 = 128_256;

    /// A shape-valid JoyCaption: a one-layer, 8-wide SigLIP tower at the real 384 px / 729-row
    /// geometry, the LLaVA projector and a tiny random Llama over the full Llama-3 vocabulary.
    fn tiny_model() -> JoyCaptionModel {
        let vision_cfg = SiglipVisionConfig {
            hidden_size: 8,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            ..SiglipVisionConfig::default()
        };
        let (h, i) = (vision_cfg.hidden_size, vision_cfg.intermediate_size);
        let text_hidden = 16;
        let mut w = Synth::new(0x10C_A710);
        let v = "vision_tower.vision_model";
        w.randn(
            format!("{v}.embeddings.patch_embedding.weight"),
            &[h, 3, 14, 14],
        )
        .randn(format!("{v}.embeddings.patch_embedding.bias"), &[h])
        .randn(
            format!("{v}.embeddings.position_embedding.weight"),
            &[729, h],
        )
        .layer_norm(&format!("{v}.encoder.layers.0.layer_norm1"), h)
        .layer_norm(&format!("{v}.encoder.layers.0.layer_norm2"), h)
        .layer_norm(&format!("{v}.post_layernorm"), h);
        for proj in ["q_proj", "k_proj", "v_proj", "out_proj"] {
            w.linear(&format!("{v}.encoder.layers.0.self_attn.{proj}"), h, h);
        }
        w.linear(&format!("{v}.encoder.layers.0.mlp.fc1"), i, h)
            .linear(&format!("{v}.encoder.layers.0.mlp.fc2"), h, i)
            .linear("multi_modal_projector.linear_1", text_hidden, h)
            .linear("multi_modal_projector.linear_2", text_hidden, text_hidden);
        let weights = w.weights();
        JoyCaptionModel {
            vision: StagedSiglipVision::resident(
                SiglipVisionTower::from_weights(&weights, v, vision_cfg).unwrap(),
            ),
            projector: LlavaProjector::from_weights(
                &weights,
                "multi_modal_projector",
                ProjectorActivation::GeluErf,
            )
            .unwrap(),
            language: tiny_llama(VOCAB),
            load_report: weights.native_load_report(),
            processor: SiglipImageProcessor::default(),
            image_seq_length: IMAGE_SEQ_LENGTH,
            offload_policy: core_llm::OffloadPolicy::Resident,
        }
    }

    fn gray(width: u32, height: u32) -> core_llm::ImageRef {
        core_llm::ImageRef::new(width, height, vec![0x80; (width * height * 3) as usize]).unwrap()
    }

    /// The pre-engine JoyCaption loop, verbatim but for its draw, which is the shared decode
    /// sampler's (story sc-24439) — the reference the engine port's loop is held to.
    #[allow(clippy::too_many_arguments)]
    fn pre_engine_loop(
        model: &JoyCaptionModel,
        prompt_ids: &[i32],
        image_features: &Array,
        params: &SamplingParams,
        max_new_tokens: usize,
        seed: Option<u64>,
        stop_tokens: &[i32],
    ) -> (Vec<i32>, FinishReason) {
        use crate::primitives::sampler::{draw_token, SplitMix64};
        let expanded = expand_image_tokens(prompt_ids);
        let embeds = model.language.embed(&input_ids(&expanded)).unwrap();
        let feat_bf16 = image_features.as_dtype(Dtype::Bfloat16).unwrap();
        let spliced = splice_image_features(&embeds, &expanded, &feat_bf16).unwrap();
        let mut cache = model.language.new_cache();
        let mut rng = SplitMix64::new(seed.unwrap_or_else(crate::decode::stream::default_seed));
        let mut history = expanded.clone();
        let mut generated = Vec::new();
        let prompt_len = expanded.len() as i32;
        let mut logits = model
            .language
            .decode_logits_from_embeds(&spliced, &mut cache, 0)
            .unwrap();
        let mut finish = FinishReason::MaxTokens;
        for step in 0..max_new_tokens {
            let next = draw_token(&logits, &history, params, &mut rng, None).unwrap();
            if stop_tokens.contains(&next) {
                finish = FinishReason::StopToken;
                break;
            }
            generated.push(next);
            history.push(next);
            if step + 1 == max_new_tokens {
                break;
            }
            logits = model
                .language
                .decode_logits(&input_ids(&[next]), &mut cache, prompt_len + step as i32)
                .unwrap();
        }
        (generated, finish)
    }

    /// The engine port emits the pre-engine loop's tokens — greedy, penalized and seeded
    /// stochastic — and names its decode path.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_engine_decode_is_the_pre_engine_loop() {
        let model = tiny_model();
        let image = gray(8, 8);
        let features = model
            .image_features(&image.pixels, image.width as usize, image.height as usize)
            .unwrap();
        let prompt = [5, 6, IMAGE_TOKEN_ID, 7, 8];
        let greedy = SamplingParams::default();
        let penalized = SamplingParams {
            repetition_penalty: 1.3,
            repetition_context: 16,
            presence_penalty: 0.2,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
            ..greedy
        };
        let stochastic = SamplingParams {
            temperature: 0.8,
            top_p: 0.9,
            top_k: 6,
            ..greedy
        };
        for (name, params, sampler) in [
            ("greedy", greedy, "device"),
            ("penalized", penalized, "device"),
            ("stochastic", stochastic, "device"),
        ] {
            let (expected, finish) = pre_engine_loop(
                &model,
                &prompt,
                &features,
                &params,
                12,
                Some(9),
                STOP_TOKENS,
            );
            assert!(expected.len() > 1, "{name}: the fixture steps the decoder");
            let mut streamed = Vec::new();
            let gen = model
                .generate(
                    &prompt,
                    &features,
                    &params,
                    12,
                    Some(9),
                    STOP_TOKENS,
                    &CancelFlag::new(),
                    &mut |id, step| streamed.push((id, step)),
                )
                .unwrap();
            assert_eq!(gen.tokens, expected, "{name}");
            assert_eq!(gen.finish_reason, finish, "{name}");
            assert_eq!(
                streamed,
                expected.iter().copied().zip(0..).collect::<Vec<_>>(),
                "{name}: streamed ids and steps"
            );
            assert_eq!(gen.report.path, "step_model", "{name}");
            assert_eq!(gen.report.sampler, sampler, "{name}");
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED joycaption::tests::the_engine_decode_is_the_pre_engine_loop");
    }

    /// AC2 end to end: a JoyCaption generation carries `decode`, naming the token-at-a-time path,
    /// no proposer, the measured sampler, and the fallback an `auto` request resolves to on a
    /// captioner that advertises no proposer.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_provider_reports_its_decode_and_the_auto_fallback() {
        let mut provider = JoyCaptionProvider {
            descriptor: descriptor(),
            model: tiny_model(),
            tokenizer: word_tokenizer(50, &[("reserved_special_token_69", IMAGE_TOKEN_ID as u32)]),
            speculative_default: core_llm::defaults::MLX.speculative,
        };
        let request = |speculative| TextLlmRequest {
            messages: vec![core_llm::Message {
                role: core_llm::Role::User,
                content: vec![Content::Text("t3 t9 t4".into()), Content::Image(gray(8, 8))],
                thinking: None,
                tool_calls: Vec::new(),
            }],
            sampling: core_llm::Sampling::greedy(),
            max_new_tokens: 6,
            seed: Some(3),
            speculative,
            ..Default::default()
        };
        let out = provider
            .generate(&request(Some(core_llm::Speculative::Auto)), &mut |_| {})
            .unwrap();
        let report = out.decode.expect("a caption reports its decode path");
        assert_eq!(report.path, "step_model");
        assert_eq!(report.proposer, core_llm::ProposerKind::None);
        assert_eq!(report.draft_tokens, None);
        assert_eq!(report.sampler, "device");
        assert_eq!(
            report.verify_steps + 1,
            u64::from(out.usage.generated_tokens)
        );
        // The captioner's own reason, in the words Candle's twin reports (E2, E8) — never the
        // generic "no MTP head, no prompt lookup on this backend" (MLX runs prompt lookup).
        assert_eq!(
            report.fallbacks,
            core_llm::no_proposer_fallback(
                core_llm::Speculative::Auto,
                core_llm::CAPTIONER_NO_PROPOSER
            )
            .into_iter()
            .collect::<Vec<_>>()
        );
        assert!(report.fallbacks[0].contains("advertises no proposer"));
        assert_eq!(report.prefix_cache.path, "none");
        assert_eq!(
            report.prefix_cache.reason.as_deref(),
            Some(core_llm::CAPTIONER_NO_PREFIX_CACHE)
        );
        let off = provider.generate(&request(None), &mut |_| {}).unwrap();
        assert_eq!(off.text, out.text, "the fallback decodes plainly");
        assert!(off.decode.unwrap().fallbacks.is_empty());
        // E5: an unset option takes the provider's per-backend default, so a table `auto` decodes
        // plainly with the same named no-proposer fallback as an explicit `auto`.
        provider.speculative_default = core_llm::Speculative::Auto;
        let defaulted = provider.generate(&request(None), &mut |_| {}).unwrap();
        assert_eq!(
            defaulted.text, out.text,
            "the defaulted fallback decodes plainly"
        );
        assert_eq!(defaulted.decode.unwrap().fallbacks, report.fallbacks);
        provider.speculative_default = core_llm::Speculative::Off;
        // An explicit proposer it does not advertise is not refused: it decodes plainly, named.
        let lookup =
            core_llm::Speculative::proposer(core_llm::SpeculativeProposer::PromptLookup, 2);
        let explicit = provider
            .generate(&request(Some(lookup)), &mut |_| {})
            .unwrap();
        assert_eq!(
            explicit.text, out.text,
            "the explicit fallback decodes plainly"
        );
        assert_eq!(
            explicit.decode.unwrap().fallbacks,
            core_llm::no_proposer_fallback(lookup, core_llm::CAPTIONER_NO_PROPOSER)
                .into_iter()
                .collect::<Vec<_>>()
        );
        // Cancel from the first decoder layer after vision encoding, before any token event.
        let canceled = request(None);
        let cancel = canceled.cancel.clone();
        let mut events = Vec::new();
        let result = crate::layer_gate::with_layer_gate(
            move |_| {
                cancel.cancel();
                Ok(())
            },
            || provider.generate(&canceled, &mut |event| events.push(event)),
        );
        assert!(matches!(result, Err(CoreError::Canceled)));
        assert!(!events
            .iter()
            .any(|event| matches!(event, CoreEvent::Token { .. })));
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED joycaption::tests::the_provider_reports_its_decode_and_the_auto_fallback");
    }

    #[test]
    fn joycaption_and_starvector_loaders_reject_tensor_parallel_before_reading_weights() {
        for tp in [0usize, 2, 3] {
            let spec =
                LoadSpec::dense("/nonexistent/should-fail-before-io").with_tensor_parallel(tp);
            let err = JoyCaptionProvider::load(&spec)
                .err()
                .expect("joycaption must fail closed on unsupported tensor_parallel");
            assert!(
                matches!(err, CoreError::Unsupported(_)),
                "expected Unsupported for tp={tp}, got {err:?}"
            );
            let sv1 = crate::starvector_1b::StarVector1bProvider::load(&spec)
                .err()
                .expect("mlx-starvector-1b must fail closed on unsupported tensor_parallel");
            assert!(
                matches!(sv1, CoreError::Unsupported(_)),
                "expected Unsupported for tp={tp}, got {sv1:?}"
            );
            let sv8 = crate::starvector_8b::StarVector8bProvider::load(&spec)
                .err()
                .expect("mlx-starvector-8b must fail closed on unsupported tensor_parallel");
            assert!(
                matches!(sv8, CoreError::Unsupported(_)),
                "expected Unsupported for tp={tp}, got {sv8:?}"
            );
        }
    }
}
