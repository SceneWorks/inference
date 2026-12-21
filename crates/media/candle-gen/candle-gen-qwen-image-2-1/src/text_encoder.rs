//! Qwen3-VL text conditioning for Qwen-Image 2.1 — the port of
//! `QwenImage21Pipeline._get_qwen_prompt_embeds`, backed by the shared [`candle_llm::CausalLm`]
//! decoder and [`candle_llm::TapPolicy`] (`TapLayers::Final`, `FinalNormPolicy::None`,
//! `drop_prefix`, interleaved M-RoPE + DeepStack via `encode_taps_from_embeds`).
//!
//! Activations run at the dtype the tower's `VarBuilder` was built at — the backend's
//! [`crate::loader::compute_dtype`]: the checkpoint's own bf16 on CUDA/Metal, exactly as upstream
//! runs the encoder, and f32 on the CPU parity lane (sc-24114).

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::{CandleError as Error, Result};
use candle_llm::models::deepstack::{mrope_positions_mm, splice_vision_features};
use candle_llm::models::Qwen35VisionModel;
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{
    Architecture, CausalLm, DeepStackFeatures, EncoderLoadOptions, FinalNormPolicy, ModelConfig,
    TapCombine, TapLayers, TapMaskMode, TapPolicy, TapPositions,
};
use gen_core_tokenizer::TextTokenizer;

use crate::config::{TextEncoderConfig, VisionConfig, SYSTEM_PROMPT};
use crate::quant::{guard_dense, GROUP_SIZE};
use crate::reference::PreparedReference;

/// The system-role prefix of the T2I template — exactly what upstream tokenizes to derive
/// `_drop_idx`.
pub fn system_prefix() -> String {
    format!("<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n")
}

/// The full raw T2I template for `prompt` (`QwenImage21Pipeline.prompt_template_t2i`). An empty
/// prompt is rendered as a single space, as upstream does ("Qwen has no bos token").
pub fn prompt_template(prompt: &str) -> String {
    let prompt = if prompt.is_empty() { " " } else { prompt };
    format!(
        "{}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n",
        system_prefix()
    )
}

/// The literal `<|image_pad|>` placeholder — one per reference in the rendered template, which
/// the processor then expands to one token per merged vision patch.
pub const IMAGE_PAD_TOKEN: &str = "<|image_pad|>";

/// The full raw **image-conditioned** template for `prompt` and `count` references
/// (`QwenImage21Pipeline.prompt_template_ti2i` with `_get_qwen_prompt_embeds`' multi-image
/// expansion). Note the single leading space before the second and later groups, which upstream's
/// `replace += f" <image{i}>…"` introduces and which changes the tokenization.
pub fn prompt_template_ti2i(prompt: &str, count: usize) -> String {
    let prompt = if prompt.is_empty() { " " } else { prompt };
    let mut groups = String::new();
    for i in 1..=count {
        if i > 1 {
            groups.push(' ');
        }
        groups.push_str(&format!(
            "<image{i}><|vision_start|>{IMAGE_PAD_TOKEN}<|vision_end|>"
        ));
    }
    format!(
        "{}<|im_start|>user\n{groups}{prompt}<|im_end|>\n<|im_start|>assistant\n",
        system_prefix()
    )
}

/// The `<|image_pad|>` id for the loaded tokenizer — upstream's
/// `processor.tokenizer.encode("<|image_pad|>")[0]`, derived rather than read from
/// `config.json`'s `image_token_id` (the miniature parity snapshot's tokenizer maps the same
/// literal to a different id, and upstream trusts the tokenizer).
pub fn image_pad_token_id(tokenizer: &TextTokenizer) -> Result<i32> {
    let ids = tokenizer.encode_ids(IMAGE_PAD_TOKEN, false)?;
    match ids.first() {
        Some(&id) if ids.len() == 1 => Ok(id),
        _ => Err(Error::Msg(format!(
            "qwen_image_2_1: the tokenizer encodes `{IMAGE_PAD_TOKEN}` to {ids:?}, not a single \
             id; condition images cannot be placed in the prompt"
        ))),
    }
}

/// How many leading template tokens to drop from the hidden states: the tokenized system-role
/// prefix, derived from the loaded tokenizer so it tracks the snapshot rather than a constant.
pub fn system_prompt_drop_count(tokenizer: &TextTokenizer) -> Result<usize> {
    let ids = tokenizer.encode_ids(&system_prefix(), true)?;
    if ids.is_empty() {
        return Err(Error::Msg(
            "qwen_image_2_1: the tokenizer encodes the system prefix to nothing".into(),
        ));
    }
    Ok(ids.len())
}

fn collect_vb_projection(
    vb: &VarBuilder,
    rel_base: &str,
    full_base: &str,
    out: &mut HashMap<String, Tensor>,
    native: &mut HashMap<
        String,
        std::sync::Arc<dyn candle_gen::candle_nn::linear::NativeLinearWeight>,
    >,
) -> Result<()> {
    let w_rel = format!("{rel_base}.weight");
    let w_full = format!("{full_base}.weight");
    if let Some(op) = vb.native_linear_weight(&w_rel)? {
        native.insert(w_full, op);
        return Ok(());
    }
    if candle_gen::candle_layers::stored_ggml::stored_ggml_vb(vb, rel_base)?.is_some() {
        let host_vb = vb.clone().set_device(Device::Cpu);
        out.insert(w_full, host_vb.get_unchecked_dtype(&w_rel, DType::U8)?);
        return Ok(());
    }
    let scales_rel = format!("{rel_base}.scales");
    if vb.contains_tensor(&scales_rel) {
        let host_vb = vb.clone().set_device(Device::Cpu);
        out.insert(w_full, host_vb.get_unchecked_dtype(&w_rel, DType::U32)?);
        out.insert(
            format!("{full_base}.scales"),
            host_vb.get_unchecked_dtype(&scales_rel, DType::F32)?,
        );
        out.insert(
            format!("{full_base}.biases"),
            host_vb.get_unchecked_dtype(&format!("{rel_base}.biases"), DType::F32)?,
        );
        return Ok(());
    }
    out.insert(w_full, vb.get_unchecked(&w_rel)?);
    Ok(())
}

/// The Qwen3-VL language tower as Qwen-Image 2.1 conditions on it: token embedding → N pre-norm
/// decoder layers → the last layer's **un-normalised** hidden states, backed by
/// [`candle_llm::CausalLm`].
pub struct QwenImage21TextEncoder {
    lm: CausalLm,
    hidden_size: usize,
    device: Device,
    /// The dtype the weights were materialized at and the activations run at
    /// ([`crate::loader::compute_dtype`] on the production path).
    dtype: DType,
    /// Interleaved M-RoPE section widths for the image-conditioned path.
    mrope_section: [usize; 3],
    /// The ViT tower + its host processor geometry. `None` on a snapshot that ships no
    /// `vision_config` / `model.visual.*`, which makes the reference route a typed refusal
    /// instead of a wrong render.
    vision: Option<(Qwen35VisionModel, VisionConfig)>,
}

/// The conditioning one prompt produces: the hidden states the DiT's `txt_in` consumes, and —
/// for the image-conditioned path — which of those positions are condition-image slots.
pub struct TextConditioning {
    /// `[1, L, hidden]` at the tower's compute dtype, system prefix already dropped.
    pub hidden: Tensor,
    /// `L` flags, `true` at `<|image_pad|>` positions (all `false` for text-to-image). Each flag
    /// stands for a 2×2 group of condition latents in the joint sequence.
    pub image_pad_mask: Vec<bool>,
}

impl TextConditioning {
    /// Rows the DiT's `txt_in` actually consumes — everything that is not a condition-image slot.
    pub fn text_len(&self) -> usize {
        self.image_pad_mask.iter().filter(|m| !**m).count()
    }
}

impl QwenImage21TextEncoder {
    /// Build from a Qwen3-VL checkpoint. `prefix` is the language-tower prefix —
    /// `model.language_model` for the released `Qwen3VLForConditionalGeneration` layout.
    pub fn new(cfg: &TextEncoderConfig, vb: VarBuilder, prefix: &str) -> Result<Self> {
        let tower = prefix
            .split('.')
            .filter(|part| !part.is_empty())
            .fold(vb.clone(), |vb, part| vb.pp(part));
        // The token embedding and final norm stay dense in every installable tier (`crate::quant`).
        guard_dense(&tower, "embed_tokens")?;
        guard_dense(&tower, "norm")?;

        let root_prefix = if prefix.is_empty() {
            "model.language_model"
        } else {
            prefix
        };
        let mut tensors = HashMap::new();
        let mut native = HashMap::new();
        tensors.insert(
            format!("{root_prefix}.embed_tokens.weight"),
            tower.get((cfg.vocab_size, cfg.hidden_size), "embed_tokens.weight")?,
        );
        let mut any_packed_q4 = false;
        let mut any_packed_q8 = false;
        for i in 0..cfg.num_hidden_layers {
            let lr = format!("layers.{i}");
            let lf = format!("{root_prefix}.layers.{i}");
            let layer_vb = tower.pp(&lr);
            let attn_vb = layer_vb.pp("self_attn");
            // The per-head RMSNorms are the leaves that stay dense in every tier.
            guard_dense(&attn_vb, "q_norm")?;
            guard_dense(&attn_vb, "k_norm")?;
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                tensors.insert(format!("{lf}.{norm}"), layer_vb.get_unchecked(norm)?);
            }
            for (proj, in_dim) in [
                ("self_attn.q_proj", cfg.hidden_size),
                ("self_attn.k_proj", cfg.hidden_size),
                ("self_attn.v_proj", cfg.hidden_size),
                ("self_attn.o_proj", cfg.num_attention_heads * cfg.head_dim),
                ("mlp.gate_proj", cfg.hidden_size),
                ("mlp.up_proj", cfg.hidden_size),
                ("mlp.down_proj", cfg.intermediate_size),
            ] {
                collect_vb_projection(
                    &layer_vb,
                    proj,
                    &format!("{lf}.{proj}"),
                    &mut tensors,
                    &mut native,
                )?;
                if let Some(scales) = tensors.get(&format!("{lf}.{proj}.scales")) {
                    let w = &tensors[&format!("{lf}.{proj}.weight")];
                    let packed_cols = w.dim(1)?;
                    if packed_cols * 8 == in_dim {
                        any_packed_q4 = true;
                    } else if packed_cols * 4 == in_dim {
                        any_packed_q8 = true;
                    }
                    let _ = scales;
                }
            }
        }
        let quantization = if any_packed_q4 {
            candle_llm::primitives::projection::QuantSpec::from_bits_and_group_size(4, GROUP_SIZE)
        } else if any_packed_q8 {
            candle_llm::primitives::projection::QuantSpec::from_bits_and_group_size(8, GROUP_SIZE)
        } else {
            None
        };
        let model_cfg = ModelConfig {
            hidden_size: cfg.hidden_size as i32,
            intermediate_size: cfg.intermediate_size as i32,
            num_layers: cfg.num_hidden_layers,
            num_heads: cfg.num_attention_heads as i32,
            num_kv_heads: cfg.num_key_value_heads as i32,
            head_dim: cfg.head_dim as i32,
            vocab_size: cfg.vocab_size as i32,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen3Vl,
            max_position_embeddings: 0,
            quantization,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: Some([
                cfg.mrope_section[0] as i32,
                cfg.mrope_section[1] as i32,
                cfg.mrope_section[2] as i32,
            ]),
            uniform_sliding: None,
            gemma4: None,
            stored_overrides: Default::default(),
        };
        let policy = TapPolicy::new(TapLayers::Final)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Single)
            .with_mask_mode(TapMaskMode::Causal);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_hidden_layers)
            .map_err(|e| Error::Msg(format!("qwen_image_2_1 te: {e}")))?
            .with_weight_prefix(root_prefix)
            .with_prefer_dequant_forward(true);
        let dtype = vb.dtype();
        let weights = LlmWeights::from_map_with_native(tensors, native, vb.device().clone());
        let lm = CausalLm::from_weights_on_device_with_options(
            &weights,
            root_prefix,
            model_cfg,
            None,
            dtype,
            vb.device(),
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self {
            lm,
            hidden_size: cfg.hidden_size,
            device: vb.device().clone(),
            dtype,
            mrope_section: cfg.mrope_section,
            vision: None,
        })
    }

    /// The dtype the tower's weights were materialized at and its activations run at.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Attach the Qwen3-VL **vision** tower this snapshot ships (`model.visual.*`), which the
    /// reference route needs. Without it [`Self::encode_conditioning`] refuses any request that
    /// carries condition images.
    pub fn with_vision(mut self, tower: Qwen35VisionModel, cfg: VisionConfig) -> Self {
        self.vision = Some((tower, cfg));
        self
    }

    /// `true` when the loaded snapshot carried a vision tower.
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// The vision geometry, for callers that need the snapshot's `output_resolution` / processor
    /// before preparing references.
    pub fn vision_config(&self) -> Option<&VisionConfig> {
        self.vision.as_ref().map(|(_, cfg)| cfg)
    }

    pub fn hidden_size(&self) -> usize {
        self.hidden_size
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `input_ids` `[1, L]` (u32) → the last decoder layer's hidden states `[1, L, hidden]` at
    /// [`Self::dtype`], **before** the final norm.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.forward_traced(input_ids, false).map(|(h, _)| h)
    }

    /// [`Self::forward`] that also returns the embedding output and every layer's output
    /// (`embed`, `layer_{i}`) when `trace` is set — the localisation seam the parity tests read.
    pub fn forward_traced(
        &self,
        input_ids: &Tensor,
        trace: bool,
    ) -> Result<(Tensor, Vec<(String, Tensor)>)> {
        if !trace {
            let policy = TapPolicy::new(TapLayers::Final)
                .with_final_norm(FinalNormPolicy::None)
                .with_combine(TapCombine::Single)
                .with_mask_mode(TapMaskMode::Causal);
            let hidden = self
                .lm
                .encode_taps(input_ids, AttnMask::Causal, &policy)
                .map_err(from_llm)?
                .into_single()
                .map_err(from_llm)?;
            return Ok((hidden, Vec::new()));
        }
        let policy = TapPolicy::new(TapLayers::All)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::List)
            .with_mask_mode(TapMaskMode::Causal);
        let states = self
            .lm
            .encode_taps(input_ids, AttnMask::Causal, &policy)
            .map_err(from_llm)?
            .into_list()
            .map_err(from_llm)?;
        let last = states
            .last()
            .ok_or_else(|| Error::Msg("qwen_image_2_1 te: empty hidden states".into()))?
            .clone();
        let mut stages = Vec::with_capacity(states.len());
        for (idx, state) in states.into_iter().enumerate() {
            let label = if idx == 0 {
                "embed".to_string()
            } else {
                format!("layer_{}", idx - 1)
            };
            stages.push((label, state));
        }
        Ok((last, stages))
    }

    /// Prompt → conditioning `[1, L − drop, hidden]` at [`Self::dtype`]: render the template,
    /// tokenize, run the tower, drop the `drop` system-prefix tokens.
    pub fn encode_prompt(
        &self,
        tokenizer: &TextTokenizer,
        prompt: &str,
        drop: usize,
    ) -> Result<Tensor> {
        let tokens = tokenizer.tokenize_preformatted(&prompt_template(prompt))?;
        if tokens.ids.len() <= drop {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: prompt tokenized to {} tokens, not more than the {drop} template tokens to drop",
                tokens.ids.len()
            )));
        }
        let ids = input_ids(&tokens.ids, &self.device)?;
        let policy = TapPolicy::new(TapLayers::Final)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Single)
            .with_mask_mode(TapMaskMode::Causal)
            .with_drop_prefix(drop);
        Ok(self
            .lm
            .encode_taps(&ids, AttnMask::Causal, &policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)?
            .contiguous()?)
    }

    /// Prompt (+ ordered condition images) → [`TextConditioning`].
    ///
    /// With `references` empty this is [`Self::encode_prompt`] with an all-`false` mask — the
    /// text-to-image path, unchanged. With references it renders [`prompt_template_ti2i`],
    /// expands each `<|image_pad|>` placeholder to that reference's merged-patch count, runs the
    /// ViT tower, splices its merged rows into the image positions, switches the decoder onto
    /// interleaved M-RoPE and fuses the DeepStack taps — the port of `_get_qwen_prompt_embeds`'
    /// `image is not None` branch.
    pub fn encode_conditioning(
        &self,
        tokenizer: &TextTokenizer,
        prompt: &str,
        drop: usize,
        references: &[PreparedReference],
    ) -> Result<TextConditioning> {
        if references.is_empty() {
            let hidden = self.encode_prompt(tokenizer, prompt, drop)?;
            let len = hidden.dim(1)?;
            return Ok(TextConditioning {
                hidden,
                image_pad_mask: vec![false; len],
            });
        }
        let (tower, vision_cfg) = self.vision.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "qwen_image_2_1: this snapshot ships no Qwen3-VL vision tower \
                 (`text_encoder/config.json` has no `vision_config`, or `model.visual.*` is \
                 missing), so reference images cannot be conditioned on. Reference conditioning \
                 needs the tower: upstream encodes every condition image as vision context for the \
                 text encoder as well as VAE latents for the DiT."
                    .to_string(),
            )
        })?;
        let merge = vision_cfg.processor.merge_size.max(1) as i32;
        let image_token = image_pad_token_id(tokenizer)?;

        // 1. Render + tokenize the image-conditioned template, then expand each single
        //    `<|image_pad|>` placeholder into one token per merged vision patch — what
        //    `Qwen3VLProcessor` does when it is handed `pixel_values`.
        let text = prompt_template_ti2i(prompt, references.len());
        let tokens = tokenizer.tokenize_preformatted(&text)?;
        let placeholders = tokens.ids.iter().filter(|&&id| id == image_token).count();
        if placeholders != references.len() {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: the image-conditioned template tokenized to {placeholders} \
                 `{IMAGE_PAD_TOKEN}` placeholders for {} reference images; the snapshot's \
                 tokenizer does not render the upstream template",
                references.len()
            )));
        }
        let mut ids: Vec<i32> = Vec::with_capacity(tokens.ids.len());
        let mut reference_cursor = 0usize;
        for &id in &tokens.ids {
            if id == image_token {
                let slots = references[reference_cursor].vision_slots();
                ids.extend(std::iter::repeat_n(id, slots));
                reference_cursor += 1;
            } else {
                ids.push(id);
            }
        }
        if ids.len() <= drop {
            return Err(Error::Msg(format!(
                "qwen_image_2_1: the image-conditioned prompt tokenized to {} tokens, not more \
                 than the {drop} template tokens to drop",
                ids.len()
            )));
        }

        // 2. The ViT tower, per reference in order; merged rows and DeepStack taps concatenate in
        //    the same order the placeholders appear.
        let mut merged: Vec<Tensor> = Vec::with_capacity(references.len());
        let mut taps: Vec<Vec<Tensor>> = Vec::new();
        let mut grids: Vec<[i32; 3]> = Vec::with_capacity(references.len());
        for reference in references {
            let out = tower
                .forward_with_deepstack(&reference.pixel_values, &[reference.grid_thw])
                .map_err(from_llm)?;
            if taps.is_empty() {
                taps = vec![Vec::with_capacity(references.len()); out.deepstack_features.len()];
            } else if taps.len() != out.deepstack_features.len() {
                return Err(Error::Msg(
                    "qwen_image_2_1: the vision tower returned a different number of DeepStack \
                     taps for two references"
                        .into(),
                ));
            }
            // The tower ran at its own (loader-cast) dtype; both halves of the one encoder
            // run at the language tower's compute dtype from here on.
            for (slot, feature) in taps.iter_mut().zip(out.deepstack_features) {
                slot.push(feature.to_dtype(self.dtype)?);
            }
            merged.push(out.pooler_output.to_dtype(self.dtype)?);
            grids.push(reference.grid_thw);
        }
        let join = |parts: &[Tensor]| -> Result<Tensor> {
            let refs: Vec<&Tensor> = parts.iter().collect();
            Ok(Tensor::cat(&refs, 0)?)
        };
        let vision_features = join(&merged)?;
        let deepstack: Vec<Tensor> = taps
            .iter()
            .map(|parts| join(parts))
            .collect::<Result<Vec<_>>>()?;

        // 3. Embed, splice the vision rows in, build interleaved M-RoPE positions.
        let input_ids = input_ids(&ids, &self.device)?;
        let embeds = self.lm.embed(&input_ids).map_err(from_llm)?;
        let embeds = splice_vision_features(&embeds, &ids, &vision_features, &[image_token])
            .map_err(from_llm)?;
        let (t_row, h_row, w_row, _) =
            mrope_positions_mm(&ids, &grids, image_token, &[], i32::MIN, merge)
                .map_err(from_llm)?;

        // 4. Shared decoder layers with interleaved M-RoPE + DeepStack fusion + prefix drop.
        let visual_pos_mask: Vec<bool> = ids.iter().map(|&id| id == image_token).collect();
        let policy = TapPolicy::new(TapLayers::Final)
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Single)
            .with_mask_mode(TapMaskMode::Causal)
            .with_drop_prefix(drop);
        let hidden = self
            .lm
            .encode_taps_from_embeds(
                &embeds,
                TapPositions::MropeInterleaved {
                    positions: [&t_row, &h_row, &w_row],
                    sections: Some(self.mrope_section),
                },
                AttnMask::Causal,
                Some(DeepStackFeatures {
                    visual_pos_mask: &visual_pos_mask,
                    features: &deepstack,
                }),
                None,
                &policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)?
            .contiguous()?;

        Ok(TextConditioning {
            hidden,
            image_pad_mask: visual_pos_mask[drop..].to_vec(),
        })
    }
}

/// `candle-llm`'s error into this crate's.
fn from_llm(e: candle_llm::Error) -> Error {
    match e {
        candle_llm::Error::Candle(c) => Error::Candle(c),
        candle_llm::Error::Unsupported(m) => Error::Unsupported(m),
        candle_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("qwen_image_2_1 vision: {other}")),
    }
}

/// `[1, L]` u32 input ids on `device` from gen-core's host-side token vector.
pub fn input_ids(ids: &[i32], device: &Device) -> Result<Tensor> {
    let host: Vec<u32> = ids.iter().map(|&id| id.max(0) as u32).collect();
    let len = host.len();
    Ok(Tensor::from_vec(host, (1, len), device)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_nn::ops::softmax_last_dim;

    fn causal_mask(len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        let mask: Vec<f32> = (0..len)
            .flat_map(|i| (0..len).map(move |j| if j <= i { 0.0 } else { f32::NEG_INFINITY }))
            .collect();
        Ok(Tensor::from_vec(mask, (1, 1, len, len), device)?.to_dtype(dtype)?)
    }

    fn attend(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &Tensor,
        scale: f64,
        budget: usize,
    ) -> Result<Tensor> {
        Ok(candle_gen::sdpa_budgeted_bhsd(
            q,
            k,
            v,
            scale,
            Some(mask),
            softmax_last_dim,
            budget,
        )?)
    }

    #[test]
    fn template_matches_upstream_shape() {
        let t = prompt_template("a fox");
        assert_eq!(
            t,
            "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\na fox<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(prompt_template("").contains("user\n <|im_end|>"));
        assert!(t.starts_with(&system_prefix()));
    }

    /// The ten-reference contract at the production tower: the image-conditioned sequence is
    /// past the tokenizer cap the old single pass relied on, its scores tensor is past
    /// `i32::MAX`, and the shipped budget chunks it — while the capped text-to-image prompt stays
    /// a single pass (`block == len`), byte-identical to before.
    #[test]
    fn ten_reference_conditioning_overflows_i32_and_chunks() {
        use crate::config::{
            TextEncoderConfig, IMAGE_TOKENS_PER_SLOT, MAX_REFERENCE_IMAGES, OUTPUT_RESOLUTION,
            VAE_SCALE_FACTOR,
        };
        use candle_gen::attention::attention_budget_from_usize;

        let heads = TextEncoderConfig::production().num_attention_heads;
        let slots_per_reference =
            ((OUTPUT_RESOLUTION / VAE_SCALE_FACTOR) as usize).pow(2) / IMAGE_TOKENS_PER_SLOT;
        assert_eq!(slots_per_reference, 1024);
        // Image slots alone — the template's own tokens only add to it.
        let len = MAX_REFERENCE_IMAGES * slots_per_reference;
        assert!(len > crate::loader::MAX_PROMPT_TOKENS);
        let scores = (heads * len * len) as u64;
        assert!(scores > i32::MAX as u64, "{scores}");

        let plan = |len: usize| {
            attention_budget_from_usize(candle_gen::ATTN_SCORES_BUDGET)
                .query_block_rows((heads * len) as u64, len as u64) as usize
        };
        assert!(
            plan(len) < len,
            "ten references must chunk: block {}",
            plan(len)
        );
        assert!((heads * plan(len) * len) as u64 <= i32::MAX as u64);
        let capped = crate::loader::MAX_PROMPT_TOKENS;
        assert_eq!(
            plan(capped),
            capped,
            "the text-to-image cap stays a single pass"
        );
    }

    /// The guarded path at a forced budget agrees with the un-chunked pass on random tensors
    /// under the tower's own causal mask — the per-query `[1, 1, L, L]` mask must be narrowed
    /// with its query chunk. Tolerance, not equality: a different GEMM `M` changes the
    /// accumulation order.
    #[test]
    fn chunked_and_unchunked_text_attention_agree() {
        use candle_gen::attention::attention_budget_from_usize;

        let (heads, len, head_dim) = (4usize, 13usize, 8usize);
        let dev = Device::Cpu;
        let fill = |seed: usize| -> Tensor {
            let n = heads * len * head_dim;
            let v: Vec<f32> = (0..n)
                .map(|i| (((i * 37 + seed * 11) % 97) as f32 / 97.0) - 0.5)
                .collect();
            Tensor::from_vec(v, (1, heads, len, head_dim), &dev).unwrap()
        };
        let (q, k, v) = (fill(0), fill(1), fill(2));
        let mask = causal_mask(len, DType::F32, &dev).unwrap();
        let scale = 1.0 / (head_dim as f64).sqrt();

        let single = attend(&q, &k, &v, &mask, scale, usize::MAX).unwrap();
        // Budgets forcing one-row chunks and ragged three-row chunks (13 = 3·4 + 1).
        for rows in [1usize, 3] {
            let budget = heads * len * rows;
            assert_eq!(
                attention_budget_from_usize(budget)
                    .query_block_rows((heads * len) as u64, len as u64) as usize,
                rows
            );
            let chunked = attend(&q, &k, &v, &mask, scale, budget).unwrap();
            let diff = (&single - &chunked)
                .unwrap()
                .abs()
                .unwrap()
                .flatten_all()
                .unwrap()
                .max(0)
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(diff <= 1e-5, "rows {rows}: max |Δ| = {diff}");
        }
    }
}
