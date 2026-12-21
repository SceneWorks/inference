//! FLUX.2's decoder-LM text encoder, backed by the shared [`candle_llm::CausalLm`] decoder and
//! [`candle_llm::TapPolicy`] (`TapCombine::ConcatLastDim`, `FinalNormPolicy::None`), plus full
//! KV-cached decode for FLUX.2-dev caption upsampling.
//!
//! Two checkpoints share this path: klein's **Qwen3-8B** (`[9, 18, 27]` concat, per-head
//! q/k-norm, `model.*` keys) and dev's **Mistral3-24B** (`[10, 20, 30]` concat, no q/k-norm,
//! `language_model.model.*` keys, all 40 layers + `norm`/`lm_head` for caption upsampling).

use std::collections::HashMap;
use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, Error as CandleCoreError, Result, Tensor, D};
use candle_gen::candle_nn::linear::NativeLinearWeight;
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::Quant;
use candle_llm::core_llm::ComputePrecision;
use candle_llm::decode::{
    generate_speculative_with, FinishReason, GenerationConfig, LogitsScope, NoProposer,
    SpeculativePrompt, StepModel, StepOutput, StepRequest,
};
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::projection::QuantSpec;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::primitives::{
    tensor_bytes, CacheMemory, ContiguousKvCache, DecodeCache, KvCache, SamplingParams,
};
use candle_llm::{
    Architecture, CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine,
    TapMaskMode, TapPolicy,
};

use crate::config::Flux2Config;

fn from_llm(e: candle_llm::Error) -> CandleCoreError {
    match e {
        candle_llm::Error::Candle(c) => c,
        other => CandleCoreError::Msg(format!("flux2 te: {other}")),
    }
}

fn collect_vb_weight_shaped(
    vb: &VarBuilder,
    rel_base: &str,
    full_base: &str,
    shape: (usize, usize),
    allow_native: bool,
    out: &mut HashMap<String, Tensor>,
    native: &mut HashMap<String, Arc<dyn NativeLinearWeight>>,
) -> Result<()> {
    let w_rel = format!("{rel_base}.weight");
    let w_full = format!("{full_base}.weight");
    if allow_native {
        if let Some(op) = vb.native_linear_weight_with_shape(&w_rel, Some(shape))? {
            native.insert(w_full, op);
            return Ok(());
        }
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
    out.insert(w_full, vb.get(shape, &w_rel)?);
    Ok(())
}

#[derive(Clone, Copy, Debug)]
pub struct UpsampleSampling {
    pub temperature: f32,
    pub max_new_tokens: usize,
    pub seed: u64,
}

/// The FLUX.2 decoder-LM prompt-embeds encoder (and dev Mistral3 caption upsampler), backed by
/// [`candle_llm::CausalLm`].
pub struct Flux2PromptEncoder {
    lm: CausalLm,
    policy: TapPolicy,
    max_seq: usize,
}

impl Flux2PromptEncoder {
    /// Build under `cfg.te_prefix` (klein Qwen3: `model`; dev Mistral: `language_model.model`).
    /// Klein constructs only the first `max(out_layers)` blocks and no generation head. Dev
    /// retains that exact prompt-embedding path while also loading all 40 blocks plus
    /// `norm`/`lm_head` for native autoregressive caption upsampling.
    pub fn new(cfg: &Flux2Config, vb: VarBuilder) -> Result<Self> {
        let policy = TapPolicy::hidden_states(cfg.te_out_layers.to_vec())
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::ConcatLastDim)
            .with_mask_mode(TapMaskMode::CausalWithPadding);
        let options = if cfg.te_qk_norm {
            EncoderLoadOptions::for_tap_policy(&policy, cfg.te_n_layers)
                .map_err(|e| CandleCoreError::Msg(format!("flux2 te: {e}")))?
        } else {
            EncoderLoadOptions::full()
        }
        .with_weight_prefix(cfg.te_prefix)
        .with_compute_precision(ComputePrecision::F32)
        .with_prefer_dequant_forward(true);
        let load_layers = options.max_layers.unwrap_or(cfg.te_n_layers);

        let model = vb.pp(cfg.te_prefix);
        let prefix = cfg.te_prefix;
        let join_p = |leaf: &str| {
            if prefix.is_empty() {
                leaf.to_string()
            } else {
                format!("{prefix}.{leaf}")
            }
        };
        let mut tensors = HashMap::new();
        let mut native = HashMap::new();
        collect_vb_weight_shaped(
            &model,
            "embed_tokens",
            &join_p("embed_tokens"),
            (cfg.te_vocab_size, cfg.te_hidden_size),
            false,
            &mut tensors,
            &mut native,
        )?;
        let (h, inter, nh, nkv, hd) = (
            cfg.te_hidden_size,
            cfg.te_intermediate_size,
            cfg.te_n_heads,
            cfg.te_n_kv_heads,
            cfg.te_head_dim,
        );
        for i in 0..load_layers {
            let lr = format!("layers.{i}");
            let lf = join_p(&lr);
            let lvb = model.pp(&lr);
            tensors.insert(
                format!("{lf}.input_layernorm.weight"),
                lvb.get(h, "input_layernorm.weight")?,
            );
            tensors.insert(
                format!("{lf}.post_attention_layernorm.weight"),
                lvb.get(h, "post_attention_layernorm.weight")?,
            );
            if cfg.te_qk_norm {
                tensors.insert(
                    format!("{lf}.self_attn.q_norm.weight"),
                    lvb.get(hd, "self_attn.q_norm.weight")?,
                );
                tensors.insert(
                    format!("{lf}.self_attn.k_norm.weight"),
                    lvb.get(hd, "self_attn.k_norm.weight")?,
                );
            }
            for (proj, shape) in [
                ("self_attn.q_proj", (nh * hd, h)),
                ("self_attn.k_proj", (nkv * hd, h)),
                ("self_attn.v_proj", (nkv * hd, h)),
                ("self_attn.o_proj", (h, nh * hd)),
                ("mlp.gate_proj", (inter, h)),
                ("mlp.up_proj", (inter, h)),
                ("mlp.down_proj", (h, inter)),
            ] {
                collect_vb_weight_shaped(
                    &lvb,
                    proj,
                    &format!("{lf}.{proj}"),
                    shape,
                    true,
                    &mut tensors,
                    &mut native,
                )?;
            }
        }
        if !cfg.te_qk_norm {
            tensors.insert(join_p("norm.weight"), model.get(h, "norm.weight")?);
            collect_vb_weight_shaped(
                &vb.pp("language_model"),
                "lm_head",
                "language_model.lm_head",
                (cfg.te_vocab_size, h),
                true,
                &mut tensors,
                &mut native,
            )?;
        }

        let architecture = if cfg.te_qk_norm {
            Architecture::Qwen3
        } else {
            Architecture::Llama
        };
        let model_cfg = ModelConfig {
            hidden_size: h as i32,
            intermediate_size: inter as i32,
            num_layers: cfg.te_n_layers,
            num_heads: nh as i32,
            num_kv_heads: nkv as i32,
            head_dim: hd as i32,
            vocab_size: cfg.te_vocab_size as i32,
            rms_norm_eps: cfg.te_rms_norm_eps as f32,
            rope_theta: cfg.te_rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: None,
            uniform_sliding: None,
            gemma4: None,
            stored_overrides: Default::default(),
        };
        let weights = LlmWeights::from_map_with_native(tensors, native, vb.device().clone());
        let lm = CausalLm::from_weights_on_device_with_options(
            &weights,
            prefix,
            model_cfg,
            None,
            vb.dtype(),
            vb.device(),
            &options,
        )
        .map_err(from_llm)?;
        let max_seq = (cfg.max_sequence_length
            + 2 * candle_gen::gen_core::generator::MAX_ENHANCE_TOKENS as usize)
            .max(1);
        Ok(Self {
            lm,
            policy,
            max_seq,
        })
    }

    /// Fold every projection to `Q4_0`/`Q8_0` **onto `device`** and carry the token embedding,
    /// norms, and optional `lm_head` there too (CPU-staged dev quant path, sc-7457).
    pub fn quantize(&mut self, quant: Quant, device: &Device) -> Result<()> {
        let bits = match quant {
            Quant::Q4 => 4,
            Quant::Q8 => 8,
            other => {
                return Err(candle_gen::candle_core::Error::Msg(format!(
                    "flux2 text encoder: runtime quantization {other:?} is not supported"
                )))
            }
        };
        let spec = QuantSpec::from_bits(bits).ok_or_else(|| {
            CandleCoreError::Msg(format!("flux2 te: unsupported quantization bits {bits}"))
        })?;
        self.lm.quantize_onto(spec, device).map_err(from_llm)
    }

    /// `input_ids` / `attention_mask`: `[B, S]` (ids u32, mask 1=real/0=pad). Returns `prompt_embeds`
    /// `[B, S, 3·hidden]` (f32): the selected hidden states concatenated on the feature axis.
    pub fn prompt_embeds(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        check_seq_len(s, self.max_seq)?;
        let mask = build_mask(attention_mask, b, s, input_ids.device())?;
        self.lm
            .encode_taps(input_ids, AttnMask::Additive(&mask), &self.policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    pub(crate) fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.lm.embed(input_ids).map_err(from_llm)
    }

    pub(crate) fn device(&self) -> &Device {
        self.lm.device()
    }

    fn decode_logits_from_embeds(
        &self,
        embeds: &Tensor,
        cache: &mut ContiguousKvCache,
        offset: usize,
    ) -> Result<Tensor> {
        if !self.lm.has_final_norm() || !self.lm.has_lm_head() {
            return Err(CandleCoreError::Msg(
                "flux2 caption-upsample: Mistral3 generation head is unavailable".to_owned(),
            ));
        }
        let (_, q_len, _) = embeds.dims3()?;
        check_seq_len(offset + q_len, self.max_seq)?;
        self.lm
            .decode_logits_from_embeds(embeds, cache, offset as i32)
            .map_err(from_llm)
    }

    /// Autoregressive caption-upsampling generation from already-built prompt embeds
    /// `[1, prompt_len, hidden]`.
    pub fn generate_from_embeds(
        &self,
        prompt_embeds: &Tensor,
        eos_token: i32,
        sampling: UpsampleSampling,
        cancel: &candle_gen::gen_core::CancelFlag,
    ) -> candle_gen::Result<Vec<i32>> {
        let (batch, prompt_len, _) = prompt_embeds.dims3()?;
        if batch != 1 {
            return Err(candle_gen::CandleError::Msg(format!(
                "flux2 caption-upsample: expected batch 1, got {batch}"
            )));
        }
        candle_gen::check_cancel(cancel)?;
        let mut cache = CaptionCache(self.lm.new_cache());
        let logits = self.decode_logits_from_embeds(prompt_embeds, &mut cache.0, 0)?;
        if sampling.max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        candle_gen::check_cancel(cancel)?;
        let generation = GenerationConfig {
            max_new_tokens: sampling.max_new_tokens,
            sampling: SamplingParams {
                temperature: sampling.temperature,
                top_p: 1.0,
                top_k: 0,
                repetition_penalty: 1.0,
                repetition_context: 0,
                presence_penalty: 0.0,
                presence_penalty_generated_only: false,
                presence_penalty_prompt_len: 0,
            },
            seed: Some(sampling.seed),
            stop_tokens: vec![eos_token],
        };
        let decode_cancel = candle_llm::decode::CancelFlag::new();
        let step = CaptionStep {
            encoder: self,
            vocab: logits.dim(D::Minus1)?,
            cancel,
            decode_cancel: &decode_cancel,
        };
        let history = vec![0; prompt_len];
        let run = generate_speculative_with(
            &step,
            &mut NoProposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: None,
                history: &history,
                position_delta: 0,
                warm_proposer: false,
            },
            &generation,
            0,
            &decode_cancel,
            &mut |_| {},
            None,
            None,
            None,
        )
        .map_err(from_llm_decode)?;
        if run.output.finish_reason == FinishReason::Cancelled {
            return Err(candle_gen::CandleError::Canceled);
        }
        Ok(run.output.tokens)
    }
}

struct CaptionCache(ContiguousKvCache);

impl DecodeCache for CaptionCache {
    fn len(&self) -> i32 {
        self.0.offset()
    }

    fn rollback_to(&mut self, n: i32) -> candle_llm::error::Result<()> {
        let len = self.len();
        if n < 0 || n > len {
            return Err(candle_llm::error::Error::Msg(format!(
                "flux2 caption cache: cannot roll back to {n} from {len} positions"
            )));
        }
        self.0.truncate(n)
    }

    fn reset(&mut self) {
        self.0.reset();
    }

    fn memory(&self) -> CacheMemory {
        let live_bytes = (0..self.0.num_layers())
            .filter_map(|layer| self.0.peek(layer))
            .fold(0usize, |acc, (k, v)| {
                acc.saturating_add(tensor_bytes(k))
                    .saturating_add(tensor_bytes(v))
            });
        CacheMemory {
            live_bytes,
            checkpoint_bytes: 0,
        }
    }
}

struct CaptionStep<'a> {
    encoder: &'a Flux2PromptEncoder,
    vocab: usize,
    cancel: &'a candle_gen::gen_core::CancelFlag,
    decode_cancel: &'a candle_llm::decode::CancelFlag,
}

impl StepModel for CaptionStep<'_> {
    type Cache = CaptionCache;

    fn new_cache(&self) -> CaptionCache {
        CaptionCache(self.encoder.lm.new_cache())
    }

    fn device(&self) -> &Device {
        self.encoder.device()
    }

    fn vocab_size(&self) -> usize {
        self.vocab
    }

    fn forward_step(
        &self,
        cache: &mut CaptionCache,
        request: StepRequest<'_>,
    ) -> candle_llm::error::Result<StepOutput> {
        let n = request.tokens.len()?;
        if request.want_hidden || (n != 1 && request.scope == LogitsScope::All) {
            return Err(candle_llm::error::Error::Msg(
                "the FLUX.2 caption tower steps one token and returns its logits only".into(),
            ));
        }
        let ids = request.tokens.ids(self.device())?;
        let embeds = self.encoder.embed(&ids)?;
        let offset = cache.0.offset() as usize;
        let logits = self
            .encoder
            .decode_logits_from_embeds(&embeds, &mut cache.0, offset)?;
        if self.cancel.is_cancelled() {
            self.decode_cancel.cancel();
        }
        let logits = match request.scope {
            LogitsScope::Last => logits,
            LogitsScope::All => logits.unsqueeze(1)?,
        };
        Ok(StepOutput {
            logits,
            hidden: None,
        })
    }
}

fn from_llm_decode(e: candle_llm::error::Error) -> candle_gen::CandleError {
    match e {
        candle_llm::error::Error::Canceled => candle_gen::CandleError::Canceled,
        candle_llm::error::Error::Candle(e) => candle_gen::CandleError::Candle(e),
        other => candle_gen::CandleError::Msg(format!("flux2 caption-upsample decode: {other}")),
    }
}

fn check_seq_len(seq: usize, max_seq: usize) -> Result<()> {
    if seq > max_seq {
        return Err(CandleCoreError::Msg(format!(
            "flux2 te: prompt has {seq} tokens, exceeds max_sequence_length={max_seq} \
             (the RoPE table is sized to this cap)"
        )));
    }
    Ok(())
}

/// Additive attention mask `[B, 1, S, S]` (f32): `0` where a query `i` may attend key `j` (causal
/// `j <= i` AND `j` not padding), `-inf` otherwise. Built host-side.
fn build_mask(attention_mask: &Tensor, b: usize, s: usize, device: &Device) -> Result<Tensor> {
    let am: Vec<i64> = attention_mask
        .to_dtype(DType::I64)?
        .flatten_all()?
        .to_vec1::<i64>()?;
    let mut data = vec![0f32; b * s * s];
    for bi in 0..b {
        for i in 0..s {
            for j in 0..s {
                let allowed = j <= i && am[bi * s + j] == 1;
                if !allowed {
                    data[(bi * s + i) * s + j] = f32::NEG_INFINITY;
                }
            }
        }
    }
    Tensor::from_vec(data, (b, 1, s, s), device)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::grounding::Rotary;

    fn tiny_dev_encoder() -> Result<Flux2PromptEncoder> {
        let mut cfg = crate::config::Flux2Config::dev();
        cfg.te_hidden_size = 8;
        cfg.te_intermediate_size = 16;
        cfg.te_n_layers = 2;
        cfg.te_n_heads = 2;
        cfg.te_n_kv_heads = 1;
        cfg.te_head_dim = 4;
        cfg.te_vocab_size = 16;
        cfg.te_out_layers = [0, 1, 2];
        cfg.max_sequence_length = 4;
        let vars = candle_gen::candle_nn::VarMap::new();
        let vb = VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu);
        Flux2PromptEncoder::new(&cfg, vb)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn cached_offset_decode_matches_one_shot_prefill() -> Result<()> {
        let encoder = tiny_dev_encoder()?;
        let embeds = Tensor::from_vec(
            (0..24).map(|value| value as f32 / 24.0).collect::<Vec<_>>(),
            (1, 3, 8),
            &Device::Cpu,
        )?;
        let mut one_shot = ContiguousKvCache::new(2);
        let expected = encoder.decode_logits_from_embeds(&embeds, &mut one_shot, 0)?;

        let mut incremental = ContiguousKvCache::new(2);
        let mut actual = None;
        for offset in 0..3 {
            let token = embeds.narrow(1, offset, 1)?;
            actual = Some(encoder.decode_logits_from_embeds(&token, &mut incremental, offset)?);
        }
        let expected = expected.flatten_all()?.to_vec1::<f32>()?;
        let actual = actual.unwrap().flatten_all()?.to_vec1::<f32>()?;
        let max_abs = expected
            .iter()
            .zip(actual)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0f32, f32::max);
        assert!(max_abs <= 1e-4, "cached decode drifted by {max_abs}");
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::cached_offset_decode_matches_one_shot_prefill");
        Ok(())
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn generation_is_seeded_bounded_and_pre_cancelable() -> Result<()> {
        let encoder = tiny_dev_encoder()?;
        let embeds = Tensor::zeros((1, 2, 8), DType::F32, &Device::Cpu)?;
        let sampling = UpsampleSampling {
            temperature: 0.15,
            max_new_tokens: 3,
            seed: 42,
        };
        let first = encoder
            .generate_from_embeds(&embeds, -1, sampling, &Default::default())
            .unwrap();
        let second = encoder
            .generate_from_embeds(&embeds, -1, sampling, &Default::default())
            .unwrap();
        assert_eq!(first, second);
        assert_eq!(first.len(), 3);

        let cancel = candle_gen::gen_core::CancelFlag::default();
        cancel.cancel();
        assert!(matches!(
            encoder.generate_from_embeds(&embeds, -1, sampling, &cancel),
            Err(candle_gen::CandleError::Canceled)
        ));
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::generation_is_seeded_bounded_and_pre_cancelable");
        Ok(())
    }

    fn reference_caption_tokens(
        encoder: &Flux2PromptEncoder,
        prompt_embeds: &Tensor,
        eos_token: i32,
        sampling: UpsampleSampling,
    ) -> Vec<i32> {
        use candle_llm::primitives::{sample, SplitMix64};
        let (_, prompt_len, _) = prompt_embeds.dims3().unwrap();
        let mut cache = encoder.lm.new_cache();
        let mut rng = SplitMix64::new(sampling.seed);
        let params = SamplingParams {
            temperature: sampling.temperature,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        };
        let mut logits = encoder
            .decode_logits_from_embeds(prompt_embeds, &mut cache, 0)
            .unwrap();
        let mut generated = Vec::new();
        for step in 0..sampling.max_new_tokens {
            let next = sample(&logits, &[], &params, &mut rng, None).unwrap();
            if next == eos_token {
                break;
            }
            generated.push(next);
            if step + 1 == sampling.max_new_tokens {
                break;
            }
            let ids = Tensor::from_vec(vec![next as u32], (1, 1), prompt_embeds.device()).unwrap();
            let embeds = encoder.embed(&ids).unwrap();
            logits = encoder
                .decode_logits_from_embeds(&embeds, &mut cache, prompt_len + step)
                .unwrap();
        }
        generated
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn caption_engine_decode_matches_the_pre_engine_loop() -> Result<()> {
        let mut cfg = crate::config::Flux2Config::dev();
        cfg.te_hidden_size = 8;
        cfg.te_intermediate_size = 16;
        cfg.te_n_layers = 2;
        cfg.te_n_heads = 2;
        cfg.te_n_kv_heads = 1;
        cfg.te_head_dim = 4;
        cfg.te_vocab_size = 16;
        cfg.te_out_layers = [0, 1, 2];
        cfg.max_sequence_length = 64;
        let vars = candle_gen::candle_nn::VarMap::new();
        let encoder = Flux2PromptEncoder::new(
            &cfg,
            VarBuilder::from_varmap(&vars, DType::F32, &Device::Cpu),
        )?;
        let embeds = Tensor::from_vec(
            (0..40)
                .map(|v| ((v as f32) * 0.37).sin())
                .collect::<Vec<_>>(),
            (1, 5, 8),
            &Device::Cpu,
        )?;
        let cancel = candle_gen::gen_core::CancelFlag::default();
        let (mut eos_ends, mut budget_ends) = (0, 0);
        for temperature in [0.0, 0.7, 1.0, 1.6] {
            for seed in 0..5u64 {
                let sampling = UpsampleSampling {
                    temperature,
                    max_new_tokens: 20,
                    seed,
                };
                let free = reference_caption_tokens(&encoder, &embeds, -1, sampling);
                for eos in [-1, free[2]] {
                    let want = reference_caption_tokens(&encoder, &embeds, eos, sampling);
                    let got = encoder
                        .generate_from_embeds(&embeds, eos, sampling, &cancel)
                        .unwrap();
                    assert_eq!(got, want, "t {temperature} seed {seed} eos {eos}");
                    if want.len() < sampling.max_new_tokens {
                        eos_ends += 1;
                    } else {
                        budget_ends += 1;
                    }
                }
            }
        }
        assert!(
            eos_ends > 0 && budget_ends > 0,
            "eos {eos_ends}, budget {budget_ends}"
        );
        let cancel = candle_gen::gen_core::CancelFlag::default();
        cancel.cancel();
        let decode = |max_new_tokens: usize| {
            let mut cache = CaptionCache(encoder.lm.new_cache());
            let logits = encoder
                .decode_logits_from_embeds(&embeds, &mut cache.0, 0)
                .unwrap();
            let decode_cancel = candle_llm::decode::CancelFlag::new();
            let step = CaptionStep {
                encoder: &encoder,
                vocab: 16,
                cancel: &cancel,
                decode_cancel: &decode_cancel,
            };
            let generation = GenerationConfig {
                max_new_tokens,
                sampling: SamplingParams::default(),
                seed: Some(0),
                stop_tokens: Vec::new(),
            };
            generate_speculative_with(
                &step,
                &mut NoProposer,
                SpeculativePrompt::Prefilled {
                    cache: &mut cache,
                    logits,
                    hidden: None,
                    history: &[0; 5],
                    position_delta: 0,
                    warm_proposer: false,
                },
                &generation,
                0,
                &decode_cancel,
                &mut |_| {},
                None,
                None,
                None,
            )
            .unwrap()
            .output
        };
        assert_eq!(decode(1).finish_reason, FinishReason::MaxTokens);
        let cancelled = decode(3);
        assert_eq!(cancelled.finish_reason, FinishReason::Cancelled);
        assert_eq!(cancelled.tokens.len(), 1);
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::caption_engine_decode_matches_the_pre_engine_loop");
        Ok(())
    }

    #[test]
    fn check_seq_len_rejects_over_cap_with_clear_message() {
        let err = check_seq_len(513, 512).unwrap_err().to_string();
        assert!(err.contains("513"), "names the actual length: {err}");
        assert!(
            err.contains("max_sequence_length=512"),
            "names the cap: {err}"
        );
        assert!(!err.contains("narrow"), "not an opaque tensor error: {err}");
    }

    #[test]
    fn check_seq_len_accepts_at_and_below_cap() {
        assert!(check_seq_len(512, 512).is_ok());
        assert!(check_seq_len(1, 512).is_ok());
        assert!(check_seq_len(0, 512).is_ok());
    }

    #[test]
    fn rotary_max_seq_reports_table_rows_and_narrows_within_cap() -> Result<()> {
        let dev = Device::Cpu;
        let cap = 8usize;
        let rot = Rotary::new(4, 1e4, cap, &dev)?;
        assert_eq!(rot.max_seq()?, cap);
        let q = Tensor::zeros((1, 2, cap - 1, 4), DType::F32, &dev)?;
        let (rq, _) = rot.apply(&q, &q)?;
        assert_eq!(rq.dims4()?, (1, 2, cap - 1, 4));
        assert!(check_seq_len(cap + 1, rot.max_seq()?).is_err());
        Ok(())
    }

    #[test]
    fn native_projections_construct_without_dense_coefficient_reads() -> Result<()> {
        use candle_gen::candle_core::Shape;
        use candle_gen::candle_nn::var_builder::SimpleBackend;
        use candle_gen::candle_nn::Init;

        #[derive(Clone)]
        struct RefusingDenseNative {
            dims: (usize, usize),
            device: Device,
        }

        impl NativeLinearWeight for RefusingDenseNative {
            fn forward(&self, _x: &Tensor, _bias: Option<&Tensor>) -> Result<Tensor> {
                unreachable!("constructor-only test never executes forward")
            }
            fn dense_weight(&self) -> Result<Tensor> {
                panic!("native projection must not materialize dense_weight during construction");
            }
            fn compute_dtype(&self) -> DType {
                DType::F32
            }
            fn format_id(&self) -> &'static str {
                "fp8-e4m3-scalar-v1"
            }
            fn resident_bytes(&self) -> u64 {
                (self.dims.0 * self.dims.1) as u64
            }
            fn dims(&self) -> (usize, usize) {
                self.dims
            }
            fn device(&self) -> &Device {
                &self.device
            }
        }

        struct NativeOnlyBackend {
            dense: HashMap<String, Tensor>,
            native: HashMap<String, Arc<RefusingDenseNative>>,
        }

        impl SimpleBackend for NativeOnlyBackend {
            fn get(
                &self,
                _s: Shape,
                name: &str,
                _h: Init,
                dtype: DType,
                dev: &Device,
            ) -> Result<Tensor> {
                self.get_unchecked(name, dtype, dev)
            }
            fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
                assert!(
                    !self.native.contains_key(name),
                    "native projection `{name}` bypassed native_linear_weight_with_shape via dense read"
                );
                let t = self
                    .dense
                    .get(name)
                    .ok_or_else(|| CandleCoreError::Msg(format!("missing {name}")))?;
                t.to_dtype(dtype)?.to_device(dev)
            }
            fn native_linear_weight(
                &self,
                name: &str,
                shape: Option<(usize, usize)>,
                _dtype: DType,
                _dev: &Device,
            ) -> Result<Option<Arc<dyn NativeLinearWeight>>> {
                Ok(self.native.get(name).map(|n| {
                    if let Some(expected) = shape {
                        assert_eq!(n.dims, expected, "shape mismatch for `{name}`");
                    }
                    Arc::clone(n) as Arc<dyn NativeLinearWeight>
                }))
            }
            fn contains_tensor(&self, name: &str) -> bool {
                self.dense.contains_key(name) || self.native.contains_key(name)
            }
        }

        for (mut cfg, is_dev) in [
            (crate::config::Flux2Config::klein_9b(), false),
            (crate::config::Flux2Config::dev(), true),
        ] {
            cfg.te_hidden_size = 8;
            cfg.te_intermediate_size = 16;
            cfg.te_n_layers = 2;
            cfg.te_n_heads = 2;
            cfg.te_n_kv_heads = 1;
            cfg.te_head_dim = 4;
            cfg.te_vocab_size = 16;
            cfg.te_out_layers = [0, 1, 2];
            let pfx = cfg.te_prefix;
            let (h, inter, nh, nkv, hd) = (
                cfg.te_hidden_size,
                cfg.te_intermediate_size,
                cfg.te_n_heads,
                cfg.te_n_kv_heads,
                cfg.te_head_dim,
            );
            let mut dense = HashMap::new();
            let mut native = HashMap::new();
            dense.insert(
                format!("{pfx}.embed_tokens.weight"),
                Tensor::zeros((cfg.te_vocab_size, h), DType::F32, &Device::Cpu)?,
            );
            for i in 0..cfg.te_n_layers {
                let lp = format!("{pfx}.layers.{i}");
                dense.insert(
                    format!("{lp}.input_layernorm.weight"),
                    Tensor::ones(h, DType::F32, &Device::Cpu)?,
                );
                dense.insert(
                    format!("{lp}.post_attention_layernorm.weight"),
                    Tensor::ones(h, DType::F32, &Device::Cpu)?,
                );
                if cfg.te_qk_norm {
                    dense.insert(
                        format!("{lp}.self_attn.q_norm.weight"),
                        Tensor::ones(hd, DType::F32, &Device::Cpu)?,
                    );
                    dense.insert(
                        format!("{lp}.self_attn.k_norm.weight"),
                        Tensor::ones(hd, DType::F32, &Device::Cpu)?,
                    );
                }
                for (proj, dims) in [
                    ("self_attn.q_proj", (nh * hd, h)),
                    ("self_attn.k_proj", (nkv * hd, h)),
                    ("self_attn.v_proj", (nkv * hd, h)),
                    ("self_attn.o_proj", (h, nh * hd)),
                    ("mlp.gate_proj", (inter, h)),
                    ("mlp.up_proj", (inter, h)),
                    ("mlp.down_proj", (h, inter)),
                ] {
                    native.insert(
                        format!("{lp}.{proj}.weight"),
                        Arc::new(RefusingDenseNative {
                            dims,
                            device: Device::Cpu,
                        }),
                    );
                }
            }
            if is_dev {
                dense.insert(
                    format!("{pfx}.norm.weight"),
                    Tensor::ones(h, DType::F32, &Device::Cpu)?,
                );
                native.insert(
                    "language_model.lm_head.weight".into(),
                    Arc::new(RefusingDenseNative {
                        dims: (cfg.te_vocab_size, h),
                        device: Device::Cpu,
                    }),
                );
            }
            let expected_native = native.len() as u64;
            let vb = VarBuilder::from_backend(
                Box::new(NativeOnlyBackend { dense, native }),
                DType::F32,
                Device::Cpu,
            );
            let encoder = Flux2PromptEncoder::new(&cfg, vb)?;
            let census = encoder.lm.weight_census();
            assert_eq!(census.projections.fp8_e4m3.count, expected_native);
            assert_eq!(census.projections.dense.count, 0);
        }
        Ok(())
    }

    #[test]
    fn mlx_affine_packed_encoder_repacks_onto_target_device() -> Result<()> {
        let dev = Device::Cpu;
        for (mut cfg, is_dev) in [
            (crate::config::Flux2Config::klein_9b(), false),
            (crate::config::Flux2Config::dev(), true),
        ] {
            // MLX group size 64 requires in_dim divisible by 64.
            cfg.te_hidden_size = 64;
            cfg.te_intermediate_size = 64;
            cfg.te_n_layers = 1;
            cfg.te_n_heads = 2;
            cfg.te_n_kv_heads = 2;
            cfg.te_head_dim = 32;
            cfg.te_vocab_size = 16;
            cfg.te_out_layers = [0, 1, 1];
            let pfx = cfg.te_prefix;
            let (h, inter, nh, nkv, hd) = (
                cfg.te_hidden_size,
                cfg.te_intermediate_size,
                cfg.te_n_heads,
                cfg.te_n_kv_heads,
                cfg.te_head_dim,
            );
            let mut tensors = HashMap::new();
            let insert_mlx_q4 = |map: &mut HashMap<String, Tensor>,
                                 base: &str,
                                 out_dim: usize,
                                 in_dim: usize|
             -> Result<()> {
                // 4-bit group-64: 8 nibbles per U32 -> in_dim / 8 cols, in_dim / 64 scale cols.
                map.insert(
                    format!("{base}.weight"),
                    Tensor::zeros((out_dim, in_dim / 8), DType::U32, &Device::Cpu)?,
                );
                map.insert(
                    format!("{base}.scales"),
                    Tensor::ones((out_dim, in_dim / 64), DType::F32, &Device::Cpu)?,
                );
                map.insert(
                    format!("{base}.biases"),
                    Tensor::zeros((out_dim, in_dim / 64), DType::F32, &Device::Cpu)?,
                );
                Ok(())
            };
            tensors.insert(
                format!("{pfx}.embed_tokens.weight"),
                Tensor::zeros((cfg.te_vocab_size, h), DType::F32, &dev)?,
            );
            let lp = format!("{pfx}.layers.0");
            tensors.insert(
                format!("{lp}.input_layernorm.weight"),
                Tensor::ones(h, DType::F32, &dev)?,
            );
            tensors.insert(
                format!("{lp}.post_attention_layernorm.weight"),
                Tensor::ones(h, DType::F32, &dev)?,
            );
            if cfg.te_qk_norm {
                tensors.insert(
                    format!("{lp}.self_attn.q_norm.weight"),
                    Tensor::ones(hd, DType::F32, &dev)?,
                );
                tensors.insert(
                    format!("{lp}.self_attn.k_norm.weight"),
                    Tensor::ones(hd, DType::F32, &dev)?,
                );
            }
            for (proj, (out_dim, in_dim)) in [
                ("self_attn.q_proj", (nh * hd, h)),
                ("self_attn.k_proj", (nkv * hd, h)),
                ("self_attn.v_proj", (nkv * hd, h)),
                ("self_attn.o_proj", (h, nh * hd)),
                ("mlp.gate_proj", (inter, h)),
                ("mlp.up_proj", (inter, h)),
                ("mlp.down_proj", (h, inter)),
            ] {
                insert_mlx_q4(&mut tensors, &format!("{lp}.{proj}"), out_dim, in_dim)?;
            }
            if is_dev {
                tensors.insert(
                    format!("{pfx}.norm.weight"),
                    Tensor::ones(h, DType::F32, &dev)?,
                );
                insert_mlx_q4(&mut tensors, "language_model.lm_head", cfg.te_vocab_size, h)?;
            }
            let expected_ggml = if is_dev { 8 } else { 7 };
            let vb = VarBuilder::from_tensors(tensors, DType::F32, &dev);
            let encoder = Flux2PromptEncoder::new(&cfg, vb)?;
            let census = encoder.lm.weight_census();
            assert_eq!(census.projections.ggml.count, expected_ggml);
            assert_eq!(census.projections.dense.count, 0);
            let proj_devices = encoder.lm.projection_devices();
            assert_eq!(proj_devices.len(), expected_ggml as usize);
            assert!(
                proj_devices.iter().all(|d| d.same_device(encoder.device())),
                "every repacked MLX-affine projection must reside on the target execution device"
            );
        }
        Ok(())
    }
}
