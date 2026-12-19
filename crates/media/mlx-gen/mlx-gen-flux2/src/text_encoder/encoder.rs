//! Full Qwen3 / Mistral3 text encoder for FLUX.2, backed by the shared [`mlx_llm::CausalLm`]
//! decoder + [`mlx_llm::TapPolicy`]. `prompt_embeds` extracts and concatenates the intermediate
//! hidden states (klein `[9, 18, 27]` / dev `[10, 20, 30]`) with bounded cache-free early exit;
//! FLUX.2-dev additionally attaches the final norm + LM head for KV-cached caption upsampling.

use mlx_rs::Array;

use mlx_gen::array::host_i32;
use mlx_gen::runtime::CancelFlag;
use mlx_gen::weights::{join, Weights};
use mlx_gen::{Error, Result};

use mlx_llm::config::Architecture;
use mlx_llm::core_llm::{ComputePrecision, HostSampleReason, SamplerPath};
use mlx_llm::decode::{
    generate_speculative, EngineOptions, FinishReason, GenerationConfig, LogitsScope, NoProposer,
    Pipelining, SampledToken, SpeculativePrompt, SpeculativeTarget, StreamEvent, TargetOutput,
    TokenSampler, TruncateRollback,
};
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::{
    sample, ContiguousKvCache, KvCache, QuantSpec, SamplingParams, SplitMix64,
};
use mlx_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine, TapMaskMode, TapPolicy,
};

use super::generate::UpsampleSampling;
use crate::config::Flux2Quant;

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("flux2 te: {other}")),
    }
}

/// Decoder-LM text-encoder dimensions. Covers both FLUX.2 text encoders: klein's **Qwen3**
/// (`klein_9b`) and dev's **Mistral** (`mistral_dev`) — they share the GQA + SwiGLU + HF-RoPE
/// graph and differ only in these fields (chiefly `qk_norm`, the dims, θ, and layer count).
pub struct Qwen3TextEncoderConfig {
    pub hidden_size: i32,
    pub n_layers: usize,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Per-head q/k RMSNorm before RoPE — Qwen3 has it, Mistral does not.
    pub qk_norm: bool,
    /// Hidden-state indices (into a list whose entry 0 is the token embedding) concatenated into
    /// `prompt_embeds`. klein Qwen3: (9, 18, 27) → 3·4096 = 12288; dev Mistral: (10, 20, 30) →
    /// 3·5120 = 15360.
    pub out_layers: [usize; 3],
}

impl Qwen3TextEncoderConfig {
    pub fn klein_9b() -> Self {
        Self {
            hidden_size: 4096,
            n_layers: 36,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            qk_norm: true,
            out_layers: [9, 18, 27],
        }
    }

    /// FLUX.2-dev `text_encoder` — the **Mistral** language tower of `Mistral3ForConditionalGeneration`
    /// (text_config: 40 layers, hidden 5120, GQA 32/8, head_dim 128, θ=1e9, eps 1e-5, no qk-norm).
    /// Hidden states 10/20/30 are concatenated into the 15360-wide `prompt_embeds`.
    pub fn mistral_dev() -> Self {
        Self {
            hidden_size: 5120,
            n_layers: 40,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            rope_theta: 1_000_000_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: false,
            out_layers: [10, 20, 30],
        }
    }
}

pub struct Qwen3TextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
}

impl Qwen3TextEncoder {
    /// Load from a **dense** weight map (the parity-test + dense-snapshot path).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Qwen3TextEncoderConfig) -> Result<Self> {
        Self::from_weights_quant(w, prefix, cfg, None)
    }

    /// Load the encoder, building each Linear and the token embedding from packed Q4/Q8 parts when
    /// `quant` is `Some` AND the on-disk weights carry the packed `.scales`/`.biases` (a
    /// pre-quantized snapshot, sc-5917). `quant == None` ⇒ the dense path.
    pub fn from_weights_quant(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen3TextEncoderConfig,
        quant: Option<Flux2Quant>,
    ) -> Result<Self> {
        let vocab_size = w.require(&join(prefix, "embed_tokens.weight"))?.shape()[0];
        let intermediate_size = if cfg.n_layers > 0 {
            w.require(&join(prefix, "layers.0.mlp.gate_proj.weight"))?
                .shape()[0]
        } else {
            cfg.hidden_size * 3
        };
        let architecture = if cfg.qk_norm {
            Architecture::Qwen3
        } else {
            Architecture::Llama
        };
        let policy = TapPolicy::hidden_states(cfg.out_layers.to_vec())
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::ConcatLastDim)
            .with_mask_mode(TapMaskMode::CausalWithPadding);
        // Klein never generates; Dev (Mistral3) loads all layers so `load_generation_head` can
        // attach `norm` + `lm_head` for 40-layer KV-cached caption upsampling.
        let options = if cfg.qk_norm {
            EncoderLoadOptions::for_tap_policy(&policy, cfg.n_layers)
                .map_err(|e| Error::Msg(format!("flux2 te: {e}")))?
        } else {
            EncoderLoadOptions::encoder_only().with_load_final_norm(false)
        }
        .with_weight_prefix(prefix)
        .with_compute_precision(ComputePrecision::F32);

        let model_cfg = ModelConfig {
            hidden_size: cfg.hidden_size,
            intermediate_size,
            num_layers: cfg.n_layers,
            num_heads: cfg.n_heads,
            num_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture,
            max_position_embeddings: 0,
            quantization: quant.map(|q| QuantSpec {
                group_size: q.group_size,
                bits: q.bits,
                grid: Default::default(),
            }),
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
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LlmDecode,
        };
        let prefix_dot = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let llm_weights = w
            .select_renamed(|k| {
                if prefix_dot.is_empty() || k.starts_with(&prefix_dot) {
                    Some(k.to_string())
                } else {
                    None
                }
            })
            .into_language_weights();
        let lm =
            CausalLm::from_weights_with_options(&llm_weights, prefix, model_cfg, None, &options)
                .map_err(from_llm)?;
        Ok(Self { lm, policy })
    }

    /// Load the final RMSNorm + LM head so this encoder can run the caption-upsampling
    /// `generate()` loop (sc-6030), in addition to the `prompt_embeds` extraction it already does.
    pub fn load_generation_head(
        &mut self,
        w: &Weights,
        parent_prefix: &str,
        quant: Option<Flux2Quant>,
    ) -> Result<()> {
        let norm_key = join(parent_prefix, "model.norm.weight");
        let head_base = join(parent_prefix, "lm_head");
        let head_dot = format!("{head_base}.");
        let llm_weights = w
            .select_renamed(|k| {
                if k == norm_key || k.starts_with(&head_dot) {
                    Some(k.to_string())
                } else {
                    None
                }
            })
            .into_language_weights();
        let spec = quant.map(|q| QuantSpec {
            group_size: q.group_size,
            bits: q.bits,
            grid: Default::default(),
        });
        self.lm
            .attach_generation_head(&llm_weights, parent_prefix, spec)
            .map_err(from_llm)
    }

    /// `true` once [`load_generation_head`](Self::load_generation_head) has run — i.e. this encoder
    /// can drive the caption-upsampling decode.
    pub fn can_generate(&self) -> bool {
        self.lm.has_final_norm() && self.lm.has_lm_head()
    }

    /// Quantize the text encoder to Q4/Q8 (group_size 64): the token embedding + every layer's
    /// q/k/v/o + gate/up/down linears. RMSNorms stay full precision.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.lm
            .quantize_in_place(
                QuantSpec {
                    group_size: 64,
                    bits,
                    grid: Default::default(),
                },
                true,
                true,
            )
            .map_err(from_llm)
    }

    /// Test-only (sc-2643 byte-parity gate): the quantized `(wq, scales, biases, group_size, bits)`
    /// of the token `embed_tokens`. `None` if the encoder is still dense.
    #[doc(hidden)]
    pub fn probe_quant_embed(&self) -> Option<(&Array, &Array, &Array, i32, i32)> {
        self.lm.probe_quant_embed()
    }

    /// Token embedding (f32): `input_ids` `[b, s]` int32 → `[b, s, hidden]`. `pub(crate)` so the
    /// caption-upsampling driver can embed the prompt ids before splicing the projected image
    /// features into them (sc-6030).
    pub(crate) fn embed(&self, input_ids: &Array) -> Result<Array> {
        self.lm.embed(input_ids).map_err(from_llm)
    }

    /// `input_ids` / `attention_mask`: `[b, s]` int32. Returns `prompt_embeds`
    /// `[b, s, 3·hidden]` (f32): the selected hidden states concatenated along the feature axis.
    pub fn prompt_embeds(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        let mask = build_mask(attention_mask, b, s)?;
        self.lm
            .encode_taps(input_ids, AttnMask::Additive(&mask), &self.policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    // ---- Autoregressive caption-upsampling generate (sc-6030) ----------------------------------

    /// One generation forward: run pre-embedded tokens `[1, q_len, hidden]` at absolute `offset`,
    /// append each layer's K/V to `cache`, and return logits for the **last** position `[1, vocab]`.
    pub(crate) fn decode_logits_from_embeds(
        &self,
        input_embeds: &Array,
        cache: &mut ContiguousKvCache,
        offset: i32,
    ) -> Result<Array> {
        if !self.can_generate() {
            return Err(gen_head_missing());
        }
        self.lm
            .decode_logits_from_embeds(input_embeds, cache, offset)
            .map_err(from_llm)
    }

    /// [`decode_logits_from_embeds`](Self::decode_logits_from_embeds) from token ids `[1, q_len]`.
    pub(crate) fn decode_logits(
        &self,
        input_ids: &Array,
        cache: &mut ContiguousKvCache,
        offset: i32,
    ) -> Result<Array> {
        if !self.can_generate() {
            return Err(gen_head_missing());
        }
        self.lm
            .decode_logits(input_ids, cache, offset)
            .map_err(from_llm)
    }

    /// Autoregressive generation from already-built prompt embeds `[1, prompt_len, hidden]`.
    pub fn generate_from_embeds(
        &self,
        prompt_embeds: &Array,
        eos_token: i32,
        sampling: UpsampleSampling,
        cancel: &CancelFlag,
    ) -> Result<Vec<i32>> {
        let sh = prompt_embeds.shape();
        if sh.len() != 3 || sh[0] != 1 {
            return Err(Error::Msg(format!(
                "flux2 caption-upsample: prompt embeds must be [1, seq, hidden], got {sh:?}"
            )));
        }
        if !self.can_generate() {
            return Err(gen_head_missing());
        }
        let prompt_len = sh[1];
        let mut cache = self.lm.new_cache();

        let params = SamplingParams {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: 0,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        };

        if cancel.is_cancelled() {
            return Err(Error::Canceled);
        }
        let logits = self.decode_logits_from_embeds(prompt_embeds, &mut cache, 0)?;
        mlx_gen::exec_policy::materialize(&logits)?;
        if sampling.max_new_tokens > 0 && cancel.is_cancelled() {
            return Err(Error::Canceled);
        }

        let generation = GenerationConfig {
            max_new_tokens: sampling.max_new_tokens,
            sampling: params,
            seed: Some(sampling.seed),
            stop_tokens: vec![eos_token],
        };
        let execution = mlx_llm::core_llm::token_execution::TokenExecutionScope::new();
        let seed = mlx_llm::core_llm::token_execution::observe_token_seed(
            params.to_core(),
            sampling.seed,
            generation.max_new_tokens,
            &generation.stop_tokens,
        );
        mlx_llm::core_llm::token_execution::observe_token_prompt_boundary(prompt_len as usize);
        let mut draw = CaptionSampler::new(params, seed);
        let decode_cancel = mlx_llm::CancelFlag::new();
        let bridged_cancel = decode_cancel.clone();
        let mut on_event = |_event: StreamEvent| {
            if cancel.is_cancelled() {
                bridged_cancel.cancel();
            }
        };
        let history = vec![0; prompt_len as usize];
        let run = generate_speculative(
            &CaptionTarget(self),
            &mut NoProposer,
            SpeculativePrompt::Prefilled {
                cache: &mut cache,
                logits,
                hidden: None,
                history: &history,
                position_delta: 0,
            },
            &generation,
            0,
            &decode_cancel,
            &mut on_event,
            EngineOptions {
                sampler: Some(&mut draw),
                pipelining: Pipelining::Off,
                ..EngineOptions::default()
            },
        )
        .map_err(from_llm_decode)?;
        if run.output.finish_reason == FinishReason::Cancelled {
            return Err(Error::Canceled);
        }
        mlx_llm::core_llm::token_execution::observe_decode(&run.report);
        mlx_llm::core_llm::token_execution::observe_document_policy(serde_json::json!({
            "sampler": "flux2-caption-host-heap-order-v1",
            "prompt_embeds_dtype": format!("{:?}", prompt_embeds.dtype()),
            "prompt_tokens": prompt_len,
            "kv_cache": "contiguous-growable",
            "pipelining": "off",
        }));
        super::generate::observe_enhancement_execution(execution.finish_document(
            "flux2-dev-caption-upsampler",
            "mlx",
            serde_json::json!({
                "format": "token_ids", "tokens": run.output.tokens.len(),
                "finish_reason": format!("{:?}", run.output.finish_reason),
                "stop_token_excluded": true,
            }),
        ));
        Ok(run.output.tokens)
    }
}

struct CaptionTarget<'a>(&'a Qwen3TextEncoder);

impl SpeculativeTarget for CaptionTarget<'_> {
    type Cache = ContiguousKvCache;
    type Rollback = TruncateRollback;

    fn new_cache(&self) -> ContiguousKvCache {
        self.0.lm.new_cache()
    }

    fn cache_len(&self, cache: &ContiguousKvCache) -> i32 {
        cache.offset()
    }

    fn rollback(&self, _: usize) -> TruncateRollback {
        TruncateRollback
    }

    fn forward(
        &self,
        cache: &mut ContiguousKvCache,
        ids: &Array,
        rope_offset: i32,
        scope: LogitsScope,
        want_hidden: bool,
    ) -> mlx_llm::Result<TargetOutput> {
        if want_hidden || scope == LogitsScope::All {
            return Err(mlx_llm::Error::Unsupported(
                "the FLUX.2 caption tower returns last-position logits only".into(),
            ));
        }
        let logits = self
            .0
            .decode_logits(ids, cache, rope_offset)
            .map_err(|e| mlx_llm::Error::Msg(format!("flux2 caption-upsample forward: {e}")))?;
        Ok(TargetOutput {
            logits,
            hidden: None,
        })
    }

    fn attention_label(&self) -> &'static str {
        "expanded"
    }
}

struct CaptionSampler {
    params: SamplingParams,
    rng: SplitMix64,
    device_draws: u64,
    host_draws: u64,
}

impl CaptionSampler {
    fn new(params: SamplingParams, seed: u64) -> Self {
        Self {
            params,
            rng: SplitMix64::new(seed),
            device_draws: 0,
            host_draws: 0,
        }
    }
}

impl TokenSampler for CaptionSampler {
    fn params(&self) -> &SamplingParams {
        &self.params
    }

    fn sample(
        &mut self,
        logits: &Array,
        _history: &[i32],
        allowed: Option<&[bool]>,
    ) -> mlx_llm::Result<SampledToken> {
        if allowed.is_some() {
            return Err(mlx_llm::Error::Unsupported(
                "the FLUX.2 caption sampler takes no constraint mask".into(),
            ));
        }
        let token = sample(logits, &[], &self.params, &mut self.rng, None)?;
        if self.params.is_plain_greedy() {
            self.device_draws += 1;
        } else {
            self.host_draws += 1;
        }
        Ok(SampledToken::Host(token))
    }

    fn argmax_rows(&mut self, _: &Array) -> mlx_llm::Result<Vec<i32>> {
        Err(mlx_llm::Error::Unsupported(
            "the FLUX.2 caption decode is token-at-a-time; it never verifies drafts".into(),
        ))
    }

    fn distribution(
        &mut self,
        _: &Array,
        _: &[i32],
        _: Option<&[bool]>,
    ) -> mlx_llm::Result<Vec<(i32, f32)>> {
        Err(mlx_llm::Error::Unsupported(
            "the FLUX.2 caption decode is token-at-a-time; it never verifies drafts".into(),
        ))
    }

    fn uniform(&mut self) -> f32 {
        use mlx_llm::primitives::TokenRng as _;
        self.rng.next_f32()
    }

    fn path(&self) -> Option<SamplerPath> {
        match (self.host_draws, self.device_draws) {
            (0, 0) => None,
            (0, _) => Some(SamplerPath::Device),
            _ => Some(SamplerPath::Host(HostSampleReason::Reference)),
        }
    }

    fn reads_history(&self) -> bool {
        false
    }
}

fn from_llm_decode(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("flux2 caption-upsample decode: {other}")),
    }
}

fn gen_head_missing() -> Error {
    Error::Msg(
        "flux2 caption-upsample: the generation head (final norm + lm_head) is not loaded; \
         call load_generation_head first"
            .to_owned(),
    )
}

/// Additive attention mask `[b, 1, s, s]`: `0` where a query may attend (key is causal **and**
/// not padding), `-inf` otherwise. Built host-side (one-time `O(b·s²)` fill per encode).
fn build_mask(attention_mask: &Array, b: i32, s: i32) -> Result<Array> {
    let am = host_i32(attention_mask)?;
    let (b, s) = (b as usize, s as usize);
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
    Ok(Array::from_slice(&data, &[b as i32, 1, s as i32, s as i32]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_caption_tower() -> Qwen3TextEncoder {
        let mut w = Weights::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/te_dev_golden.safetensors"
        ))
        .unwrap();
        let fill = |n: usize, seed: f32| -> Vec<f32> {
            (0..n).map(|i| ((i as f32 + seed) * 0.37).sin()).collect()
        };
        w.insert(
            "model.norm.weight",
            Array::from_slice(&fill(80, 1.0), &[80]),
        );
        w.insert(
            "lm_head.weight",
            Array::from_slice(&fill(64 * 80, 2.0), &[64, 80]),
        );
        let cfg = Qwen3TextEncoderConfig {
            hidden_size: 80,
            n_layers: 4,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 16,
            rope_theta: 1_000_000_000.0,
            rms_norm_eps: 1e-5,
            qk_norm: false,
            out_layers: [0, 1, 2],
        };
        let mut te = Qwen3TextEncoder::from_weights(&w, "", &cfg).unwrap();
        te.load_generation_head(&w, "", None).unwrap();
        te
    }

    fn reference_caption_tokens(
        te: &Qwen3TextEncoder,
        prompt_embeds: &Array,
        eos_token: i32,
        sampling: UpsampleSampling,
    ) -> Vec<i32> {
        let prompt_len = prompt_embeds.shape()[1];
        let mut cache = te.lm.new_cache();
        let mut rng = SplitMix64::new(sampling.seed);
        let mut generated: Vec<i32> = Vec::new();
        let params = SamplingParams {
            temperature: sampling.temperature,
            top_p: sampling.top_p,
            top_k: 0,
            repetition_penalty: 1.0,
            repetition_context: 0,
            presence_penalty: 0.0,
            presence_penalty_generated_only: false,
            presence_penalty_prompt_len: 0,
        };
        let mut logits = te
            .decode_logits_from_embeds(prompt_embeds, &mut cache, 0)
            .unwrap();
        logits.eval().unwrap();
        for step in 0..sampling.max_new_tokens {
            let next = sample(&logits, &[], &params, &mut rng, None).unwrap();
            if next == eos_token {
                break;
            }
            generated.push(next);
            if step + 1 == sampling.max_new_tokens {
                break;
            }
            let token = Array::from_slice(&[next], &[1, 1]);
            logits = te
                .decode_logits(&token, &mut cache, prompt_len + step as i32)
                .unwrap();
            logits.eval().unwrap();
        }
        generated
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn caption_engine_decode_matches_the_pre_engine_loop() {
        let te = tiny_caption_tower();
        let ids = Array::from_slice(&[3i32, 17, 42, 8, 60, 11], &[1, 6]);
        let embeds = te.embed(&ids).unwrap();
        let cancel = CancelFlag::new();
        let (mut eos_ends, mut budget_ends) = (0, 0);
        for (temperature, top_p) in [(0.0, 1.0), (1.0, 1.0), (0.8, 0.9), (1.3, 0.6)] {
            for seed in 0..6u64 {
                for eos in [5, 63] {
                    let sampling = UpsampleSampling {
                        temperature,
                        top_p,
                        max_new_tokens: 24,
                        seed,
                    };
                    let want = reference_caption_tokens(&te, &embeds, eos, sampling);
                    let got = te
                        .generate_from_embeds(&embeds, eos, sampling, &cancel)
                        .unwrap();
                    assert_eq!(got, want, "t {temperature} p {top_p} seed {seed} eos {eos}");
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
        cancel.cancel();
        let sampling = UpsampleSampling {
            temperature: 0.0,
            top_p: 1.0,
            max_new_tokens: 4,
            seed: 0,
        };
        assert!(matches!(
            te.generate_from_embeds(&embeds, 5, sampling, &cancel),
            Err(Error::Canceled)
        ));
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::caption_engine_decode_matches_the_pre_engine_loop");
    }
}
