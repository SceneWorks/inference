//! Native StarCoder2 decoder used by StarVector-8B.
//!
//! StarCoder2 is not GPTBigCode: it has separate Q/K/V GQA projections, RoPE, biasful LayerNorm,
//! and a biasful GELU MLP. Keeping that shape separate prevents a compatible-looking checkpoint
//! from being decoded with StarVector-1B's learned-position MQA math.

use crate::primitives::Projection;
use mlx_rs::ops::add;
use mlx_rs::Array;

use crate::decode::Decode;
use crate::error::Result;
use crate::primitives::attention::sdpa_causal;
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};
use crate::primitives::nn::{gelu_tanh, layer_norm};
use crate::primitives::rope::{apply_rope, Rope};
use crate::primitives::Weights;

/// Fixed decoder geometry of `starvector/starvector-8b-im2svg`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StarCoder2Config {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub intermediate_size: i32,
    pub layers: usize,
    pub heads: i32,
    pub kv_heads: i32,
    pub rope_theta: f32,
    pub layer_norm_eps: f32,
}

impl StarCoder2Config {
    /// The StarCoder2-7B decoder embedded in the published StarVector-8B snapshot.
    ///
    /// The snapshot's `config.json` records the 49,152-token base vocabulary, while its tokenizer
    /// adds five StarVector tokens and the tied embedding/head is correspondingly resized to
    /// 49,157 rows. Runtime logits must follow the checkpoint tensor, not the base-vocabulary
    /// provenance field.
    pub const STARVECTOR_8B: Self = Self {
        vocab_size: 49_157,
        hidden_size: 4_608,
        intermediate_size: 18_432,
        layers: 32,
        heads: 36,
        kv_heads: 4,
        rope_theta: 1_000_000.0,
        layer_norm_eps: 1e-5,
    };

    fn head_dim(self) -> i32 {
        self.hidden_size / self.heads
    }
}

enum StarCoder2Stack {
    Resident(Vec<StarCoder2Layer>),
    Sequential(Box<StarCoder2SequentialStack>),
}

struct StarCoder2SequentialStack {
    shard_plan: crate::residency::ShardPlan,
    prefix: String,
    window_size: std::sync::atomic::AtomicUsize,
    observation: std::sync::Arc<crate::residency::StreamObservation>,
}

impl StarCoder2SequentialStack {
    fn window_size(&self) -> usize {
        self.window_size.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Native StarCoder2 decoder with tied input/output embeddings.
pub struct StarCoder2 {
    embed_tokens: Projection,
    stack: StarCoder2Stack,
    final_norm_weight: Array,
    final_norm_bias: Array,
    /// Standard RoPE over the full head, built once at load (device-resident schedule).
    rope: Rope,
    cfg: StarCoder2Config,
}

impl StarCoder2 {
    /// Load the exact StarVector-8B decoder from its namespaced safetensors map.
    ///
    /// The published snapshot stores no separate `lm_head.weight`: its language-model head is tied
    /// to `model.embed_tokens.weight`, so this loader deliberately uses that same array rather than
    /// accepting an unrelated optional head.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: StarCoder2Config) -> Result<Self> {
        Self::build(w, prefix, cfg, None)
    }

    /// Build a StarCoder2 decoder whose trunk stays resident while its layers stream from `source`
    /// in `window_size`-layer windows (`SW-7428` / `OPT-1`).
    pub fn from_source_sequential(
        w: &Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: StarCoder2Config,
        window_size: usize,
    ) -> Result<Self> {
        Self::build(w, prefix, cfg, Some((source, window_size)))
    }

    fn build(
        w: &Weights,
        prefix: &str,
        cfg: StarCoder2Config,
        stream_source: Option<(crate::residency::StreamedWeightsSource, usize)>,
    ) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        let embed_tokens =
            Projection::from_named(w, &key("model.embed_tokens.weight"), None, None)?;
        let actual = match &embed_tokens {
            Projection::Dense { weight, .. } => weight.shape().to_vec(),
            Projection::Native(p) => p.shape().to_vec(),
            _ => unreachable!("from_named binds stock or native"),
        };
        let expected_embedding_shape = [cfg.vocab_size, cfg.hidden_size];
        if actual != expected_embedding_shape {
            return Err(crate::error::Error::Config(format!(
                "StarCoder2 tied embedding/head must be {expected_embedding_shape:?}, got {:?}",
                actual
            )));
        }
        let stack = match stream_source {
            None => {
                let mut layers = Vec::with_capacity(cfg.layers);
                for index in 0..cfg.layers {
                    layers.push(StarCoder2Layer::from_weights(
                        w,
                        &key(&format!("model.layers.{index}")),
                        cfg,
                    )?);
                }
                StarCoder2Stack::Resident(layers)
            }
            Some((source, window_size)) => {
                let shard_plan = source.resolve_shard_plan()?;
                StarCoder2Stack::Sequential(Box::new(StarCoder2SequentialStack {
                    shard_plan,
                    prefix: prefix.to_owned(),
                    window_size: std::sync::atomic::AtomicUsize::new(window_size.max(1)),
                    observation: std::sync::Arc::new(crate::residency::StreamObservation::default()),
                }))
            }
        };
        let model = Self {
            embed_tokens,
            stack,
            final_norm_weight: w.require(&key("model.norm.weight"))?.clone(),
            final_norm_bias: w.require(&key("model.norm.bias"))?.clone(),
            rope: Rope::standard(cfg.head_dim(), cfg.rope_theta),
            cfg,
        };
        w.verify_accessed_gpu_view()?;
        Ok(model)
    }

    /// The streaming loader's observation record, or `None` when layers are held resident.
    pub fn stream_observation(
        &self,
    ) -> Option<&std::sync::Arc<crate::residency::StreamObservation>> {
        match &self.stack {
            StarCoder2Stack::Resident(_) => None,
            StarCoder2Stack::Sequential(s) => Some(&s.observation),
        }
    }

    fn run_layers(
        &self,
        mut hidden: Array,
        cos: &Array,
        sin: &Array,
        cache: &mut dyn KvCache,
    ) -> Result<Array> {
        match &self.stack {
            StarCoder2Stack::Resident(layers) => {
                for (index, layer) in layers.iter().enumerate() {
                    hidden = layer.forward(&hidden, cos, sin, cache, index)?;
                }
            }
            StarCoder2Stack::Sequential(stream) => {
                let window = stream.window_size();
                let mut pass =
                    crate::residency::PassView::open(&stream.shard_plan, self.cfg.layers)?;
                for index in 0..self.cfg.layers {
                    let flush_window = (index + 1) % window == 0 || index + 1 == self.cfg.layers;
                    let layer_prefix = format!("{}.model.layers.{index}", stream.prefix);
                    hidden = pass.run_layer(
                        index,
                        &stream.observation,
                        flush_window,
                        |view| StarCoder2Layer::from_weights(view, &layer_prefix, self.cfg),
                        |layer| {
                            let out = layer.forward(&hidden, cos, sin, cache, index)?;
                            Ok((out.clone(), vec![out]))
                        },
                    )?;
                }
                stream.observation.record_pass(self.cfg.layers);
            }
        }
        Ok(hidden)
    }

    /// Embed token ids without any positional addition; StarCoder2 positions are RoPE-only.
    pub fn embed(&self, ids: &Array) -> Result<Array> {
        self.embed_tokens.rows(ids)
    }

    /// Prefill or decode precomputed embeddings, returning last-position logits.
    pub fn logits_from_embeds(
        &self,
        embeds: &Array,
        cache: &mut dyn KvCache,
        offset: i32,
    ) -> Result<Array> {
        let sequence = embeds.shape()[1];
        if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_tokens() {
            if sequence > chunk {
                use crate::error::Error;
                use mlx_layers::exec_policy::MlxExecPolicy;
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                let mut last_hidden = None;
                for piece in crate::models::qwen35::qwen4::prefill_pieces(sequence) {
                    let hidden = crate::models::qwen35::qwen4::prefill_piece(embeds, &piece)?;
                    let (cos, sin) = self.rope.cos_sin(
                        piece.end - piece.start,
                        offset + piece.start,
                        embeds.dtype(),
                    )?;
                    let hidden = self.run_layers(hidden, &cos, &sin, cache)?;
                    if piece.end < sequence {
                        MlxExecPolicy::new()
                            .materialize(&hidden)
                            .map_err(|e| Error::Msg(format!("starcoder2 prefill eval: {e}")))?;
                        drop(hidden);
                        crate::models::qwen35::qwen4::between_pieces()?;
                    } else {
                        last_hidden = Some(hidden);
                    }
                }
                let hidden = last_hidden
                    .ok_or_else(|| Error::Msg("starcoder2: empty prefill sequence".into()))?;
                let hidden = layer_norm(
                    &hidden,
                    Some(&self.final_norm_weight),
                    Some(&self.final_norm_bias),
                    self.cfg.layer_norm_eps,
                )?;
                let last =
                    hidden.take_axis(Array::from_slice(&[hidden.shape()[1] - 1], &[1]), 1)?;
                let logits = self.embed_tokens.forward(&last)?;
                return Ok(logits.reshape(&[hidden.shape()[0], self.cfg.vocab_size])?);
            }
        }
        let (cos, sin) = self.rope.cos_sin(sequence, offset, embeds.dtype())?;
        let hidden = self.run_layers(embeds.clone(), &cos, &sin, cache)?;
        let hidden = layer_norm(
            &hidden,
            Some(&self.final_norm_weight),
            Some(&self.final_norm_bias),
            self.cfg.layer_norm_eps,
        )?;
        let last = hidden.take_axis(Array::from_slice(&[hidden.shape()[1] - 1], &[1]), 1)?;
        let logits = self.embed_tokens.forward(&last)?;
        Ok(logits.reshape(&[hidden.shape()[0], self.cfg.vocab_size])?)
    }

    /// A fresh GQA cache for this decoder.
    pub fn cache(&self) -> ContiguousKvCache {
        ContiguousKvCache::new(self.cfg.layers)
    }
}

impl Decode for StarCoder2 {
    fn make_cache(&self) -> Box<dyn KvCache> {
        Box::new(self.cache())
    }

    fn step(&self, ids: &Array, cache: &mut dyn KvCache, offset: i32) -> Result<Array> {
        self.logits_from_embeds(&self.embed(ids)?, cache, offset)
    }
}

struct StarCoder2Layer {
    input_norm_weight: Array,
    input_norm_bias: Array,
    attn: StarCoder2Attention,
    post_attn_norm_weight: Array,
    post_attn_norm_bias: Array,
    mlp_fc: Projection,
    mlp_proj: Projection,
    eps: f32,
}

impl StarCoder2Layer {
    fn from_weights(w: &Weights, prefix: &str, cfg: StarCoder2Config) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        Ok(Self {
            input_norm_weight: w.require(&key("input_layernorm.weight"))?.clone(),
            input_norm_bias: w.require(&key("input_layernorm.bias"))?.clone(),
            attn: StarCoder2Attention::from_weights(w, &key("self_attn"), cfg)?,
            post_attn_norm_weight: w.require(&key("post_attention_layernorm.weight"))?.clone(),
            post_attn_norm_bias: w.require(&key("post_attention_layernorm.bias"))?.clone(),
            mlp_fc: Projection::from_named(
                w,
                &key("mlp.c_fc.weight"),
                Some(w.require(&key("mlp.c_fc.bias"))?.clone()),
                None,
            )?,
            mlp_proj: Projection::from_named(
                w,
                &key("mlp.c_proj.weight"),
                Some(w.require(&key("mlp.c_proj.bias"))?.clone()),
                None,
            )?,
            eps: cfg.layer_norm_eps,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut dyn KvCache,
        index: usize,
    ) -> Result<Array> {
        let normed = layer_norm(
            hidden,
            Some(&self.input_norm_weight),
            Some(&self.input_norm_bias),
            self.eps,
        )?;
        let attended = self.attn.forward(&normed, cos, sin, cache, index)?;
        let hidden = add(hidden, &attended)?;
        let normed = layer_norm(
            &hidden,
            Some(&self.post_attn_norm_weight),
            Some(&self.post_attn_norm_bias),
            self.eps,
        )?;
        let mlp = gelu_tanh(
            &self.mlp_fc.forward(&normed)?,
            crate::primitives::activation::ActivationRole::LlmDecode,
        )?;
        let mlp = self.mlp_proj.forward(&mlp)?;
        Ok(add(&hidden, &mlp)?)
    }
}

struct StarCoder2Attention {
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    cfg: StarCoder2Config,
}

impl StarCoder2Attention {
    fn from_weights(w: &Weights, prefix: &str, cfg: StarCoder2Config) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        Ok(Self {
            q: Projection::from_named(
                w,
                &key("q_proj.weight"),
                Some(w.require(&key("q_proj.bias"))?.clone()),
                None,
            )?,
            k: Projection::from_named(
                w,
                &key("k_proj.weight"),
                Some(w.require(&key("k_proj.bias"))?.clone()),
                None,
            )?,
            v: Projection::from_named(
                w,
                &key("v_proj.weight"),
                Some(w.require(&key("v_proj.bias"))?.clone()),
                None,
            )?,
            o: Projection::from_named(
                w,
                &key("o_proj.weight"),
                Some(w.require(&key("o_proj.bias"))?.clone()),
                None,
            )?,
            cfg,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        cos: &Array,
        sin: &Array,
        cache: &mut dyn KvCache,
        index: usize,
    ) -> Result<Array> {
        let (batch, sequence) = (hidden.shape()[0], hidden.shape()[1]);
        let head_dim = self.cfg.head_dim();
        let query =
            self.q
                .forward(hidden)?
                .reshape(&[batch, sequence, self.cfg.heads, head_dim])?;
        let key =
            self.k
                .forward(hidden)?
                .reshape(&[batch, sequence, self.cfg.kv_heads, head_dim])?;
        let value =
            self.v
                .forward(hidden)?
                .reshape(&[batch, sequence, self.cfg.kv_heads, head_dim])?;
        let query = apply_rope(&query, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;
        let key = apply_rope(&key, cos, sin, false)?.transpose_axes(&[0, 2, 1, 3])?;
        let value = value.transpose_axes(&[0, 2, 1, 3])?;
        let (keys, values) = cache.update(index, &key, &value)?;
        let attended = sdpa_causal(&query, &keys, &values, 1.0 / (head_dim as f32).sqrt())?;
        let merged = attended.transpose_axes(&[0, 2, 1, 3])?.reshape(&[
            batch,
            sequence,
            self.cfg.hidden_size,
        ])?;
        self.o.forward(&merged)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::decode::{generate, GenerationConfig};
    use crate::primitives::sampler::SamplingParams;
    use crate::CancelFlag;

    fn put(map: &mut HashMap<String, Array>, key: &str, values: &[f32], shape: &[i32]) {
        map.insert(key.into(), Array::from_slice(values, shape));
    }

    fn tiny_decoder() -> StarCoder2 {
        let cfg = StarCoder2Config {
            vocab_size: 3,
            hidden_size: 4,
            intermediate_size: 8,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-5,
        };
        let mut map = HashMap::new();
        let prefix = "fixture";
        put(
            &mut map,
            "fixture.model.embed_tokens.weight",
            &[0.0; 12],
            &[3, 4],
        );
        for key in [
            "fixture.model.layers.0.input_layernorm.weight",
            "fixture.model.layers.0.post_attention_layernorm.weight",
            "fixture.model.norm.weight",
        ] {
            put(&mut map, key, &[1.0; 4], &[4]);
        }
        for key in [
            "fixture.model.layers.0.input_layernorm.bias",
            "fixture.model.layers.0.post_attention_layernorm.bias",
            "fixture.model.norm.bias",
        ] {
            put(&mut map, key, &[0.0; 4], &[4]);
        }
        for key in ["q", "o"] {
            put(
                &mut map,
                &format!("fixture.model.layers.0.self_attn.{key}_proj.weight"),
                &[0.0; 16],
                &[4, 4],
            );
            put(
                &mut map,
                &format!("fixture.model.layers.0.self_attn.{key}_proj.bias"),
                &[0.0; 4],
                &[4],
            );
        }
        for key in ["k", "v"] {
            put(
                &mut map,
                &format!("fixture.model.layers.0.self_attn.{key}_proj.weight"),
                &[0.0; 8],
                &[2, 4],
            );
            put(
                &mut map,
                &format!("fixture.model.layers.0.self_attn.{key}_proj.bias"),
                &[0.0; 2],
                &[2],
            );
        }
        put(
            &mut map,
            "fixture.model.layers.0.mlp.c_fc.weight",
            &[0.0; 32],
            &[8, 4],
        );
        put(
            &mut map,
            "fixture.model.layers.0.mlp.c_fc.bias",
            &[0.0; 8],
            &[8],
        );
        put(
            &mut map,
            "fixture.model.layers.0.mlp.c_proj.weight",
            &[0.0; 32],
            &[4, 8],
        );
        put(
            &mut map,
            "fixture.model.layers.0.mlp.c_proj.bias",
            &[0.0; 4],
            &[4],
        );
        StarCoder2::from_weights(&Weights::from_map(map), prefix, cfg).unwrap()
    }

    /// sc-24446 parity gate: StarVector-8B's StarCoder2 decoder switches its tanh-GELU MLP to the
    /// activation dtype; on a random BF16 fixture its logits stay within the gate's budget of the
    /// `f32` path and its greedy tokens agree ([`crate::primitives::activation::parity`]).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn geglu_activation_dtype_parity() {
        use crate::primitives::activation::parity::{assert_geglu_parity, random_bf16};
        let (v, h, inter, layers, heads, kv_heads) = (64, 64, 128, 2, 4, 2);
        let kv = kv_heads * (h / heads);
        let mut shapes: Vec<(String, Vec<i32>)> = vec![
            ("p.model.embed_tokens.weight".into(), vec![v, h]),
            ("p.model.norm.weight".into(), vec![h]),
            ("p.model.norm.bias".into(), vec![h]),
        ];
        for i in 0..layers {
            let l = |s: &str| format!("p.model.layers.{i}.{s}");
            for (key, shape) in [
                ("input_layernorm.weight", vec![h]),
                ("input_layernorm.bias", vec![h]),
                ("post_attention_layernorm.weight", vec![h]),
                ("post_attention_layernorm.bias", vec![h]),
                ("self_attn.q_proj.weight", vec![h, h]),
                ("self_attn.q_proj.bias", vec![h]),
                ("self_attn.k_proj.weight", vec![kv, h]),
                ("self_attn.k_proj.bias", vec![kv]),
                ("self_attn.v_proj.weight", vec![kv, h]),
                ("self_attn.v_proj.bias", vec![kv]),
                ("self_attn.o_proj.weight", vec![h, h]),
                ("self_attn.o_proj.bias", vec![h]),
                ("mlp.c_fc.weight", vec![inter, h]),
                ("mlp.c_fc.bias", vec![inter]),
                ("mlp.c_proj.weight", vec![h, inter]),
                ("mlp.c_proj.bias", vec![h]),
            ] {
                shapes.push((l(key), shape));
            }
        }
        let cfg = StarCoder2Config {
            vocab_size: v,
            hidden_size: h,
            intermediate_size: inter,
            layers: layers as usize,
            heads,
            kv_heads,
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-5,
        };
        let model = StarCoder2::from_weights(
            &Weights::from_map(random_bf16(&shapes, 0x2444_6602)),
            "p",
            cfg,
        )
        .unwrap();
        let report = assert_geglu_parity("starcoder2", &model, &[3, 17, 5, 40, 9], 16);
        eprintln!("starcoder2 GeGLU parity: {report:?}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::starcoder2::tests::geglu_activation_dtype_parity");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiny_gqa_rope_decoder_is_deterministic_and_ties_the_lm_head() {
        let model = tiny_decoder();
        let config = GenerationConfig {
            max_new_tokens: 3,
            sampling: SamplingParams {
                temperature: 0.0,
                ..SamplingParams::default()
            },
            seed: Some(7),
            stop_tokens: Vec::new(),
        };
        let cancel = CancelFlag::new();
        let run = || {
            let mut events = Vec::new();
            let output = generate(&model, &[1], &config, &cancel, &mut |event| {
                events.push(event)
            })
            .unwrap();
            (output, events)
        };
        let (first, first_events) = run();
        let (second, second_events) = run();
        assert_eq!(first.tokens, second.tokens);
        assert_eq!(first_events, second_events);
        assert_eq!(first.tokens.len(), 3);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::starcoder2::tests::tiny_gqa_rope_decoder_is_deterministic_and_ties_the_lm_head");
    }

    #[test]
    fn starvector_8b_runtime_vocab_includes_checkpoint_added_tokens() {
        assert_eq!(StarCoder2Config::STARVECTOR_8B.vocab_size, 49_157);
    }

    #[test]
    fn rejects_tied_embedding_shape_that_disagrees_with_runtime_vocab() {
        let cfg = StarCoder2Config {
            vocab_size: 3,
            hidden_size: 4,
            intermediate_size: 8,
            layers: 1,
            heads: 2,
            kv_heads: 1,
            rope_theta: 10_000.0,
            layer_norm_eps: 1e-5,
        };
        let mut map = HashMap::new();
        put(
            &mut map,
            "fixture.model.embed_tokens.weight",
            &[0.0; 16],
            &[4, 4],
        );
        let error = match StarCoder2::from_weights(&Weights::from_map(map), "fixture", cfg) {
            Ok(_) => panic!("mismatched tied embedding/head shape must fail closed"),
            Err(error) => error,
        };
        assert!(matches!(
            error,
            crate::error::Error::Config(message)
                if message.contains("must be [3, 4]") && message.contains("got [4, 4]")
        ));
    }
}
