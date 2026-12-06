//! GPTBigCode / StarCoderBase decoder used by StarVector-1B.
//!
//! This is deliberately separate from the RoPE-based Llama decoder: StarCoderBase uses learned
//! absolute positions and multi-query attention, and treating it as a Llama alias would load the
//! checkpoint while producing numerically unrelated SVG source.

use crate::primitives::Projection;
use mlx_rs::ops::{add, matmul, split_sections};
use mlx_rs::Array;

use crate::decode::Decode;
use crate::error::{Error, Result};
use crate::primitives::attention::sdpa_causal;
use crate::primitives::kv_cache::{ContiguousKvCache, KvCache};
use crate::primitives::nn::{gelu_tanh, layer_norm, linear};
use crate::primitives::Weights;

/// Project a multi-row GPTBigCode prefill as a batch of independent matrix-vector products.
///
/// The StarVector-1B decoder weights are f32. On NAX-capable Metal, an ordinary `[B, S, K] @
/// [K, N]` projection flattens `B * S` into the matrix row dimension and permits the TF32 NAX GEMM
/// path. Inserting a singleton row dimension gives MLX `[B, S, 1, K] @ [1, K, N]`: the pinned
/// backend retains `M = 1` and dispatches its float-accumulating batched GEMV kernel. The views do
/// not replicate the shared weight, and the result is reshaped back to the ordinary linear layout.
/// One-row decode already dispatches GEMV, so it stays on the shared linear helper.
fn linear_batched_gemv(x: &Array, weight: &Array, bias: Option<&Array>) -> Result<Array> {
    let shape = x.shape();
    if shape.len() != 3 || weight.shape().len() != 2 || shape[2] != weight.shape()[1] {
        return Err(Error::Msg(format!(
            "gpt_bigcode: invalid projection shapes {:?} and {:?}",
            shape,
            weight.shape()
        )));
    }
    if shape[0] == 1 && shape[1] == 1 {
        return linear(x, weight, bias);
    }

    let vectors = x.expand_dims(-2)?;
    let matrices = weight.t().expand_dims(0)?;
    let projected =
        matmul(&vectors, &matrices)?.reshape(&[shape[0], shape[1], weight.shape()[0]])?;
    match bias {
        Some(bias) => Ok(add(&projected, bias)?),
        None => Ok(projected),
    }
}

/// Fixed decoder geometry of `starvector/starvector-1b-im2svg`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GptBigCodeConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub layers: usize,
    pub heads: i32,
    pub positions: i32,
}

impl GptBigCodeConfig {
    /// The StarCoderBase-1B decoder embedded in the StarVector-1B snapshot.
    pub const STARVECTOR_1B: Self = Self {
        vocab_size: 49_156,
        hidden_size: 2_048,
        layers: 24,
        heads: 16,
        positions: 8_192,
    };

    fn head_dim(self) -> i32 {
        self.hidden_size / self.heads
    }
}

enum GptBigCodeStack {
    Resident(Vec<GptBigCodeLayer>),
    Sequential(Box<GptBigCodeSequentialStack>),
}

struct GptBigCodeSequentialStack {
    shard_plan: crate::residency::ShardPlan,
    prefix: String,
    window_size: std::sync::atomic::AtomicUsize,
    observation: std::sync::Arc<crate::residency::StreamObservation>,
}

impl GptBigCodeSequentialStack {
    fn window_size(&self) -> usize {
        self.window_size.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Native GPTBigCode decoder with learned positions and a single MQA KV head.
pub struct GptBigCode {
    token_embedding: Projection,
    position_embedding: Projection,
    stack: GptBigCodeStack,
    final_norm_weight: Array,
    final_norm_bias: Array,
    cfg: GptBigCodeConfig,
}

impl GptBigCode {
    /// Load the exact StarVector decoder from its namespaced safetensors map.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: GptBigCodeConfig) -> Result<Self> {
        Self::build(w, prefix, cfg, None)
    }

    /// Build a GPTBigCode decoder whose trunk stays resident while its layers stream from `source`
    /// in `window_size`-layer windows (`SW-7428` / `OPT-1`).
    pub fn from_source_sequential(
        w: &Weights,
        source: crate::residency::StreamedWeightsSource,
        prefix: &str,
        cfg: GptBigCodeConfig,
        window_size: usize,
    ) -> Result<Self> {
        Self::build(w, prefix, cfg, Some((source, window_size)))
    }

    fn build(
        w: &Weights,
        prefix: &str,
        cfg: GptBigCodeConfig,
        stream_source: Option<(crate::residency::StreamedWeightsSource, usize)>,
    ) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        let token_embedding =
            Projection::from_named(w, &key("transformer.wte.weight"), None, None)?;
        // GPTBigCode ties the output projection to the token embedding. The published
        // StarVector-1B snapshot therefore intentionally has no separate `lm_head.weight`.
        let position_embedding =
            Projection::from_named(w, &key("transformer.wpe.weight"), None, None)?;
        let stack = match stream_source {
            None => {
                let mut layers = Vec::with_capacity(cfg.layers);
                for index in 0..cfg.layers {
                    layers.push(GptBigCodeLayer::from_weights(
                        w,
                        &key(&format!("transformer.h.{index}")),
                        cfg,
                    )?);
                }
                GptBigCodeStack::Resident(layers)
            }
            Some((source, window_size)) => {
                let shard_plan = source.resolve_shard_plan()?;
                GptBigCodeStack::Sequential(Box::new(GptBigCodeSequentialStack {
                    shard_plan,
                    prefix: prefix.to_owned(),
                    window_size: std::sync::atomic::AtomicUsize::new(window_size.max(1)),
                    observation: std::sync::Arc::new(crate::residency::StreamObservation::default()),
                }))
            }
        };
        let model = Self {
            token_embedding,
            position_embedding,
            stack,
            final_norm_weight: w.require(&key("transformer.ln_f.weight"))?.clone(),
            final_norm_bias: w.require(&key("transformer.ln_f.bias"))?.clone(),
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
            GptBigCodeStack::Resident(_) => None,
            GptBigCodeStack::Sequential(s) => Some(&s.observation),
        }
    }

    fn run_layers(&self, mut hidden: Array, cache: &mut dyn KvCache) -> Result<Array> {
        match &self.stack {
            GptBigCodeStack::Resident(layers) => {
                for (index, layer) in layers.iter().enumerate() {
                    hidden = layer.forward(&hidden, cache, index)?;
                }
            }
            GptBigCodeStack::Sequential(stream) => {
                let window = stream.window_size();
                let mut pass =
                    crate::residency::PassView::open(&stream.shard_plan, self.cfg.layers)?;
                for index in 0..self.cfg.layers {
                    let flush_window = (index + 1) % window == 0 || index + 1 == self.cfg.layers;
                    let layer_prefix = format!("{}.transformer.h.{index}", stream.prefix);
                    hidden = pass.run_layer(
                        index,
                        &stream.observation,
                        flush_window,
                        |view| GptBigCodeLayer::from_weights(view, &layer_prefix, self.cfg),
                        |layer| {
                            let out = layer.forward(&hidden, cache, index)?;
                            Ok((out.clone(), vec![out]))
                        },
                    )?;
                }
                stream.observation.record_pass(self.cfg.layers);
            }
        }
        Ok(hidden)
    }

    /// Token embeddings with learned absolute position rows for a cache offset.
    pub fn embed_at(&self, ids: &Array, offset: i32) -> Result<Array> {
        let shape = ids.shape();
        if shape.len() != 2 || offset < 0 || offset + shape[1] > self.cfg.positions {
            return Err(Error::Msg(
                "gpt_bigcode: invalid absolute position range".into(),
            ));
        }
        let positions: Vec<i32> = (offset..offset + shape[1]).collect();
        let position_ids = Array::from_slice(&positions, &[1, shape[1]]);
        Ok(add(
            &self.token_embedding.rows(ids)?,
            &self.position_embedding.rows(&position_ids)?,
        )?)
    }

    /// Token embeddings without position rows, used to concatenate the image prefix before one
    /// shared learned-position lookup over the complete multimodal prompt.
    pub fn raw_embed(&self, ids: &Array) -> Result<Array> {
        self.token_embedding.rows(ids)
    }

    /// Prefill multimodal embeddings. Vision rows already occupy positions `0..offset`; `embeds`
    /// must therefore include their own positional rows before this call.
    pub fn logits_from_embeds(&self, embeds: &Array, cache: &mut dyn KvCache) -> Result<Array> {
        let sequence = embeds.shape()[1];
        if let Some(chunk) = crate::models::qwen35::qwen4::small_prefill_tokens() {
            if sequence > chunk {
                use mlx_layers::exec_policy::MlxExecPolicy;
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                let mut last_hidden = None;
                for piece in crate::models::qwen35::qwen4::prefill_pieces(sequence) {
                    let hidden = crate::models::qwen35::qwen4::prefill_piece(embeds, &piece)?;
                    let hidden = self.run_layers(hidden, cache)?;
                    if piece.end < sequence {
                        MlxExecPolicy::new()
                            .materialize(&hidden)
                            .map_err(|e| Error::Msg(format!("gpt_bigcode prefill eval: {e}")))?;
                        drop(hidden);
                        crate::models::qwen35::qwen4::between_pieces()?;
                    } else {
                        last_hidden = Some(hidden);
                    }
                }
                let hidden = last_hidden
                    .ok_or_else(|| Error::Msg("gpt_bigcode: empty prefill sequence".into()))?;
                let hidden = layer_norm(
                    &hidden,
                    Some(&self.final_norm_weight),
                    Some(&self.final_norm_bias),
                    1e-5,
                )?;
                let last =
                    hidden.take_axis(Array::from_slice(&[hidden.shape()[1] - 1], &[1]), 1)?;
                let logits = self.token_embedding.forward(&last)?;
                return Ok(logits.reshape(&[hidden.shape()[0], self.cfg.vocab_size])?);
            }
        }
        let hidden = self.run_layers(embeds.clone(), cache)?;
        let hidden = layer_norm(
            &hidden,
            Some(&self.final_norm_weight),
            Some(&self.final_norm_bias),
            1e-5,
        )?;
        let last = hidden.take_axis(Array::from_slice(&[sequence - 1], &[1]), 1)?;
        let logits = self.token_embedding.forward(&last)?;
        Ok(logits.reshape(&[hidden.shape()[0], self.cfg.vocab_size])?)
    }

    /// Add the learned position rows to precomputed vision/text embeddings.
    pub fn position_embeds(&self, embeds: &Array, offset: i32) -> Result<Array> {
        let sequence = embeds.shape()[1];
        if offset < 0 || offset + sequence > self.cfg.positions {
            return Err(Error::Msg(
                "gpt_bigcode: multimodal prompt exceeds 8192 positions".into(),
            ));
        }
        let positions: Vec<i32> = (offset..offset + sequence).collect();
        let ids = Array::from_slice(&positions, &[1, sequence]);
        Ok(add(embeds, &self.position_embedding.rows(&ids)?)?)
    }

    /// A fresh MQA cache for this decoder.
    pub fn cache(&self) -> ContiguousKvCache {
        ContiguousKvCache::new(self.cfg.layers)
    }
}

impl Decode for GptBigCode {
    fn make_cache(&self) -> Box<dyn KvCache> {
        Box::new(self.cache())
    }

    fn step(&self, ids: &Array, cache: &mut dyn KvCache, offset: i32) -> Result<Array> {
        let embeds = self.embed_at(ids, offset)?;
        self.logits_from_embeds(&embeds, cache)
    }
}

struct GptBigCodeLayer {
    ln_1_weight: Array,
    ln_1_bias: Array,
    attn: GptBigCodeAttention,
    ln_2_weight: Array,
    ln_2_bias: Array,
    fc: Projection,
    proj: Projection,
}

impl GptBigCodeLayer {
    fn from_weights(w: &Weights, prefix: &str, cfg: GptBigCodeConfig) -> Result<Self> {
        let key = |suffix: &str| format!("{prefix}.{suffix}");
        Ok(Self {
            ln_1_weight: w.require(&key("ln_1.weight"))?.clone(),
            ln_1_bias: w.require(&key("ln_1.bias"))?.clone(),
            attn: GptBigCodeAttention::from_weights(w, &key("attn"), cfg)?,
            ln_2_weight: w.require(&key("ln_2.weight"))?.clone(),
            ln_2_bias: w.require(&key("ln_2.bias"))?.clone(),
            fc: Projection::from_named(
                w,
                &key("mlp.c_fc.weight"),
                Some(w.require(&key("mlp.c_fc.bias"))?.clone()),
                None,
            )?,
            proj: Projection::from_named(
                w,
                &key("mlp.c_proj.weight"),
                Some(w.require(&key("mlp.c_proj.bias"))?.clone()),
                None,
            )?,
        })
    }

    fn forward(&self, hidden: &Array, cache: &mut dyn KvCache, index: usize) -> Result<Array> {
        let normed = layer_norm(hidden, Some(&self.ln_1_weight), Some(&self.ln_1_bias), 1e-5)?;
        let attended = self.attn.forward(&normed, cache, index)?;
        let hidden = add(hidden, &attended)?;
        let normed = layer_norm(
            &hidden,
            Some(&self.ln_2_weight),
            Some(&self.ln_2_bias),
            1e-5,
        )?;
        // The published StarVector safetensors store every GPTBigCode projection in ordinary
        // `[out, in]` layout, matching the shared linear helper.
        let mlp = self.fc.forward_with_dense(&normed, linear_batched_gemv)?;
        let mlp = gelu_tanh(
            &mlp,
            crate::primitives::activation::ActivationRole::LlmDecode,
        )?;
        let mlp = self.proj.forward_with_dense(&mlp, linear_batched_gemv)?;
        Ok(add(&hidden, &mlp)?)
    }
}

struct GptBigCodeAttention {
    qkv: Projection,
    out: Projection,
    cfg: GptBigCodeConfig,
}

impl GptBigCodeAttention {
    fn from_weights(w: &Weights, prefix: &str, cfg: GptBigCodeConfig) -> Result<Self> {
        Ok(Self {
            qkv: Projection::from_named(
                w,
                &format!("{prefix}.c_attn.weight"),
                Some(w.require(&format!("{prefix}.c_attn.bias"))?.clone()),
                None,
            )?,
            out: Projection::from_named(
                w,
                &format!("{prefix}.c_proj.weight"),
                Some(w.require(&format!("{prefix}.c_proj.bias"))?.clone()),
                None,
            )?,
            cfg,
        })
    }

    fn forward(&self, hidden: &Array, cache: &mut dyn KvCache, index: usize) -> Result<Array> {
        let shape = hidden.shape();
        let (batch, sequence) = (shape[0], shape[1]);
        let qkv = self.qkv.forward_with_dense(hidden, linear_batched_gemv)?;
        let head_dim = self.cfg.head_dim();
        // StarCoderBase-1B is `multi_query=true`: one K and one V head.
        let parts = split_sections(
            &qkv,
            &[self.cfg.hidden_size, self.cfg.hidden_size + head_dim],
            2,
        )?;
        let query = parts[0]
            .reshape(&[batch, sequence, self.cfg.heads, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let key = parts[1]
            .reshape(&[batch, sequence, 1, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let value = parts[2]
            .reshape(&[batch, sequence, 1, head_dim])?
            .transpose_axes(&[0, 2, 1, 3])?;
        let (keys, values) = cache.update(index, &key, &value)?;
        let attended = sdpa_causal(&query, &keys, &values, 1.0 / (head_dim as f32).sqrt())?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[batch, sequence, self.cfg.hidden_size])?;
        self.out.forward_with_dense(&attended, linear_batched_gemv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    use mlx_rs::{with_new_default_stream, Stream};

    use crate::decode::{generate, GenerationConfig};
    use crate::primitives::input_ids;
    use crate::primitives::sampler::SamplingParams;
    use crate::CancelFlag;

    fn put(map: &mut HashMap<String, Array>, key: &str, values: &[f32], shape: &[i32]) {
        map.insert(key.into(), Array::from_slice(values, shape));
    }

    #[test]
    fn batched_gemv_projection_preserves_matrix_dimensions_rows_and_decode() {
        with_new_default_stream(Stream::cpu(), || {
            let x = Array::from_slice(
                &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -1.0, 0.5, 2.0, -3.0, 0.0, 0.0],
                &[2, 3, 2],
            );
            let weight = Array::from_slice(&[1.0, 10.0, -2.0, 0.5, 0.25, -4.0], &[3, 2]);
            let bias = Array::from_slice(&[0.5, -1.0, 2.0], &[3]);

            let projected = linear_batched_gemv(&x, &weight, Some(&bias)).unwrap();
            assert_eq!(projected.shape(), &[2, 3, 3]);
            assert_eq!(
                projected.as_slice::<f32>(),
                &[
                    21.5, -2.0, -5.75, 43.5, -5.0, -13.25, 65.5, -8.0, -20.75, 4.5, 1.25, -0.25,
                    -27.5, -6.5, 14.5, 0.5, -1.0, 2.0,
                ]
            );

            let decode = Array::from_slice(&[1.0, 2.0], &[1, 1, 2]);
            let actual = linear_batched_gemv(&decode, &weight, Some(&bias)).unwrap();
            let reference = linear(&decode, &weight, Some(&bias)).unwrap();
            assert_eq!(actual.shape(), &[1, 1, 3]);
            assert_eq!(actual.as_slice::<f32>(), reference.as_slice::<f32>());

            // `sequence == 1` is not sufficient to use the ordinary linear path when batch > 1:
            // every batch item is still an independent row that must retain the GEMV shape.
            let batched_decode = Array::from_slice(&[-1.0, 0.5, 2.0, -3.0], &[2, 1, 2]);
            let projected = linear_batched_gemv(&batched_decode, &weight, Some(&bias)).unwrap();
            assert_eq!(projected.shape(), &[2, 1, 3]);
            assert_eq!(
                projected.as_slice::<f32>(),
                &[4.5, 1.25, -0.25, -27.5, -6.5, 14.5]
            );
        });
    }

    /// A tiny shape-valid GPTBigCode checkpoint. It is intentionally not StarVector-sized: this
    /// fixture proves the native learned-position + MQA decode path without allocating real weights.
    fn tiny_decoder() -> GptBigCode {
        let cfg = GptBigCodeConfig {
            vocab_size: 3,
            hidden_size: 4,
            layers: 1,
            heads: 2,
            positions: 8,
        };
        let mut map = HashMap::new();
        let prefix = "fixture";
        put(
            &mut map,
            "fixture.transformer.wte.weight",
            &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            &[3, 4],
        );
        put(
            &mut map,
            "fixture.transformer.wpe.weight",
            &[0.0; 32],
            &[8, 4],
        );
        for key in [
            "fixture.transformer.h.0.ln_1.weight",
            "fixture.transformer.h.0.ln_2.weight",
            "fixture.transformer.ln_f.weight",
        ] {
            put(&mut map, key, &[1.0; 4], &[4]);
        }
        for key in [
            "fixture.transformer.h.0.ln_1.bias",
            "fixture.transformer.h.0.ln_2.bias",
            "fixture.transformer.ln_f.bias",
        ] {
            put(&mut map, key, &[0.0; 4], &[4]);
        }
        // Q is 4 wide and K/V are one 2-wide MQA head each: 8 total output rows in the
        // checkpoint's published `[out, in]` projection layout.
        put(
            &mut map,
            "fixture.transformer.h.0.attn.c_attn.weight",
            &[0.0; 32],
            &[8, 4],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.attn.c_attn.bias",
            &[0.0; 8],
            &[8],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.attn.c_proj.weight",
            &[0.0; 16],
            &[4, 4],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.attn.c_proj.bias",
            &[0.0; 4],
            &[4],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.mlp.c_fc.weight",
            &[0.0; 32],
            &[8, 4],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.mlp.c_fc.bias",
            &[0.0; 8],
            &[8],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.mlp.c_proj.weight",
            &[0.0; 32],
            &[4, 8],
        );
        put(
            &mut map,
            "fixture.transformer.h.0.mlp.c_proj.bias",
            &[0.0; 4],
            &[4],
        );
        GptBigCode::from_weights(&Weights::from_map(map), prefix, cfg).unwrap()
    }

    /// sc-24446 parity gate: StarVector-1B's GPTBigCode decoder switches its tanh-GELU MLP to
    /// the activation dtype; on a random BF16 fixture its logits stay within the gate's budget of
    /// the `f32` path and its greedy tokens agree ([`crate::primitives::activation::parity`]).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn geglu_activation_dtype_parity() {
        use crate::primitives::activation::parity::{assert_geglu_parity, random_bf16};
        let (v, h, layers, heads, positions) = (64, 64, 2, 4, 64);
        let kv = 2 * (h / heads);
        let mut shapes: Vec<(String, Vec<i32>)> = vec![
            ("p.transformer.wte.weight".into(), vec![v, h]),
            ("p.transformer.wpe.weight".into(), vec![positions, h]),
            ("p.transformer.ln_f.weight".into(), vec![h]),
            ("p.transformer.ln_f.bias".into(), vec![h]),
        ];
        for i in 0..layers {
            let l = |s: &str| format!("p.transformer.h.{i}.{s}");
            for (key, shape) in [
                ("ln_1.weight", vec![h]),
                ("ln_1.bias", vec![h]),
                ("ln_2.weight", vec![h]),
                ("ln_2.bias", vec![h]),
                ("attn.c_attn.weight", vec![h + kv, h]),
                ("attn.c_attn.bias", vec![h + kv]),
                ("attn.c_proj.weight", vec![h, h]),
                ("attn.c_proj.bias", vec![h]),
                ("mlp.c_fc.weight", vec![4 * h, h]),
                ("mlp.c_fc.bias", vec![4 * h]),
                ("mlp.c_proj.weight", vec![h, 4 * h]),
                ("mlp.c_proj.bias", vec![h]),
            ] {
                shapes.push((l(key), shape));
            }
        }
        let cfg = GptBigCodeConfig {
            vocab_size: v,
            hidden_size: h,
            layers: layers as usize,
            heads,
            positions,
        };
        let model = GptBigCode::from_weights(
            &Weights::from_map(random_bf16(&shapes, 0x2444_6601)),
            "p",
            cfg,
        )
        .unwrap();
        let report = assert_geglu_parity("gpt_bigcode", &model, &[3, 17, 5, 40, 9], 16);
        eprintln!("gpt_bigcode GeGLU parity: {report:?}");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::gpt_bigcode::tests::geglu_activation_dtype_parity");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiny_decoder_loads_and_projects_with_tied_token_embeddings() {
        let model = tiny_decoder();
        let mut cache = model.cache();
        let logits = model
            .logits_from_embeds(&model.embed_at(&input_ids(&[1]), 0).unwrap(), &mut cache)
            .unwrap();
        assert_eq!(logits.shape(), &[1, 3]);
        let logits = logits.as_slice::<f32>();
        assert!(logits[1] > logits[0]);
        assert!(logits[1] > logits[2]);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::gpt_bigcode::tests::tiny_decoder_loads_and_projects_with_tied_token_embeddings");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn tiny_mqa_greedy_decode_is_deterministic_and_bounded() {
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
        assert_eq!(first.tokens.len(), 3);
        assert_eq!(first_events, second_events);

        // A prefill exposes only the last position logits and uses the same cache geometry as the
        // one-token continuation loop above.
        let mut cache = model.cache();
        assert_eq!(
            model
                .logits_from_embeds(&model.embed_at(&input_ids(&[1]), 0).unwrap(), &mut cache)
                .unwrap()
                .shape(),
            &[1, 3]
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED models::gpt_bigcode::tests::tiny_mqa_greedy_decode_is_deterministic_and_bounded");
    }
}
