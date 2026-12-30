//! Recompute one layer and one attention score tile at a time. No inference
//! cache, graph capture, mutable weight merge or detached serving transpose.
use super::*;
use candle_core::backprop::GradStore;
use std::ops::Range;

impl shared::TrainingHead for Trainer {
    fn vocab(&self) -> usize {
        self.model.cfg.vocab_size as usize
    }
    fn project(&self, h: &Tensor) -> Result<Tensor> {
        let logits = __model_proof_output!(self.model.project_logits(h))?;
        #[cfg(test)]
        {
            if let Some(audit) = &self.audit {
                audit.borrow_mut().projection(&logits)?;
            }
            if self.cancel_after_head {
                self.cancel.cancel();
            }
        }
        Ok(logits)
    }
    fn chunk_gradient(&self, grads: &GradStore, hidden: &Var) -> Result<Tensor> {
        required(grads, hidden)
    }
    fn check_chunk(&self) -> Result<()> {
        Ok(self.cancel.check("Glimmer language head")?)
    }
}

pub(super) struct Boundaries {
    pub inputs: Vec<Tensor>,
    pub output: Tensor,
    rope: RopeTables,
}

type Qkv = (Tensor, Tensor, Tensor);

// The independent differentiable decoder uses 128 query rows per tile.
// Keep the larger ordinary prefill tile in the training memory estimate.
const TRAINING_QUERY_TILE: usize = 128;

/// Sliding layers need exactly W-1 keys preceding the first query in a tile.
fn key_span(query: &Range<usize>, window: Option<i32>) -> Range<usize> {
    let start = window.map_or(0, |w| query.start.saturating_sub(w as usize - 1));
    start..query.end
}

fn tiles(tokens: usize) -> impl DoubleEndedIterator<Item = Range<usize>> {
    (0..tokens)
        .step_by(TRAINING_QUERY_TILE)
        .map(move |start| start..(start + TRAINING_QUERY_TILE).min(tokens))
}

/// One batch is admitted by the trainer. Pack query rows in token-major
/// order within each KV head, matching the teacher's batched matmuls.
fn group_queries(input: &Tensor, kv: usize) -> Result<Tensor> {
    let (batch, heads, rows, dim) = input.dims4()?;
    if batch != 1 || kv == 0 || !heads.is_multiple_of(kv) {
        return Err(invalid("invalid Glimmer training attention shape"));
    }
    Ok(input
        .squeeze(0)?
        .transpose(0, 1)?
        .reshape((rows, kv, heads / kv, dim))?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((kv, rows * (heads / kv), dim))?
        .to_dtype(DType::F32)?)
}

fn restore_queries(input: &Tensor, rows: usize) -> Result<Tensor> {
    let (kv, grouped_rows, dim) = input.dims3()?;
    let groups = grouped_rows / rows;
    Ok(input
        .reshape((kv, rows, groups, dim))?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((rows, kv * groups, dim))?
        .transpose(0, 1)?
        .unsqueeze(0)?)
}

/// Recompute precisely one query/key span. Unlike the serving attention
/// route, this owns the probability tensor for the explicit native
/// softmax adjoint and uses the same grouping and absolute mask as training.
struct AttentionTile {
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    probabilities: Tensor,
    blocked: Tensor,
    rows: usize,
    scale: f64,
}

impl AttentionTile {
    fn new(
        qkv: &Qkv,
        query: &Range<usize>,
        keys: &Range<usize>,
        window: Option<i32>,
        scale: f32,
    ) -> Result<Self> {
        let (_, heads, _, _) = qkv.0.dims4()?;
        let kv = qkv.1.dim(1)?;
        let rows = query.len();
        let length = keys.len();
        let queries = group_queries(&qkv.0.narrow(2, query.start, rows)?, kv)?;
        let key_or_value = |x: &Tensor| -> Result<Tensor> {
            Ok(x.narrow(2, keys.start, length)?
                .squeeze(0)?
                .to_dtype(DType::F32)?)
        };
        let key = key_or_value(&qkv.1)?;
        let values = key_or_value(&qkv.2)?;
        let scale = f64::from(scale);
        let scores = (queries.matmul(&key.transpose(1, 2)?)? * scale)?;
        let mask: Vec<u8> = query
            .clone()
            .flat_map(|q| {
                keys.clone().map(move |k| {
                    u8::from(k > q || window.is_some_and(|w| q.saturating_sub(k) >= w as usize))
                })
            })
            .collect();
        let blocked = Tensor::from_vec(mask, (1, rows, 1, length), scores.device())?
            .broadcast_as((kv, rows, heads / kv, length))?
            .contiguous()?
            .reshape(scores.shape())?;
        let neg_inf =
            Tensor::new(f32::NEG_INFINITY, scores.device())?.broadcast_as(scores.shape())?;
        let masked = blocked.where_cond(&neg_inf, &scores)?;
        let probabilities =
            candle_layers::attention::AttentionOp::glimmer_softmax(&masked.contiguous()?)?;
        #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
        {
            super::forward::tile(rows, "scores", &masked);
            super::forward::tile(rows, "prob", &probabilities);
        }
        #[cfg(feature = "model-inference-proof")]
        {
            use core_llm::math_record::{note, PROBABILITIES, SCORES};
            note(SCORES, None, masked.dtype());
            let kernel = "candle_quant_kernels::glimmer_softmax";
            note(PROBABILITIES, Some(kernel), probabilities.dtype());
        }
        Ok(Self {
            queries,
            keys: key,
            values,
            probabilities,
            blocked,
            rows,
            scale,
        })
    }

    fn forward(&self, dtype: DType) -> Result<Tensor> {
        let product = self.probabilities.matmul(&self.values)?;
        #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
        super::forward::tile(self.rows, "pv", &product);
        Ok(restore_queries(&product, self.rows)?.to_dtype(dtype)?)
    }

    fn vjp(&self, cot: &Tensor, dtype: DType) -> Result<Qkv> {
        let dy = group_queries(cot, self.keys.dim(0)?)?;
        let dv = self.probabilities.transpose(1, 2)?.matmul(&dy)?;
        let dp = dy.matmul(&self.values.transpose(1, 2)?)?;
        // The native CUDA softmax adjoint uses its saved probabilities:
        // materialize the weighted gradient, reduce it, then subtract.
        let weighted = (&dp * &self.probabilities)?;
        let sum = weighted.sum_keepdim(candle_core::D::Minus1)?;
        let score_grad = (&weighted - self.probabilities.broadcast_mul(&sum)?)?;
        let zero = Tensor::new(0f32, score_grad.device())?.broadcast_as(score_grad.shape())?;
        let score_grad = (self.blocked.where_cond(&zero, &score_grad)? * self.scale)?;
        let dq = score_grad.matmul(&self.keys)?;
        let dk = score_grad.transpose(1, 2)?.matmul(&self.queries)?;
        // Each tile crosses the original BF16 Q/K/V inputs before its
        // overlapping key/value gradients can accumulate with other tiles.
        Ok((
            restore_queries(&dq, self.rows)?.to_dtype(dtype)?,
            dk.unsqueeze(0)?.to_dtype(dtype)?,
            dv.unsqueeze(0)?.to_dtype(dtype)?,
        ))
    }
}

fn required(grads: &GradStore, x: &Tensor) -> Result<Tensor> {
    grads
        .get(x)
        .map(Tensor::detach)
        .ok_or_else(|| invalid("disconnected Glimmer gradient"))
}

fn dot(out: &Tensor, cot: &Tensor) -> Result<Tensor> {
    Ok((out.to_dtype(DType::F32)? * cot.detach().to_dtype(DType::F32)?)?.sum_all()?)
}

/// Recompute tiles in reverse order. The reference slices BF16 operands
/// before widening for the matmul. Its per-tile K/V adjoints are narrowed
/// before accumulation into the shared tensors, including at a window wrap.
fn attention_adjoint(
    qkv: &Qkv,
    cot: &Tensor,
    window: Option<i32>,
    scale: f32,
    cancel: &TrainingCancelFlag,
) -> Result<Qkv> {
    let leaves = (qkv.0.detach(), qkv.1.detach(), qkv.2.detach());
    let dtype = leaves.0.dtype();
    let mut sums = [
        leaves.0.zeros_like()?,
        leaves.1.zeros_like()?,
        leaves.2.zeros_like()?,
    ];
    for span in tiles(leaves.0.dim(2)?).rev() {
        cancel.check("Glimmer attention replay")?;
        let dy = cot.narrow(2, span.start, span.len())?;
        let keys = key_span(&span, window);
        let tile = AttentionTile::new(&leaves, &span, &keys, window, scale)?;
        let (dq, dk, dv) = tile.vjp(&dy, dtype)?;
        for (sum, (grad, offset)) in
            sums.iter_mut()
                .zip([(dq, span.start), (dk, keys.start), (dv, keys.start)])
        {
            let grad = (&sum.narrow(2, offset, grad.dim(2)?)? + grad)?.contiguous()?;
            sum.slice_set(&grad, 2, offset)?;
        }
    }
    let [dq, dk, dv] = sums;
    Ok((dq, dk, dv))
}

fn attention_vjp(
    a: &LlamaAttention,
    qkv: &Qkv,
    cot: &Tensor,
    cancel: &TrainingCancelFlag,
) -> Result<Tensor> {
    let (dq, dk, dv) = attention_adjoint(qkv, cot, a.sliding_window, a.scale, cancel)?;
    Ok(((dot(&qkv.0, &dq)? + dot(&qkv.1, &dk)?)? + dot(&qkv.2, &dv)?)?)
}

impl Trainer {
    fn layer(&self, index: usize, tracked: bool, reference: bool) -> Result<LlamaLayer> {
        let Stack::Resident(layers) = &self.model.stack else {
            return Err(invalid("resident Glimmer layers required"));
        };
        // Same-device Tensor::to_device only clones the immutable handles.
        let mut layer = layers[index].copy_to_device(&self.model.device)?;
        #[cfg(test)]
        let (attn, mlp) = if self.base.is_none() {
            layer.glimmer_slots_for_audit()?
        } else {
            let h = self.model.cfg.hidden_size as usize;
            let inter = self.model.cfg.intermediate_size as usize;
            let q = (self.model.cfg.num_heads * self.model.cfg.head_dim) as usize;
            let kv = (self.model.cfg.num_kv_heads * self.model.cfg.head_dim) as usize;
            layer.glimmer_slots_for_dims(q, kv, h, inter)?
        };
        #[cfg(not(test))]
        let (attn, mlp) = {
            let h = self.model.cfg.hidden_size as usize;
            let inter = self.model.cfg.intermediate_size as usize;
            let q = (self.model.cfg.num_heads * self.model.cfg.head_dim) as usize;
            let kv = (self.model.cfg.num_kv_heads * self.model.cfg.head_dim) as usize;
            layer.glimmer_slots_for_dims(q, kv, h, inter)?
        };
        if !reference {
            let pairs = self.targets.iter().filter(|t| t.layer == index).map(|t| {
                (
                    t.projection,
                    self.params[&t.lora_a_key].as_tensor(),
                    self.params[&t.lora_b_key].as_tensor(),
                    t.scale,
                )
            });
            *attn = glimmer_lora::Layer::for_replay(pairs, tracked)?;
            *mlp = attn.clone();
        }
        Ok(layer)
    }

    fn attention(&self, a: &LlamaAttention, qkv: &Qkv) -> Result<Tensor> {
        let detached = (qkv.0.detach(), qkv.1.detach(), qkv.2.detach());
        let mut out = Vec::new();
        for span in tiles(qkv.0.dim(2)?) {
            self.cancel.check("Glimmer attention")?;
            let keys = key_span(&span, a.sliding_window);
            let tile = AttentionTile::new(&detached, &span, &keys, a.sliding_window, a.scale)?;
            out.push(tile.forward(qkv.0.dtype())?);
        }
        Ok(Tensor::cat(&out, 2)?)
    }

    pub(super) fn stash(&self, ids: &[u32], reference: bool) -> Result<Boundaries> {
        self.cancel.check("Glimmer embeddings")?;
        let tokens = ids.len();
        if tokens == 0 || tokens >= self.job.max_seq_len {
            return Err(invalid("Glimmer sequence outside admitted length"));
        }
        let ids = Tensor::from_slice(ids, (1, tokens), &self.model.device)?;
        let mut h = self.model.embed(&ids)?.detach();
        #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
        super::forward::boundary(0, reference, tokens, &h);
        let rope = self.model.rope_tables_seq(tokens as i32, 0)?;
        let (cos, sin) = &rope.primary;
        #[cfg(feature = "model-inference-proof")]
        {
            use core_llm::math_record::{self as math, ROPE_COS, ROPE_SIN};
            math::note(ROPE_COS, None, cos.dtype());
            math::note(ROPE_SIN, None, sin.dtype());
            math::rope(|| -> Result<_> {
                let host = |x: &Tensor| -> Result<Vec<f32>> {
                    Ok(x.to_dtype(DType::F32)?.flatten_all()?.to_vec1()?)
                };
                Ok([host(cos)?, host(sin)?])
            })?;
        }
        let mut inputs = Vec::new();
        for i in 0..self.model.cfg.num_layers {
            self.cancel.check("Glimmer forward layer")?;
            let layer = self.layer(i, false, reference)?;
            let Attention::Gqa(a) = &layer.attn else {
                return Err(invalid("expected GQA"));
            };
            let x = layer.norm(&h, &layer.input_ln, layer.eps)?;
            let attended = self.attention(a, &a.project(&x, cos, sin)?)?;
            let next = layer.combine_ffn(&h, &a.output(&x, &attended)?)?.detach();
            #[cfg(all(test, feature = "model-inference-proof", feature = "cuda"))]
            {
                super::forward::projections(&self.model, a, &x);
                super::forward::boundary(i + 1, reference, tokens, &next);
            }
            if !reference {
                inputs.push(h);
            }
            h = next;
        }
        shared::trim_cuda_mem_pool(&self.model.device);
        Ok(Boundaries {
            inputs,
            output: h,
            rope,
        })
    }

    /// First backpropagate through MLP, O and the normalized-input gate.
    /// The attention VJP then supplies Q/K/V and the other input branch.
    /// Both paths reach the layer input, each LoRA pair belongs to one.
    pub(super) fn backward(
        &self,
        states: Boundaries,
        mut cot: Tensor,
        accum: &mut Gradients,
        scale: f64,
    ) -> Result<()> {
        let Boundaries {
            inputs,
            output,
            rope,
        } = states;
        drop(output);
        let (cos, sin) = &rope.primary;
        for (i, input) in inputs.into_iter().enumerate().rev() {
            self.cancel.check("Glimmer reverse layer")?;
            let layer = self.layer(i, true, false)?;
            let Attention::Gqa(a) = &layer.attn else {
                return Err(invalid("expected GQA"));
            };
            let h = Var::from_tensor(&input)?;
            let normed = layer.norm(&h, &layer.input_ln, layer.eps)?;
            let x = Var::from_tensor(&normed.detach())?;
            let qkv = a.project(&x, cos, sin)?;
            let attended = Var::from_tensor(&self.attention(a, &qkv)?)?;
            let direct = {
                let out = layer.combine_ffn(&h, &a.output(&x, &attended)?)?;
                dot(&out, &cot)?.backward()?
            };
            let dy = required(&direct, &attended)?;
            let projected = attention_vjp(a, &qkv, &dy, &self.cancel)?.backward()?;
            // Join the gate and Q/K/V derivatives before differentiating
            // the common FP32 norm once, then add the BF16 residual path.
            let dx = (required(&direct, &x)? + required(&projected, &x)?)?;
            let norm_grads = dot(&normed, &dx)?.backward()?;
            cot = (required(&direct, &h)? + required(&norm_grads, &h)?)?.detach();
            for t in self.targets.iter().filter(|t| t.layer == i) {
                let grads = match t.projection {
                    Target::SelfAttnQProj | Target::SelfAttnKProj | Target::SelfAttnVProj => {
                        &projected
                    }
                    _ => &direct,
                };
                for key in [&t.lora_a_key, &t.lora_b_key] {
                    let grad = required(grads, &self.params[key])?;
                    let value = (grad.to_dtype(DType::F32)? * scale)?.detach();
                    let sum = match accum.remove(key) {
                        None => value,
                        Some(prev) => (prev + value)?.detach(),
                    };
                    accum.insert(key.clone(), sum);
                }
            }
            drop((
                direct, projected, qkv, x, attended, layer, normed, norm_grads,
            ));
            shared::trim_cuda_mem_pool(&self.model.device);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Synthetic CPU tensors. BF16 activations must still record FP32 math.
    #[cfg(feature = "model-inference-proof")]
    #[test]
    fn bf16_activations_record_fp32_norm_attention_and_lora() -> Result<()> {
        use core_llm::math_record as math;
        let device = Device::Cpu;
        let x = Tensor::ones((1, 2, 4), DType::BF16, &device)?;
        math::begin();
        let unit = Tensor::ones(4, DType::F32, &device)?;
        super::super::super::glimmer_rms::apply(&x, &unit, 1e-6)?;
        let q = Tensor::zeros((1, 2, 2, 1), DType::BF16, &device)?;
        AttentionTile::new(&(q.clone(), q.clone(), q), &(0..2), &(0..2), None, 1.)?;
        let (a, b) = (
            Tensor::ones((4, 1), DType::F32, &device)?,
            Tensor::ones((1, 4), DType::F32, &device)?,
        );
        candle_layers::adapt::add_peft_lora_with_residual(&x, &x, &a, &b, 1.)?;
        let record = math::finish();
        let sites: Vec<_> = record.sites.keys().map(|(site, ..)| *site).collect();
        assert_eq!(
            sites,
            [
                math::PROBABILITIES,
                math::SCORES,
                math::LORA_PRODUCT,
                math::LORA_RESIDUAL,
                math::NORM
            ]
        );
        assert!(record.sites.keys().all(|(_, _, dtype)| dtype == "f32"));
        assert!(record.sites.values().all(|&count| count == 1));
        Ok(())
    }

    #[test]
    fn causal_tiles_preserve_absolute_positions_across_the_window() {
        assert_eq!(tiles(169).collect::<Vec<_>>(), [0..128, 128..169]);
        for n in [1, TRAINING_QUERY_TILE + 1, 2048, 2049, 4127] {
            let mut covered = 0;
            for span in tiles(n) {
                assert_eq!(span.start, covered);
                covered = span.end;
                assert!(span.len() <= TRAINING_QUERY_TILE);
                assert_eq!(key_span(&span, None), 0..span.end);
                let keys = key_span(&span, Some(2048));
                assert_eq!(keys.end, span.end);
                assert!(keys.len() <= 2047 + TRAINING_QUERY_TILE);
                for pos in span.clone() {
                    let first = (pos + 1).saturating_sub(2048);
                    assert!(keys.contains(&first));
                    assert_eq!(keys.end - span.len() + pos - span.start, pos);
                }
            }
            assert_eq!(covered, n);
        }
    }
}

/// Called only by the dedicated ignored native numerical training proof.
#[cfg(test)]
pub(super) fn verify_attention_witnesses(device: &Device) -> Result<()> {
    assert!(device.is_cuda());
    attention_witnesses::verify(device)
}

#[cfg(test)]
mod attention_witnesses {
    use super::*;

    pub(super) fn verify(device: &Device) -> Result<()> {
        groups_tokens_inside_each_kv_head(device)?;
        masks_absolute_prefix_and_accumulates_grouped_values(device)?;
        backpropagates_saved_probabilities(device)?;
        rounds_each_tile_before_overlapping_value_adjoint(device)
    }

    fn groups_tokens_inside_each_kv_head(device: &Device) -> Result<()> {
        let inputs = Tensor::from_vec(
            (0..12).map(|i| i as f32).collect::<Vec<_>>(),
            (1, 4, 3, 1),
            device,
        )?
        .to_dtype(DType::BF16)?;
        let grouped = group_queries(&inputs, 2)?;
        assert_eq!(
            grouped.flatten_all()?.to_vec1::<f32>()?,
            [0., 3., 1., 4., 2., 5., 6., 9., 7., 10., 8., 11.]
        );
        let original = restore_queries(&grouped, 3)?;
        assert_eq!(
            original.flatten_all()?.to_vec1::<f32>()?,
            (0..12).map(|i| i as f32).collect::<Vec<_>>()
        );
        Ok(())
    }

    fn masks_absolute_prefix_and_accumulates_grouped_values(device: &Device) -> Result<()> {
        let q = Tensor::zeros((1, 4, 4, 1), DType::BF16, device)?;
        let k = Tensor::zeros((1, 2, 4, 1), DType::BF16, device)?;
        let v = Tensor::from_slice(&[0f32, 2., 4., 8., 0., 10., 20., 40.], (1, 2, 4, 1), device)?
            .to_dtype(DType::BF16)?;
        let tile = AttentionTile::new(&(q, k, v), &(2..4), &(1..4), Some(2), 1.)?;
        let output = tile.forward(DType::BF16)?;
        let values = |x: &Tensor| x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
        assert_eq!(values(&output)?, [3., 6., 3., 6., 15., 30., 15., 30.]);
        let (dq, dk, dv) = tile.vjp(&output.ones_like()?, DType::BF16)?;
        assert_eq!(values(&dq)?, [0.; 8]);
        assert_eq!(values(&dk)?, [0.; 6]);
        assert_eq!(values(&dv)?, [1., 2., 1., 1., 2., 1.]);
        Ok(())
    }

    fn backpropagates_saved_probabilities(device: &Device) -> Result<()> {
        let operand = |values: &[f32]| {
            Tensor::from_slice(values, (1, 1, values.len() / 2, 2), device)?.to_dtype(DType::BF16)
        };
        let q = operand(&[0., 0., 1., 0.])?;
        let k = operand(&[1., 1., 1., 3.])?;
        let v = operand(&[2., 0., 4., 0.])?;
        let tile = AttentionTile::new(&(q, k, v), &(1..2), &(0..2), None, 1.)?;
        let (dq, dk, dv) = tile.vjp(&operand(&[1., 0.])?, DType::BF16)?;
        let values = |x: &Tensor| x.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>();
        assert_eq!(values(&dq)?, [0., 1.]);
        assert_eq!(values(&dk)?, [-0.5, 0., 0.5, 0.]);
        assert_eq!(values(&dv)?, [0.5, 0., 0.5, 0.]);
        Ok(())
    }

    fn rounds_each_tile_before_overlapping_value_adjoint(device: &Device) -> Result<()> {
        // Row 2 supplies 1/3 for key zero. Row 128 supplies 1/1024.
        // Rounding each tile to BF16 before adding gives 0.3359375,
        // whereas adding both unrounded FP32 contributions gives 0.333984375.
        let z = Tensor::zeros((1, 1, 129, 1), DType::BF16, device)?;
        let mut values = vec![0f32; 129];
        values[2] = 1.;
        values[128] = 129. / 1024.;
        let dy = Tensor::from_vec(values, (1, 1, 129, 1), device)?.to_dtype(DType::BF16)?;
        let (_, _, dv) = attention_adjoint(
            &(z.clone(), z.clone(), z),
            &dy,
            None,
            1.,
            &TrainingCancelFlag::new(),
        )?;
        assert_eq!(dv.dtype(), DType::BF16);
        let dv = dv.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(dv[0..3], [0.3359375; 3]);
        assert_eq!(dv[3..], [1. / 1024.; 126]);
        Ok(())
    }
}
