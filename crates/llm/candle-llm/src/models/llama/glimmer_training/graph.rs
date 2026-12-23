//! Recompute one layer and one attention score tile at a time. No inference
//! cache, graph capture, mutable weight merge or detached serving transpose.
use super::*;
use crate::primitives::attention::sdpa_gqa_f32;
use candle_core::backprop::GradStore;
use std::ops::Range;

impl shared::TrainingHead for Trainer {
    fn vocab(&self) -> usize {
        g::VOCAB_SIZE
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

/// The primitive aligns the causal diagonal to the right edge of the keys.
/// Sliding layers need exactly W-1 keys preceding the first query in a tile.
fn key_span(query: &Range<usize>, window: Option<i32>) -> Range<usize> {
    let start = window.map_or(0, |w| query.start.saturating_sub(w as usize - 1));
    start..query.end
}

fn tiles(tokens: usize) -> impl Iterator<Item = Range<usize>> {
    (0..tokens)
        .step_by(GLIMMER_BLOCK)
        .map(move |start| start..(start + GLIMMER_BLOCK).min(tokens))
}

fn tile(a: &LlamaAttention, qkv: &Qkv, query: Range<usize>) -> Result<Tensor> {
    let keys = key_span(&query, a.sliding_window);
    let mask = match a.sliding_window {
        Some(window) => AttnMask::SlidingCausal { window },
        None => AttnMask::Causal,
    };
    Ok(sdpa_gqa_f32(
        &qkv.0.narrow(2, query.start, query.len())?,
        &qkv.1.narrow(2, keys.start, keys.len())?,
        &qkv.2.narrow(2, keys.start, keys.len())?,
        a.scale,
        mask,
    )?)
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

/// Each tile owns a fresh score graph. Sum overlapping K/V contributions
/// in FP32 before crossing the single BF16 projection boundary. The narrow
/// VJP restores absolute offsets, including at the first window wrap.
fn attention_vjp(
    a: &LlamaAttention,
    qkv: &Qkv,
    cot: &Tensor,
    cancel: &TrainingCancelFlag,
) -> Result<Tensor> {
    let leaf = |x: &Tensor| Var::from_tensor(&x.detach().to_dtype(DType::F32)?);
    let (q, k, v) = (leaf(&qkv.0)?, leaf(&qkv.1)?, leaf(&qkv.2)?);
    let leaves = (
        q.as_tensor().clone(),
        k.as_tensor().clone(),
        v.as_tensor().clone(),
    );
    let mut sums = [q.zeros_like()?, k.zeros_like()?, v.zeros_like()?];
    for span in tiles(q.dim(2)?) {
        cancel.check("Glimmer attention replay")?;
        let dy = cot.narrow(2, span.start, span.len())?;
        let out = tile(a, &leaves, span)?;
        let grads = dot(&out, &dy)?.backward()?;
        for (sum, x) in sums.iter_mut().zip([&q, &k, &v]) {
            *sum = (&*sum + required(&grads, x.as_tensor())?)?.detach();
        }
    }
    Ok(((dot(&qkv.0, &sums[0])? + dot(&qkv.1, &sums[1])?)? + dot(&qkv.2, &sums[2])?)?)
}

impl Trainer {
    fn layer(&self, index: usize, tracked: bool, reference: bool) -> Result<LlamaLayer> {
        let Stack::Resident(layers) = &self.model.stack else {
            return Err(invalid("resident Glimmer layers required"));
        };
        // Same-device Tensor::to_device only clones the immutable handles.
        let mut layer = layers[index].copy_to_device(&self.model.device)?;
        let (attn, mlp) = layer.glimmer_slots()?;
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
            out.push(tile(a, &detached, span)?);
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
        let rope = self.model.rope_tables_seq(tokens as i32, 0)?;
        let (cos, sin) = &rope.primary;
        let mut inputs = Vec::new();
        for i in 0..g::NUM_LAYERS {
            self.cancel.check("Glimmer forward layer")?;
            let layer = self.layer(i, false, reference)?;
            let Attention::Gqa(a) = &layer.attn else {
                return Err(invalid("expected GQA"));
            };
            let x = layer.norm(&h, &layer.input_ln, layer.eps)?;
            let attended = self.attention(a, &a.project(&x, cos, sin)?)?;
            let next = layer.combine_ffn(&h, &a.output(&x, &attended)?)?.detach();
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
    #[test]
    fn causal_tiles_preserve_absolute_positions_across_the_window() {
        for n in [1, GLIMMER_BLOCK + 1, 2048, 2049, 4127] {
            let mut covered = 0;
            for span in tiles(n) {
                assert_eq!(span.start, covered);
                covered = span.end;
                assert!(span.len() <= GLIMMER_BLOCK);
                assert_eq!(key_span(&span, None), 0..span.end);
                let keys = key_span(&span, Some(2048));
                assert_eq!(keys.end, span.end);
                assert!(keys.len() <= 2047 + GLIMMER_BLOCK);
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
