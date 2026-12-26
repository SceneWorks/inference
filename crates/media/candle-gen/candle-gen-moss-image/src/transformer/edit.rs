//! Request-owned edit graph: references evolve independently at t=0, with per-layer K/V.
use super::*;

type KeyValue = (Tensor, Tensor);
pub(crate) struct EditCache {
    keys_values: Vec<KeyValue>,
}
pub(crate) struct EditConditioning<'a> {
    pub context: &'a Tensor,
    pub references: &'a [Tensor],
    pub cache: Option<&'a EditCache>,
}

pub(super) fn silu(x: &Tensor) -> Result<Tensor> {
    // nn.SiLU has one rounding boundary, after its FP32 activation evaluation.
    Ok(candle_nn::ops::silu(&x.to_dtype(DType::F32)?)?.to_dtype(x.dtype())?)
}
pub(super) fn edit_situ(hidden: &Tensor, gate: &Tensor) -> Result<Tensor> {
    // PyTorch evaluates each sigmoid/scalar division in FP32, then rounds that operation's
    // result. Candle CPU's BF16 sigmoid rounds exp/add/reciprocal separately, and affine scalar
    // division rounds the reciprocal early. Retain the source's eager BF16 boundaries here.
    let divide = |x: &Tensor, scalar: f64| -> Result<Tensor> {
        Ok((x.to_dtype(DType::F32)? / scalar)?.to_dtype(x.dtype())?)
    };
    let sigmoid = candle_nn::ops::sigmoid(&gate.to_dtype(DType::F32)?)?.to_dtype(gate.dtype())?;
    let gated = (divide(gate, 4.)?.tanh()? * 4.)?.mul(&sigmoid)?;
    Ok(gated.mul(&(divide(hidden, 25.)?.tanh()? * 25.)?)?)
}
fn attention(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
    if let Some(out) = fused_inference_attention(q, k, v)? {
        return Ok(out);
    }
    let (b, h, rows, _) = q.dims4()?;
    let block =
        eager_attention_budget().query_block_rows((b * h * k.dim(2)?) as u64, rows as u64) as usize;
    if block >= rows {
        return AttentionOp::attend_bhsd_bf16_rounded(q, k, v);
    }
    // Every query row is scored and normalized alone, so splitting them only bounds memory.
    let blocks = (0..rows)
        .step_by(block)
        .map(|start| {
            let q = q.narrow(2, start, block.min(rows - start))?;
            AttentionOp::attend_bhsd_bf16_rounded(&q, k, v)
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Tensor::cat(&blocks, 2)?)
}
/// Score elements one materialized edit attention call holds at most. Only a device without the
/// fused kernel materializes them, at [`crate::memory_strategy::edit_attention_bytes`]' price.
fn eager_attention_budget() -> candle_gen::attention::AttentionBudget {
    candle_gen::attention::attention_budget_from_usize(
        active_attn_scores_budget().min(crate::memory_strategy::ATTENTION_CHUNK_SIZE as usize),
    )
}
pub(super) fn text_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    rope: &Tensor,
    heads: usize,
) -> Result<Tensor> {
    let (b, s, d) = q.dims3()?;
    let q = rotated_heads(q, v.dtype(), rope, heads)?;
    let k = rotated_heads(k, v.dtype(), rope, heads)?;
    let v = v.reshape((b, s, heads, d / heads))?.transpose(1, 2)?;
    Ok(attention(&q, &k, &v)?.transpose(1, 2)?.reshape((b, s, d))?)
}
/// Edit body self-attention: queries `[text, video]` over keys and values
/// `[text, reference, video]`, the request's cached reference rows having no queries. PAG perturbs
/// the video rows through the shared op ([`PagSpan`]): they take their own values, past the
/// reference rows, while the text rows attend over every key with the edit kernel.
pub(crate) fn edit_body_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    reference: &(Tensor, Tensor),
    text: usize,
    perturb_video: bool,
    nag: Option<AttnNag<'_>>,
) -> Result<Tensor> {
    let seq_len = v.dim(2)?;
    if text > seq_len {
        return Err(CandleError::Msg(
            "MOSS edit body text length exceeds sequence length".into(),
        ));
    }
    let video_len = seq_len - text;
    let insert = |body: &Tensor, ref_part: &Tensor| -> Result<Tensor> {
        Ok(Tensor::cat(
            &[
                &body.narrow(2, 0, text)?,
                ref_part,
                &body.narrow(2, text, body.dim(2)? - text)?,
            ],
            2,
        )?)
    };
    let k_all = insert(k, &reference.0)?;
    let v_all = insert(v, &reference.1)?;
    if let Some(nag) = nag {
        return nag_heads_attention(q, &k_all, &v_all, nag);
    }
    let perturbation = if perturb_video {
        let video_values = text + reference.1.dim(2)?;
        AttnPerturbation::PagSpan(PagSpan::new(text, video_len, video_values))
    } else {
        AttnPerturbation::None
    };
    AttentionOp::attend_with_kernel(
        AttnInputs::new(q, &k_all, &v_all),
        AttnPolicy::dense().with_perturbation(perturbation),
        |rows| attention(rows.q, rows.k, rows.v),
    )
}
impl Block {
    fn edit_qkv(&self, x: &Tensor, rope: &Tensor, m: &Tensor) -> Result<(Tensor, Tensor, Tensor)> {
        let part = |i| m.i((.., i, ..))?.unsqueeze(1);
        let dtype = promoted(self.n1.out_dtype(x.dtype()), m.dtype());
        let y = self
            .n1
            .norm_modulate(x, &part(1)?, &part(0)?, dtype, self.q.dtype())?;
        let (b, s, d) = y.dims3()?;
        let shape = (b, s, self.heads, d / self.heads);
        let [q, k, v] = Linear::forward_shared([&self.q, &self.k, &self.v], &y)?;
        let q = self.qn.forward(&q.reshape(shape)?)?;
        let k = self.kn.forward(&k.reshape(shape)?)?;
        let v = v.reshape(shape)?.transpose(1, 2)?;
        Ok((
            rotate(&q, rope)?.to_dtype(v.dtype())?.transpose(1, 2)?,
            rotate(&k, rope)?.to_dtype(v.dtype())?.transpose(1, 2)?,
            v,
        ))
    }
    fn edit_finish(&self, x: &Tensor, a: &Tensor, m: &Tensor) -> Result<Tensor> {
        let part = |i| m.i((.., i, ..))?.unsqueeze(1);
        let a = a.transpose(1, 2)?.reshape(x.shape())?;
        let projected = self.o.forward(&a)?;
        let x = gated_residual(x, &projected, &part(2)?)?;
        let dtype = promoted(self.n2.out_dtype(x.dtype()), m.dtype());
        let y = self
            .n2
            .norm_modulate(&x, &part(4)?, &part(3)?, dtype, self.q.dtype())?;
        let hg = self.up_gate.forward(&y)?;
        let f = hg.dim(2)? / 2;
        let y = self
            .down
            .forward(&edit_situ(&hg.narrow(2, 0, f)?, &hg.narrow(2, f, f)?)?)?;
        gated_residual(&x, &y, &part(5)?)
    }
    fn edit_reference(
        &self,
        x: &Tensor,
        rope: &Tensor,
        m: &Tensor,
        cancel: &CancelFlag,
    ) -> Result<(Tensor, KeyValue)> {
        check_cancel(cancel)?;
        let (q, k, v) = self.edit_qkv(x, rope, m)?;
        let next = self.edit_finish(x, &attention(&q, &k, &v)?, m)?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(x.device().clone()),
        )?;
        check_cancel(cancel)?;
        Ok((next, (k, v)))
    }
    #[allow(clippy::too_many_arguments)]
    fn edit_body(
        &self,
        x: &Tensor,
        reference: &KeyValue,
        rope: &Tensor,
        m: &Tensor,
        text: usize,
        perturb_video: bool,
        nag: Option<AttnNag<'_>>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        check_cancel(cancel)?;
        let (q, k, v) = self.edit_qkv(x, rope, m)?;
        let attended = edit_body_attention(&q, &k, &v, reference, text, perturb_video, nag)?;
        let next = self.edit_finish(x, &attended, m)?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(x.device().clone()),
        )?;
        check_cancel(cancel)?;
        Ok(next)
    }
}
impl Transformer {
    fn enable_edit_precision(&mut self) {
        for p in [
            &mut self.video,
            &mut self.text,
            &mut self.time1,
            &mut self.time2,
            &mut self.shared,
            &mut self.head,
            &mut self.final_linear,
        ] {
            p.edit_fused_bias = true;
        }
        for block in &mut self.text_blocks {
            for p in [
                &mut block.qkv,
                &mut block.o,
                &mut block.gate,
                &mut block.up,
                &mut block.down,
            ] {
                p.edit_fused_bias = true;
            }
        }
    }
    pub(crate) fn install_edit(&mut self, weights: &Weights, rank: usize) -> Result<()> {
        self.enable_edit_precision();
        let mut consumed = BTreeSet::new();
        for (i, block) in self.layers.iter_mut().enumerate() {
            for (p, name) in [
                &mut block.q,
                &mut block.k,
                &mut block.v,
                &mut block.o,
                &mut block.up_gate,
                &mut block.down,
            ]
            .into_iter()
            .zip(["q", "k", "v", "o", "ffn_up_gate", "ffn_down"])
            {
                if p.edit_low_rank.is_some() {
                    return Err(CandleError::Msg(
                        "MOSS edit adapter is already installed".into(),
                    ));
                }
                let a = format!("layers.{i}.proj.{name}.lora_A");
                let b = format!("layers.{i}.proj.{name}.lora_B");
                let down = weights.require(&a)?;
                let up = weights.require(&b)?;
                let shape = p.base.weight_dims()?;
                if down.dims() != [rank, shape.1]
                    || up.dims() != [shape.0, rank]
                    || down.dtype() != DType::BF16
                    || up.dtype() != DType::BF16
                    || rank == 0
                {
                    return Err(CandleError::Msg(format!(
                        "MOSS edit BF16 A/B shape mismatch: {name}"
                    )));
                }
                self.resident_bytes += ((down.elem_count() + up.elem_count()) * 2) as u64;
                consumed.extend([a, b]);
                // Its own slot: a distillation LoRA in `low_rank` (8-step, 4-step, DMD2) stays.
                p.edit_low_rank = Some(LowRank {
                    down,
                    up,
                    scale: 1.0,
                });
            }
        }
        if weights.keys().any(|key| !consumed.contains(key)) {
            return Err(CandleError::Msg(
                "MOSS edit unconsumed adapter tensors".into(),
            ));
        }
        Ok(())
    }
    fn edit_time(&self, normalized: f32) -> Result<(Tensor, Tensor)> {
        if !normalized.is_finite() || !(0.0..=1.0).contains(&normalized) {
            return Err(CandleError::Msg(
                "MOSS edit time must be normalized in [0,1]".into(),
            ));
        }
        let half = self.g.freq / 2;
        let phase: Vec<_> = (0..half)
            .map(|i| f64::from(normalized * 1000.) * 10000_f64.powf(-(i as f64) / half as f64))
            .collect();
        let features: Vec<_> = phase
            .iter()
            .map(|p| p.cos() as f32)
            .chain(phase.iter().map(|p| p.sin() as f32))
            .collect();
        let t = Tensor::from_vec(features, (1, self.g.freq), self.device())?
            .to_dtype(self.time1.dtype())?;
        let t = self
            .time2
            .forward(&silu(&self.time1.forward(&t)?)?)?
            .to_dtype(DType::F32)?;
        Ok((
            self.shared
                .forward(&t.to_dtype(self.shared.dtype())?)?
                .reshape((1, 6, self.g.dim))?,
            self.head
                .forward(&t.to_dtype(self.head.dtype())?)?
                .reshape((1, 2, self.g.dim))?,
        ))
    }
    fn edit_reference_inputs(&self, references: &[Tensor]) -> Result<(Tensor, Tensor)> {
        let mut tokens = Vec::new();
        let mut ropes = Vec::new();
        for (index, reference) in references.iter().enumerate() {
            let (b, c, h, w) = reference.dims4()?;
            if b != 1 || c != self.g.channels || h == 0 || w == 0 {
                return Err(CandleError::Msg(
                    "invalid MOSS edit reference latent".into(),
                ));
            }
            let x = reference
                .reshape((1, c, h * w))?
                .transpose(1, 2)?
                .to_dtype(self.video.dtype())?
                .contiguous()?;
            let x = self.video.forward(&x)?;
            let head = self.g.dim / self.g.heads;
            let mut phases = Vec::new();
            for y in 0..h {
                for x in 0..w {
                    for sine in [true, false] {
                        for coordinate in [
                            index as f32 + 1.,
                            0.,
                            y as f32 - (h - 1) as f32 / 2.,
                            x as f32 - (w - 1) as f32 / 2.,
                        ] {
                            for band in 0..head / 8 {
                                let phase =
                                    coordinate / 10000_f32.powf(band as f32 / (head / 8) as f32);
                                phases.push(if sine { phase.sin() } else { phase.cos() });
                            }
                        }
                    }
                }
            }
            ropes.push(
                Tensor::from_vec(phases, (1, h * w, head), self.device())?.to_dtype(x.dtype())?,
            );
            tokens.push(x);
        }
        if tokens.is_empty() {
            return Err(CandleError::Msg("MOSS edit requires references".into()));
        }
        Ok((Tensor::cat(&tokens, 1)?, Tensor::cat(&ropes, 1)?))
    }
    pub(crate) fn prepare_edit_cache(
        &self,
        references: &[Tensor],
        cancel: &CancelFlag,
    ) -> Result<EditCache> {
        check_cancel(cancel)?;
        let (mut prefix, rope) = self.edit_reference_inputs(references)?;
        let (m, _) = self.edit_time(0.)?;
        let mut keys_values = Vec::new();
        for block in &self.layers {
            let (next, kv) = block.edit_reference(&prefix, &rope, &m, cancel)?;
            prefix = next;
            keys_values.push(kv);
        }
        Ok(EditCache { keys_values })
    }
    #[cfg(test)]
    pub(crate) fn forward_edit(
        &self,
        latent: &Tensor,
        time: f32,
        conditioning: EditConditioning<'_>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_edit_with_pag(latent, time, conditioning, &[], &[], cancel)
    }
    /// One edit forward that skips the body update of the `skip` layers (skip-layer guidance and
    /// the unconditional skipped layers) and perturbs the attention of the `pag_layers`. The
    /// reference prefix still runs every layer: later layers read its keys and values.
    pub(crate) fn forward_edit_with_pag(
        &self,
        latent: &Tensor,
        time: f32,
        conditioning: EditConditioning<'_>,
        skip: &[u32],
        pag_layers: &[u32],
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_edit_inner(latent, time, conditioning, skip, pag_layers, None, cancel)
    }
    /// One conditional edit forward under normalized attention guidance against `nag.negative`.
    /// The body packs `[positive text, video, negative text]`; the reference keys and values are
    /// context of both branches and the video rows are guided.
    pub(crate) fn forward_edit_nag(
        &self,
        latent: &Tensor,
        time: f32,
        conditioning: EditConditioning<'_>,
        nag: NagText<'_>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_edit_inner(latent, time, conditioning, &[], &[], Some(nag), cancel)
    }
    #[allow(clippy::too_many_arguments)]
    fn forward_edit_inner(
        &self,
        latent: &Tensor,
        time: f32,
        conditioning: EditConditioning<'_>,
        skip: &[u32],
        pag_layers: &[u32],
        nag: Option<NagText<'_>>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let EditConditioning {
            context,
            references,
            cache,
        } = conditioning;
        check_cancel(cancel)?;
        let (b, c, h, w) = latent.dims4()?;
        let (cb, text_len, td) = context.dims3()?;
        if b != 1
            || c != self.g.channels
            || cb != 1
            || text_len == 0
            || td != self.g.text
            || h == 0
            || w == 0
            || cache.is_some_and(|c| c.keys_values.len() != self.layers.len())
            || skip.iter().any(|i| *i as usize >= self.layers.len())
            || pag_layers.iter().any(|i| *i as usize >= self.layers.len())
            || nag.is_some_and(|n| {
                n.negative.dims3().map_or(true, |(nb, rows, width)| {
                    nb != 1 || rows == 0 || width != td
                })
            })
        {
            return Err(CandleError::Msg(
                "MOSS edit latent/context/cache shape mismatch".into(),
            ));
        }
        if nag.is_some() && (!pag_layers.is_empty() || !skip.is_empty()) {
            return Err(CandleError::Unsupported(
                "MOSS NAG cannot be combined with skip-layer guidance or PAG".into(),
            ));
        }
        let negative_len = nag.map_or(0, |n| n.negative.dim(1).unwrap_or(0));
        let video = self.video.forward(
            &latent
                .reshape((1, c, h * w))?
                .transpose(1, 2)?
                .to_dtype(self.video.dtype())?
                .contiguous()?,
        )?;
        // The positive caption keeps the ordinary table: the reference rows carry absolute
        // positions, so moving the video would change the positive branch's video-to-reference
        // offsets.
        let original = self.rope_table(h, w, text_len, video.dtype())?;
        let refine = |caption: &Tensor, rope: &Tensor| -> Result<Tensor> {
            let mut text = self.project_context(caption)?;
            for block in &self.text_blocks {
                check_cancel(cancel)?;
                text = block.forward_with_edit_precision(&text, rope, true)?;
                candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                    &candle_gen::exec_policy::CandleExecPolicy::new(self.device().clone()),
                )?;
                check_cancel(cancel)?;
            }
            Ok(text)
        };
        let text_rope = original.narrow(1, h * w, text_len)?;
        let text = refine(context, &text_rope)?;
        let video_rope = original.narrow(1, 0, h * w)?;
        let (mut body, body_rope, layout) = match nag {
            None => (
                Tensor::cat(&[text, video], 1)?,
                Tensor::cat(&[&text_rope, &video_rope], 1)?,
                None,
            ),
            Some(nag) => {
                let (refine_rope, negative_rope) = nag_edit_negative_ropes(
                    text_len,
                    negative_len,
                    self.g.dim / self.g.heads,
                    video.dtype(),
                    self.device(),
                )?;
                let negative = refine(nag.negative, &refine_rope)?;
                let references = match cache {
                    Some(cache) => cache.keys_values[0].0.dim(2)?,
                    None => references
                        .iter()
                        .map(|r| Ok(r.dim(2)? * r.dim(3)?))
                        .sum::<Result<usize>>()?,
                };
                let layout = NagLayout::new(
                    [
                        NagSpan::positive(text_len),
                        NagSpan::target(h * w),
                        NagSpan::negative(negative_len),
                    ],
                    [
                        NagSpan::positive(text_len),
                        NagSpan::shared(references),
                        NagSpan::target(h * w),
                        NagSpan::negative(negative_len),
                    ],
                )?;
                (
                    Tensor::cat(&[text, video, negative], 1)?,
                    Tensor::cat(&[&text_rope, &video_rope, &negative_rope], 1)?,
                    Some(layout),
                )
            }
        };
        let (m, head) = self.edit_time(time)?;
        let (ref_m, _) = self.edit_time(0.)?;
        let mut uncached = if cache.is_none() {
            Some(self.edit_reference_inputs(references)?)
        } else {
            None
        };
        for (index, block) in self.layers.iter().enumerate() {
            let temporary;
            let kv = if let Some(cache) = cache {
                &cache.keys_values[index]
            } else {
                let (prefix, rope) = uncached.as_mut().expect("uncached prefix");
                let (next, kv) = block.edit_reference(prefix, rope, &ref_m, cancel)?;
                *prefix = next;
                temporary = kv;
                &temporary
            };
            if skip.contains(&(index as u32)) {
                continue;
            }
            body = block.edit_body(
                &body,
                kv,
                &body_rope,
                &m,
                text_len,
                pag_layers.contains(&(index as u32)),
                nag.zip(layout.as_ref()).map(|(nag, layout)| AttnNag {
                    layout,
                    config: nag.config,
                }),
                cancel,
            )?;
        }
        let body = body
            .narrow(1, text_len, h * w)?
            .to_dtype(self.norm.0.dtype())?;
        let head_dtype = promoted(self.norm.out_dtype(body.dtype()), head.dtype());
        let output = self.norm.norm_modulate(
            &body,
            &head.i((.., 1, ..))?.unsqueeze(1)?,
            &head.i((.., 0, ..))?.unsqueeze(1)?,
            head_dtype,
            head_dtype,
        )?;
        let output = self
            .final_linear
            .forward(&output.to_dtype(self.final_linear.dtype())?)?
            .transpose(1, 2)?
            .reshape((1, c, h, w))?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device().clone()),
        )?;
        check_cancel(cancel)?;
        __model_proof_output!(Ok(output))
    }
}

#[cfg(test)]
mod tests;
