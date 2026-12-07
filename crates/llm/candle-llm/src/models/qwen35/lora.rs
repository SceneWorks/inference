//! Qwen4 target-only LoRA. Stage every checked factor before installing any of them.
use super::*;
use crate::primitives::lora::{ExpertFactors, LinearFactors};
use crate::primitives::moe::ExpertPart;
use core_llm::adapter::QwenLoraProjection::*;

enum Slot {
    Attention(usize),
    Delta(usize),
    Shared(usize),
    GateUp,
    Down,
}

impl DecoderLayer {
    fn qwen4_adapter_slot(&self, proj: QwenLoraProjection) -> Result<(Slot, (usize, usize))> {
        let Ffn::Moe(moe) = &self.ffn else {
            return Err(Error::Config("Qwen4 layer requires an expert bank".into()));
        };
        let (inter, hidden) = moe.expert_dims();
        let part = match proj {
            MlpSharedExpertGateProj => Some((0, ExpertPart::Gate)),
            MlpSharedExpertUpProj => Some((1, ExpertPart::Up)),
            MlpSharedExpertDownProj => Some((2, ExpertPart::Down)),
            _ => None,
        };
        if let Some((i, part)) = part {
            return Ok((Slot::Shared(i), moe.shared_dims(part)));
        }
        match (&self.mixer, proj) {
            (_, MlpExpertsGateUpProj) => Ok((Slot::GateUp, (2 * inter, hidden))),
            (_, MlpExpertsDownProj) => Ok((Slot::Down, (hidden, inter))),
            (Mixer::Attn(a), SelfAttnOProj) => Ok((Slot::Attention(3), a.o_proj.dims())),
            (Mixer::Delta(d), LinearAttnOutProj) => Ok((Slot::Delta(4), d.out_proj.dims())),
            (Mixer::Attn(a), SelfAttnQProj | SelfAttnKProj | SelfAttnVProj) => {
                let i = match proj {
                    SelfAttnQProj => 0,
                    SelfAttnKProj => 1,
                    _ => 2,
                };
                Ok((
                    Slot::Attention(i),
                    a.qkv.part_dims(i).expect("valid QKV slot"),
                ))
            }
            (
                Mixer::Delta(d),
                LinearAttnInProjQkv | LinearAttnInProjZ | LinearAttnInProjA | LinearAttnInProjB,
            ) => {
                let i = match proj {
                    LinearAttnInProjQkv => 0,
                    LinearAttnInProjZ => 1,
                    LinearAttnInProjA => 2,
                    _ => 3,
                };
                Ok((
                    Slot::Delta(i),
                    d.in_proj.part_dims(i).expect("valid DeltaNet slot"),
                ))
            }
            _ => Err(Error::Config(format!(
                "Qwen4 layer has no {} projection",
                proj.peft_suffix()
            ))),
        }
    }

    pub(super) fn has_qwen4_adapter(&self) -> bool {
        let mixer = match &self.mixer {
            Mixer::Attn(a) => a.adapters.active(),
            Mixer::Delta(d) => d.adapters.active(),
        };
        mixer
            || matches!(&self.ffn, Ffn::Moe(m) if m.adapters.shared.active() || m.adapters.gate_up.is_some() || m.adapters.down.is_some())
    }
}

enum Prepared {
    Linear(Slot, LinearFactors),
    Experts(Slot, Box<ExpertFactors>),
}

impl Qwen35Model {
    pub(super) fn apply_qwen4_adapter(
        &mut self,
        validated: &ValidatedLlmAdapter,
        weights: &Weights,
    ) -> Result<()> {
        let Qwen35Stack::Resident(layers) = &mut self.stack else {
            return Err(Error::Unsupported(
                "LoRA adapters require a resident decoder stack; layer_residency=Sequential is unsupported"
                    .into(),
            ));
        };
        let experts = self.cfg.moe.as_ref().map_or(0, |m| m.num_experts as usize);
        if validated.geometry.model_type != "qwen4_moe_text"
            || validated.geometry.num_hidden_layers != layers.len()
            || validated.geometry.num_experts != experts
            || experts == 0
            || validated.projections.is_empty()
            || layers.iter().any(DecoderLayer::has_qwen4_adapter)
        {
            return Err(Error::Config(
                "Qwen4 adapter geometry mismatch, empty targets, or adapter already installed"
                    .into(),
            ));
        }
        let mut seen = BTreeSet::new();
        let mut prepared = Vec::with_capacity(validated.projections.len());
        for p in &validated.projections {
            core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
            let layer = layers
                .get(p.layer)
                .ok_or_else(|| Error::Config(format!("invalid adapter layer {}", p.layer)))?;
            let (slot, dims) = layer.qwen4_adapter_slot(p.projection)?;
            let fused = matches!(slot, Slot::GateUp | Slot::Down);
            let rank = p.rank as usize;
            let width = rank
                .checked_mul(if fused { experts } else { 1 })
                .ok_or_else(|| Error::Config("adapter rank overflow".into()))?;
            let a = weights.require(&p.lora_a_key)?;
            let b = weights.require(&p.lora_b_key)?;
            if !seen.insert((p.layer, p.projection))
                || dims != (p.out_features, p.in_features)
                || a.dims2()? != (width, dims.1)
                || b.dims2()? != (dims.0, width)
                || rank == 0
                || !p.scale.is_finite()
            {
                return Err(Error::Config(format!(
                    "invalid Qwen4 adapter for layer {} {}",
                    p.layer,
                    p.projection.peft_suffix()
                )));
            }
            let a = a.to_device(&self.device)?;
            let b = b.to_device(&self.device)?;
            let factors = if fused {
                Prepared::Experts(
                    slot,
                    Box::new(ExpertFactors::new(
                        &a, &b, experts, rank, self.dtype, p.scale,
                    )?),
                )
            } else {
                Prepared::Linear(slot, LinearFactors::new(&a, &b, self.dtype, p.scale)?)
            };
            prepared.push((p.layer, factors));
        }
        core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
        for (i, factors) in prepared {
            let layer = &mut layers[i];
            match (&mut layer.mixer, &mut layer.ffn, factors) {
                (Mixer::Attn(a), _, Prepared::Linear(Slot::Attention(i), f)) => {
                    a.adapters.insert(i, f)
                }
                (Mixer::Delta(d), _, Prepared::Linear(Slot::Delta(i), f)) => {
                    d.adapters.insert(i, f)
                }
                (_, Ffn::Moe(m), Prepared::Linear(Slot::Shared(i), f)) => {
                    m.adapters.shared.insert(i, f)
                }
                (_, Ffn::Moe(m), Prepared::Experts(Slot::GateUp, f)) => {
                    m.adapters.gate_up = Some(f)
                }
                (_, Ffn::Moe(m), Prepared::Experts(Slot::Down, f)) => m.adapters.down = Some(f),
                _ => unreachable!("validated adapter slot"),
            }
        }
        // Existing KV, recurrent, n-gram and prefix states describe the old target.
        // Cache ownership uses Arc::ptr_eq on this immutable layer traversal.
        self.visits = std::sync::Arc::from(&*self.visits);
        Ok(())
    }
}

#[cfg(all(test, feature = "model-inference-proof"))]
mod tests;
