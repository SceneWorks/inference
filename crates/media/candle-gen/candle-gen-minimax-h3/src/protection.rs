//! Bounded native attention for latent scene protection.

use std::cell::RefCell;
use std::ops::Range;

use candle_gen::attention::AttentionBudget;
use candle_gen::candle_core::Tensor;
use candle_gen::candle_layers::attention::{AttentionOp, AttentionPlan};
use candle_gen::gen_core::CancelFlag;
use candle_gen::{CandleError, Result};
use gen_core_h3::h3_continuity::H3CarryPlan;
use gen_core_h3::h3_protection::{
    H3ProtectionAttentionLayout, H3ProtectionPlan, H3_PROTECTION_SCORE_ELEMENTS,
};

use crate::continuity::{replace_rows, RowReplacement};
use crate::denoise::{JointStep, PackedLayout, RowClass};
use crate::dit::rope::MmRopeTables;

/// Ordinary query regions retain the standard dispatcher, including FlashAttention. Only the
/// selected target queries need explicit probabilities. Their score tensor is query-chunked under
/// the same budget as the native dense fallback.
pub(crate) fn attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f64,
    layout: &H3ProtectionAttentionLayout,
    cancel: Option<&CancelFlag>,
) -> Result<Tensor> {
    if layout.balance == 1.0 {
        return crate::nn::sdpa_planned(q, k, v, scale, cancel);
    }
    let (batch, heads, query_rows, _) = q.dims4()?;
    let keys = k.dim(2)?;
    if layout.queries.is_empty() || layout.queries.end > query_rows {
        return Err(CandleError::Msg(
            "minimax-h3: invalid protection attention queries".into(),
        ));
    }
    let cap = crate::nn::attention_budget()
        .max_score_elements()
        .min(H3_PROTECTION_SCORE_ELEMENTS as u64);
    let per_head = batch
        .checked_mul(keys)
        .filter(|&row| row != 0)
        .ok_or_else(|| {
            CandleError::Msg("minimax-h3: invalid protection attention row size".into())
        })?;
    let head_chunk = heads.min((cap / per_head as u64) as usize);
    if head_chunk == 0 {
        return Err(CandleError::Msg(
            "minimax-h3: device budget cannot fit one protection attention row".into(),
        ));
    }
    let budget = AttentionBudget::from_score_elements(cap, false);
    let mut output = Vec::new();
    if layout.queries.start > 0 {
        let rows = q.narrow(2, 0, layout.queries.start)?;
        output.push(crate::nn::sdpa_planned(&rows, k, v, scale, cancel)?);
    }

    let queries = q.narrow(2, layout.queries.start, layout.queries.len())?;
    let plan = AttentionPlan { budget, cancel };
    let receiver_keys: Vec<_> = layout
        .front_keys
        .iter()
        .chain(&layout.trailing_keys)
        .cloned()
        .collect();
    let heads = (0..heads)
        .step_by(head_chunk)
        .map(|head_start| {
            let count = head_chunk.min(heads - head_start);
            let (block, elements) = crate::nn::materializing_chunk_shape(
                batch,
                count,
                layout.queries.len(),
                keys,
                budget,
            )?;
            let attended = AttentionOp::attend_partitioned_balance_bhsd(
                (
                    &queries.narrow(1, head_start, count)?,
                    &k.narrow(1, head_start, count)?,
                    &v.narrow(1, head_start, count)?,
                ),
                scale,
                &receiver_keys,
                layout.motion_keys.clone(),
                layout.balance,
                plan,
            )?;
            crate::nn::record_attention_execution(true, block, elements)?;
            Ok(attended)
        })
        .collect::<Result<Vec<_>>>()?;
    output.push(Tensor::cat(&heads, 1)?);
    drop(heads);

    if layout.queries.end < query_rows {
        let rows = q.narrow(2, layout.queries.end, query_rows - layout.queries.end)?;
        output.push(crate::nn::sdpa_planned(&rows, k, v, scale, cancel)?);
    }
    Ok(Tensor::cat(&output, 2)?)
}

/// The dedicated CUDA proof compares the native tensor redistribution with explicit
/// probabilities, including the two zero-mass groups for which any balance is a no-op.
#[cfg(all(test, feature = "model-inference-proof"))]
pub(crate) fn assert_probability_redistribution_for_proof(
    device: &candle_gen::candle_core::Device,
) {
    let input = [0.1f32, 0.1, 0.1, 0.3, 0.3, 0.1];
    let input = Tensor::from_slice(&input, (1, 1, 1, 6), device).unwrap();
    // Scene share 0.2 and motion 0.4. Balance 2 makes the shares 0.3 each while
    // maintaining the original distribution within each group.
    let expected = [0.1f32, 0.15, 0.075, 0.225, 0.3, 0.15];
    let result = AttentionOp::redistribute_partitioned_probabilities_for_proof(
        input,
        &[1..2, 5..6],
        2..4,
        2.0,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert_eq!(result[0].to_bits(), expected[0].to_bits());
    assert_eq!(result[4].to_bits(), expected[4].to_bits());
    for (actual, expected) in result.into_iter().zip(expected) {
        assert!((actual - expected).abs() <= 2.0 * f32::EPSILON);
    }

    // Row 0 has no scene mass. Row 1 has positive scene mass and zero motion mass.
    // In particular, balance zero must neither drop the scene mass nor divide by zero.
    let input = [0.2f32, 0.0, 0.3, 0.5, 0.1, 0.6, 0.0, 0.3];
    let rows = Tensor::from_slice(&input, (1, 1, 2, 4), device).unwrap();
    for balance in [0.0, 10.0] {
        let result = AttentionOp::redistribute_partitioned_probabilities_for_proof(
            rows.clone(),
            std::slice::from_ref(&(1..2)),
            2..3,
            balance,
        )
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
        assert!(result
            .iter()
            .zip(input)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    // Even two positive subnormal motion probabilities must receive all the scene mass at
    // zero balance. Their conditional distribution remains uniform.
    let tiny = f32::from_bits(1);
    let input = [0.125f32, 0.5, tiny, tiny, 0.375];
    let rows = Tensor::from_slice(&input, (1, 1, 1, 5), device).unwrap();
    let result = AttentionOp::redistribute_partitioned_probabilities_for_proof(
        rows,
        std::slice::from_ref(&(1..2)),
        2..4,
        0.0,
    )
    .unwrap()
    .flatten_all()
    .unwrap()
    .to_vec1::<f32>()
    .unwrap();
    assert_eq!(result, [0.125, 0.0, 0.25, 0.25, 0.375]);
}

pub(crate) struct TrailingScene {
    pub(crate) layout: PackedLayout,
    pub(crate) tables: MmRopeTables,
    rows: Tensor,
}

/// Request-local native tensors and layout for temporary changes to the DiT inputs. The solver
/// continues to own the original trajectory and restores the genuine held rows after every step.
pub(crate) struct JointProtection {
    plan: H3ProtectionPlan,
    initial_video: Tensor,
    motion: Range<usize>,
    front: Option<Tensor>,
    pub(crate) trailing: Option<TrailingScene>,
    front_steps: Vec<usize>,
    trailing_steps: Vec<usize>,
    noised_steps: Vec<usize>,
    balanced_layers_by_step: RefCell<Vec<Vec<usize>>>,
}

pub(crate) struct ProtectedStep {
    pub(crate) video: Tensor,
    pub(crate) classes: Vec<u32>,
    front_active: bool,
    noised: bool,
}

#[derive(Clone, Copy)]
pub(crate) struct ProtectionAttention<'a> {
    pub(crate) plan: &'a H3ProtectionPlan,
    pub(crate) step: usize,
    pub(crate) first_video: usize,
    pub(crate) trailing_start: Option<usize>,
    balanced_layers_by_step: &'a RefCell<Vec<Vec<usize>>>,
}

impl JointProtection {
    pub(crate) fn new(
        plan: &H3CarryPlan,
        layout: &PackedLayout,
        initial_video: &Tensor,
        evaluations: usize,
        build_tables: impl FnOnce(&Tensor) -> Result<MmRopeTables>,
    ) -> Result<Option<Self>> {
        let Some(protection) = plan.protection() else {
            return Ok(None);
        };
        let motion = plan
            .video_holds()
            .first()
            .map_or(0..0, |hold| hold.target.clone());
        Self::from_plan(
            protection,
            motion,
            layout,
            initial_video,
            evaluations,
            build_tables,
        )
        .map(Some)
    }

    pub(crate) fn from_plan(
        protection: &H3ProtectionPlan,
        motion: Range<usize>,
        layout: &PackedLayout,
        initial_video: &Tensor,
        evaluations: usize,
        build_tables: impl FnOnce(&Tensor) -> Result<MmRopeTables>,
    ) -> Result<Self> {
        let plane = layout.rows_per_frame();
        let features = initial_video.dim(2)?;
        let upload = |values: &[f32]| {
            Tensor::from_slice(values, (1, plane, features), initial_video.device())
        };
        let front = protection.front(usize::MAX).map(upload).transpose()?;
        let trailing = protection
            .trailing(usize::MAX)
            .map(|values| -> Result<_> {
                let layout = layout.with_trailing_scene()?;
                let tables = build_tables(layout.position_ids())?;
                Ok(TrailingScene {
                    layout,
                    tables,
                    rows: upload(values)?,
                })
            })
            .transpose()?;
        Ok(Self {
            plan: protection.clone(),
            initial_video: initial_video.clone(),
            motion,
            front,
            trailing,
            front_steps: Vec::new(),
            trailing_steps: Vec::new(),
            noised_steps: Vec::new(),
            balanced_layers_by_step: RefCell::new(vec![Vec::new(); evaluations]),
        })
    }

    pub(crate) fn trailing_at(&self, step: usize) -> Option<&TrailingScene> {
        self.trailing
            .as_ref()
            .filter(|_| self.plan.trailing(step).is_some())
    }

    pub(crate) fn attention_at<'a>(
        &'a self,
        index: usize,
        original: &PackedLayout,
        trailing: Option<&TrailingScene>,
    ) -> ProtectionAttention<'a> {
        ProtectionAttention {
            plan: &self.plan,
            step: index,
            first_video: original.generated_video_rows()[0] as usize,
            trailing_start: trailing.map(|_| original.seq_len()),
            balanced_layers_by_step: &self.balanced_layers_by_step,
        }
    }

    pub(crate) fn prepare_step(
        &self,
        step: &JointStep<'_>,
        layout: &PackedLayout,
        trailing: Option<&TrailingScene>,
    ) -> Result<ProtectedStep> {
        let plane = layout.rows_per_frame();
        let prefix = layout.num_condition_video_rows();
        let first_video = layout.generated_video_rows()[0] as usize;
        let front = self
            .front
            .as_ref()
            .filter(|_| self.plan.front(step.index).is_some());
        let mut classes = layout.row_classes().to_vec();
        let mut replacements = Vec::with_capacity(2);
        let front_active = front.is_some();
        if let Some(front) = front {
            replacements.push(RowReplacement {
                target: prefix..prefix + plane,
                values: front.clone(),
            });
            classes[first_video..first_video + plane].fill(RowClass::ConditionAudio as u32);
        }

        // Each weight is computed on the temporal lattice and broadcast over its spatial rows.
        // The replacement is evaluated from the clean carried state and the original sampled noise,
        // so no previous approximation or scene replacement leaks into the sampler's boundary.
        let start = self.motion.start.max(usize::from(front_active));
        let sigma = 1.0 - step.row_timesteps[RowClass::Video as usize];
        let weights: Vec<_> = (start..self.motion.end)
            .map(|time| {
                self.plan
                    .context_noise_weight(time - self.motion.start, sigma)
            })
            .collect();
        let noised = weights.iter().any(|&weight| weight > 0.0);
        if noised {
            for (offset, &weight) in weights.iter().enumerate() {
                if weight > 0.0 {
                    let packed = first_video + (start + offset) * plane;
                    classes[packed..packed + plane].fill(RowClass::Video as u32);
                }
            }
            let start = prefix + start * plane;
            let count = weights.len() * plane;
            let features = step.video_rows.dim(2)?;
            let shape = (1, weights.len(), plane, features);
            let clean = step.video_rows.narrow(1, start, count)?.reshape(shape)?;
            let noise = self.initial_video.narrow(1, start, count)?.reshape(shape)?;
            let weights = Tensor::from_vec(weights, (1, shape.1, 1, 1), clean.device())?;
            let mixed = (&clean + (&noise - &clean)?.broadcast_mul(&weights)?)?;
            let nonzero = weights.gt(0f32)?.broadcast_as(shape)?;
            let values = nonzero
                .where_cond(&mixed, &clean)?
                .reshape((1, count, features))?;
            replacements.push(RowReplacement {
                target: start..start + count,
                values,
            });
        }
        let video = replace_rows(
            step.video_rows,
            &replacements,
            trailing.map(|scene| &scene.rows),
        )?;
        Ok(ProtectedStep {
            video,
            classes,
            front_active,
            noised,
        })
    }

    pub(crate) fn record_evaluation(
        &mut self,
        index: usize,
        inputs: &ProtectedStep,
        has_trailing: bool,
    ) {
        if inputs.front_active {
            self.front_steps.push(index);
        }
        if has_trailing {
            self.trailing_steps.push(index);
        }
        if inputs.noised {
            self.noised_steps.push(index);
        }
    }

    pub(crate) fn front_applied(&self, step: usize) -> bool {
        self.front_steps.last() == Some(&step)
    }

    pub(crate) fn record_execution(&self) {
        let layers = self.balanced_layers_by_step.borrow();
        candle_gen::execution::policy(
            "h3_scene_protection",
            serde_json::json!({
                "front_evaluations": self.front_steps.len(),
                "trailing_evaluations": self.trailing_steps.len(),
                "noised_evaluations": self.noised_steps.len(),
                "balanced_blocks": layers.iter().map(Vec::len).sum::<usize>(),
                "front_steps": self.front_steps,
                "trailing_steps": self.trailing_steps,
                "noised_steps": self.noised_steps,
                "balanced_layers_by_step": *layers,
            }),
        );
    }
}

impl ProtectionAttention<'_> {
    pub(crate) fn record_balanced_layer(&self, layer: usize) {
        self.balanced_layers_by_step.borrow_mut()[self.step].push(layer);
    }
}
