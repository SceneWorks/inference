//! Model-call-only H3 scene conditions. The native solver state stays on the ordinary layout.

use std::cell::RefCell;

use gen_core_h3::h3_continuity::H3CarryPlan;
use gen_core_h3::h3_protection::H3ProtectionPlan;
use mlx_gen::attention::slice_axis;
use mlx_gen::{Error, Result};
use mlx_rs::ops::{add, concatenate_axis, multiply, subtract};
use mlx_rs::Array;

use super::{splice_rows, HeldRows};
use crate::denoise::{JointSchedule, JointStep, PackedLayout};
use crate::dit::rope::{MmRope, MmRopeTables};

struct TrailingScene {
    rows: Array,
    layout: PackedLayout,
    tables: MmRopeTables,
}

#[derive(Default)]
pub(crate) struct ProtectionExecution {
    pub(crate) front_steps: Vec<usize>,
    pub(crate) trailing_steps: Vec<usize>,
    pub(crate) noised_steps: Vec<usize>,
    pub(crate) balanced_layers_by_step: Vec<Vec<usize>>,
}

impl ProtectionExecution {
    pub(crate) fn new(steps: usize) -> Self {
        Self {
            balanced_layers_by_step: vec![Vec::new(); steps],
            ..Self::default()
        }
    }
}

pub(crate) struct ProtectedVideo {
    pub(crate) plan: H3ProtectionPlan,
    front: Option<Array>,
    trailing: Option<TrailingScene>,
    prefix_noise: Option<Array>,
    sigmas: Vec<f32>,
    pub(crate) applied: RefCell<ProtectionExecution>,
}

pub(crate) struct ProtectionCall<'a> {
    pub(crate) video: Array,
    pub(crate) classes: Array,
    pub(crate) layout: &'a PackedLayout,
    pub(crate) tables: &'a MmRopeTables,
    pub(crate) trailing_start: Option<usize>,
    pub(crate) front_applied: bool,
    pub(crate) context_noised: bool,
}

impl ProtectedVideo {
    pub(crate) fn prepare(
        carry: Option<&H3CarryPlan>,
        layout: &PackedLayout,
        rope: &MmRope,
        video: &Array,
        schedule: &JointSchedule,
    ) -> Result<Option<Self>> {
        let Some((carry, plan)) =
            carry.and_then(|carry| carry.protection().map(|plan| (carry, plan)))
        else {
            return Ok(None);
        };
        let stride = layout.rows_per_frame();
        let prefix_noise = if plan.needs_context_noise() {
            let prefix = carry.video_holds().first().ok_or_else(|| {
                Error::Msg("minimax-h3 protection: missing context prefix".into())
            })?;
            Some(slice_axis(
                video,
                1,
                layout.num_condition_video_rows(),
                prefix.target.len() as i32 * stride,
            )?)
        } else {
            None
        };
        Self::prepare_for_plan(plan, layout, rope, video.shape()[2], prefix_noise, schedule)
    }

    pub(crate) fn prepare_for_plan(
        plan: &H3ProtectionPlan,
        layout: &PackedLayout,
        rope: &MmRope,
        features: i32,
        prefix_noise: Option<Array>,
        schedule: &JointSchedule,
    ) -> Result<Option<Self>> {
        let last = schedule.num_evals() - 1;
        let stride = layout.rows_per_frame();
        let upload = |rows: &[f32]| -> Result<Array> {
            if rows.len() != stride as usize * features as usize {
                return Err(Error::Msg(
                    "minimax-h3 protection: scene plane has incompatible packed rows".into(),
                ));
            }
            Ok(Array::from_slice(rows, &[1, stride, features]))
        };
        let front = plan.front(last).map(upload).transpose()?;
        let trailing = plan
            .trailing(last)
            .map(|rows| -> Result<_> {
                let alternate = layout.with_trailing_scene()?;
                let tables = rope.tables(alternate.position_ids())?;
                Ok(TrailingScene {
                    rows: upload(rows)?,
                    layout: alternate,
                    tables,
                })
            })
            .transpose()?;
        if front.is_none() && trailing.is_none() && prefix_noise.is_none() {
            return Ok(None);
        }
        Ok(Some(Self {
            plan: plan.clone(),
            front,
            trailing,
            prefix_noise,
            sigmas: schedule.video().sigmas().to_vec(),
            applied: RefCell::new(ProtectionExecution::new(schedule.num_evals())),
        }))
    }

    pub(crate) fn layout_for_initial_trailing(&self) -> Option<&PackedLayout> {
        self.trailing
            .as_ref()
            .filter(|_| self.plan.trailing(0).is_some())
            .map(|trailing| &trailing.layout)
    }

    pub(crate) fn model_call<'a>(
        &'a self,
        step: &JointStep<'_>,
        base: &'a PackedLayout,
        tables: &'a MmRopeTables,
    ) -> Result<ProtectionCall<'a>> {
        let stride = base.rows_per_frame();
        let prefix = base.num_condition_video_rows();
        let mut inserts = Vec::with_capacity(3);
        let mut layout = base;
        let mut tables = tables;
        let mut trailing_start = None;
        if let Some(trailing) = self
            .trailing
            .as_ref()
            .filter(|_| self.plan.trailing(step.index).is_some())
        {
            layout = &trailing.layout;
            tables = &trailing.tables;
            trailing_start = Some(base.seq_len() as usize);
            inserts.push(HeldRows {
                target: prefix..prefix,
                values: trailing.rows.clone(),
            });
        }
        let front = self
            .front
            .as_ref()
            .filter(|_| self.plan.front(step.index).is_some());
        if let Some(front) = front {
            inserts.push(HeldRows {
                target: prefix..(prefix + stride),
                values: front.clone(),
            });
        }

        let mut noised = None;
        if let Some(initial) = &self.prefix_noise {
            let sigma = self.sigmas[step.index];
            let skip_planes = usize::from(front.is_some());
            let planes = initial.shape()[1] as usize / stride as usize;
            let mut weights = Vec::new();
            for plane in skip_planes..planes {
                let weight = self.plan.context_noise_weight(plane, sigma);
                // The taper is monotone: the last held plane and any zero tail stay clean.
                if weight == 0.0 {
                    break;
                }
                weights.extend(std::iter::repeat_n(weight, stride as usize));
            }
            if !weights.is_empty() {
                let skip_rows = (skip_planes as i32) * stride;
                let start = prefix + skip_rows;
                let count = weights.len() as i32;
                let clean = slice_axis(step.video_rows, 1, start, count)?;
                let noise = slice_axis(initial, 1, skip_rows, count)?;
                let weight = Array::from_slice(&weights, &[1, count, 1]);
                let mixed = add(
                    &multiply(&clean, &subtract(Array::from_f32(1.0), &weight)?)?,
                    &multiply(&noise, &weight)?,
                )?;
                inserts.push(HeldRows {
                    target: start..(start + count),
                    values: mixed,
                });
                noised = Some(skip_rows as usize..(skip_rows + count) as usize);
            }
        }
        let classes = layout.protection_row_classes(noised.clone(), front.is_some())?;
        Ok(ProtectionCall {
            video: splice_rows(step.video_rows.clone(), &inserts)?,
            classes,
            layout,
            tables,
            trailing_start,
            front_applied: front.is_some(),
            context_noised: noised.is_some(),
        })
    }
}

impl ProtectionCall<'_> {
    /// The appended plane has no solver velocity. Return the video block in the original order.
    pub(crate) fn strip_trailing(&self, video: Array, base: &PackedLayout) -> Result<Array> {
        if self.trailing_start.is_none() {
            return Ok(video);
        }
        let prefix = base.num_condition_video_rows();
        let first_target = prefix + base.rows_per_frame();
        let tail = slice_axis(&video, 1, first_target, video.shape()[1] - first_target)?;
        if prefix == 0 {
            return Ok(tail);
        }
        let conditions = slice_axis(&video, 1, 0, prefix)?;
        Ok(concatenate_axis(&[conditions, tail], 1)?)
    }
}
