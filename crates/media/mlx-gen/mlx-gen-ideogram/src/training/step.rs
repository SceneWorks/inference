//! One native, differentiable Dev denoising pass. The shared loop accumulates results across
//! items. Checkpoint segments take each trainable block factor as an explicit transform input.
use super::*;
use crate::transformer::block::Ideogram4Block;
use mlx_gen::adapters::AdaptableHost;
use mlx_gen::attention::{AttentionBudget, AttentionPlan};
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::transforms::{checkpoint, keyed_value_and_grad};

#[derive(Clone)]
struct Slot {
    path: String,
    a: std::rc::Rc<str>,
    b: std::rc::Rc<str>,
}
pub(super) struct Slots {
    global: Vec<Slot>,
    layers: Vec<Vec<Slot>>,
}

pub(super) fn block_leaf(target: &contract::Target) -> Option<(usize, &str)> {
    let (index, leaf) = target.path.strip_prefix("layers.")?.split_once('.')?;
    Some((index.parse().ok()?, leaf))
}

impl Slots {
    pub(super) fn install_all(
        &self,
        dit: &mut Ideogram4Transformer,
        p: &LoraParams,
        scale: f32,
    ) -> Result<()> {
        for slot in &self.global {
            install(dit, &slot.path, &p[&slot.a], &p[&slot.b], scale)?;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            for slot in layer {
                install(
                    dit,
                    &format!("layers.{i}.{}", slot.path),
                    &p[&slot.a],
                    &p[&slot.b],
                    scale,
                )?;
            }
        }
        Ok(())
    }
    pub(super) fn new(targets: &[contract::Target]) -> Self {
        let mut slots = Self {
            global: Vec::new(),
            layers: vec![Vec::new(); adapters::LAYERS],
        };
        for target in targets {
            let mut path = target.path.as_str();
            let group = if let Some((i, leaf)) = block_leaf(target) {
                path = leaf;
                &mut slots.layers[i]
            } else {
                &mut slots.global
            };
            group.push(Slot {
                path: path.into(),
                a: format!("{}.lora_a", target.path).into(),
                b: format!("{}.lora_b", target.path).into(),
            });
        }
        slots
    }
}

fn install(
    host: &mut impl AdaptableHost,
    path: &str,
    a: &Array,
    b: &Array,
    scale: f32,
) -> MlxResult<()> {
    let segs: Vec<_> = path.split('.').collect();
    let slot = host
        .adaptable_mut(&segs)
        .ok_or_else(|| Exception::custom(format!("missing Ideogram LoRA target {path}")))?;
    slot.clear_adapters();
    // PEFT computes each residual with FP32 factors and returns the BF16 base output dtype.
    slot.push_peft_lora_fp32(a.t(), b.t(), scale);
    Ok(())
}

pub(crate) struct Checkpoint<'a> {
    slots: &'a Slots,
    params: &'a LoraParams,
    scale: f32,
    cancel: &'a CancelFlag,
}

impl Checkpoint<'_> {
    pub(crate) fn blocks(
        &self,
        layers: &[Ideogram4Block],
        mut h: Array,
        modulation: &Array,
        cos: &Array,
        sin: &Array,
        budget: AttentionBudget,
    ) -> Result<Array> {
        if layers.len() != self.slots.layers.len() {
            return Err(Error::Msg(
                "checkpointed training needs the resident Dev blocks".into(),
            ));
        }
        for (layer, slots) in layers.iter().zip(&self.slots.layers) {
            self.cancel.check_or(|| Error::Canceled)?;
            let mut inputs = vec![h, modulation.clone()];
            for slot in slots {
                inputs.extend([self.params[&slot.a].clone(), self.params[&slot.b].clone()]);
            }
            let mut layer = layer.clone();
            let slots = slots.clone();
            let (cos, sin, scale, cancel) =
                (cos.clone(), sin.clone(), self.scale, self.cancel.clone());
            let mut segment = checkpoint(move |inputs: &[Array]| -> MlxResult<Vec<Array>> {
                cancel.check_or(|| Exception::custom(Error::Canceled.to_string()))?;
                let _composable = mlx_gen::OpModeGuard::enter(mlx_gen::OpMode::Composable);
                for (slot, pair) in slots.iter().zip(inputs[2..].chunks_exact(2)) {
                    install(&mut layer, &slot.path, &pair[0], &pair[1], scale)?;
                }
                Ok(vec![layer
                    .forward_with_attention(
                        &inputs[0],
                        &cos,
                        &sin,
                        None,
                        &inputs[1],
                        AttentionPlan::budgeted(budget).with_cancel(&cancel),
                    )
                    .map_err(mlx_error)?])
            });
            h = segment(&inputs)?.remove(0);
        }
        Ok(h)
    }
}

fn mlx_error(error: Error) -> Exception {
    Exception::custom(error.to_string())
}

pub(super) struct Sample {
    pub clean: Option<Array>,
    pub text: Array,
    pub reference: Option<Array>,
    pub ref_size: Option<(u32, u32)>,
}

pub(super) struct Draw<'a> {
    pub sample: &'a Sample,
    pub clean: &'a Array,
    pub empty: &'a Array,
    pub resolution: u32,
    pub normal: f32,
    pub uniform: f32,
    pub key: Array,
}

pub(super) fn loss_and_grads(
    dit: &mut Ideogram4Transformer,
    slots: &Slots,
    params: &LoraParams,
    recipe: &contract::Recipe,
    cfg: &TrainingConfig,
    draw: Draw<'_>,
    cancel: &CancelFlag,
) -> Result<(f32, LoraParams)> {
    let _composable = mlx_gen::OpModeGuard::enter(mlx_gen::OpMode::Composable);
    let sample = draw.sample;
    let mode = recipe.conditioning(draw.uniform)?;
    let (text, reference) = mode.select(&sample.text, draw.empty, sample.reference.as_ref());
    let n_text = text.shape()[1] as usize;
    let n_ref = reference.map_or(0, |r| r.shape()[1] as usize);
    recipe.conditioning_padding(n_text, n_ref)?;
    let refs = if let (Some(_), Some(size)) = (reference, sample.ref_size) {
        gen_core_family::ideogram_4_6::reference_grid_position_ids([size], n_text)
    } else {
        vec![]
    };
    let grid = (draw.resolution / 16) as i32;
    let rows = grid * grid;
    let ids = crate::dev::position_ids(refs, n_text, grid, grid);
    contract::generated_rows(ids.len(), n_text + n_ref, rows as usize)?;
    let positions = Array::from_slice(ids.as_flattened(), &[1, ids.len() as i32, 3]);
    let step = contract::training_step(recipe, draw.resolution, draw.resolution, draw.normal)?;
    let noise = mlx_rs::random::normal::<f32>(draw.clean.shape(), None, None, Some(&draw.key))?
        .as_dtype(draw.clean.dtype())?;
    let sigma = Array::from_f32(step.sigma).as_dtype(draw.clean.dtype())?;
    let time = Array::from_f32(1.)
        .as_dtype(draw.clean.dtype())?
        .subtract(&sigma)?;
    let noisy = draw.clean.multiply(&time)?.add(noise.multiply(&sigma)?)?;
    let target = draw.clean.subtract(&noise)?.as_dtype(Dtype::Float32)?;
    let plan = crate::dev::dit_attention_plan(AttentionPlan::UNBOUNDED, ids.len(), cancel)
        .with_cancel(cancel);
    let scale = cfg.alpha / cfg.rank as f32;
    let loss_fn = |p: LoraParams, _: i32| -> MlxResult<Vec<Array>> {
        for slot in &slots.global {
            install(dit, &slot.path, &p[&slot.a], &p[&slot.b], scale)?;
        }
        if !cfg.gradient_checkpointing {
            for (index, layer) in slots.layers.iter().enumerate() {
                for slot in layer {
                    install(
                        dit,
                        &format!("layers.{index}.{}", slot.path),
                        &p[&slot.a],
                        &p[&slot.b],
                        scale,
                    )?;
                }
            }
        }
        // Keep projection of text/ref inside the traced function for explicitly targeted globals.
        let prep = dit
            .prepare_46(text, reference, &positions, rows)
            .map_err(mlx_error)?;
        let ck = Checkpoint {
            slots,
            params: &p,
            scale,
            cancel,
        };
        let pred = dit
            .forward_with_training(
                &noisy,
                &time.reshape(&[1])?,
                &prep,
                None,
                plan,
                None,
                cfg.gradient_checkpointing.then_some(&ck),
            )
            .map_err(mlx_error)?;
        Ok(vec![pred
            .as_dtype(Dtype::Float32)?
            .subtract(&target)?
            .square()?
            .mean(None)?])
    };
    let mut vg = keyed_value_and_grad(loss_fn);
    let result = vg(params.clone(), 0);
    cancel.check_or(|| Error::Canceled)?;
    let (loss, grads) = result?;
    // Materialize this item before a second microbatch can retain another forward/backward graph.
    mlx_gen::exec_policy::materialize_all(loss.iter().chain(grads.values()))?;
    Ok((loss[0].item::<f32>(), grads))
}
