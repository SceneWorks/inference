//! One H3-Image training micro-step on MLX (SW-7097): the render's own forward at one distilled
//! step, regressed onto the flow-matching target, differentiated with respect to the adapter
//! factors only.
//!
//! The forward is [`crate::h3_image::ImageDenoiser::velocity`]'s, piece for piece: `proj_in` over
//! the packed image rows, the refined caption rows in front ([`denoiser_parts`]), the 50
//! [`DitBlock`]s gathering their modulation from the run's precomputed tables at the step's AdaLN
//! indices, `norm_out` and the step's own head. Only the generated rows enter the loss.
//!
//! # Streamed, checkpointed backward (the default)
//!
//! The frozen blocks never sit in memory together. The forward walks them one at a time —
//! rebuilt from the staged tier by H3's [`DitBlockStream`], the current factors installed, run,
//! forced, dropped — keeping only each block's **input** (51 residual-width rows). The backward
//! then walks them in reverse: block `l` is rebuilt again, and one `vjp` of `block_l(h_l, θ_l)`
//! against the cotangent arriving from block `l + 1` yields the cotangent for block `l − 1` and
//! block `l`'s factor gradients. So the working set is one block's weights and one block's
//! backward, whatever the depth; the price is a second read of each block and its recompute.
//!
//! # Resident backward (`gradient_checkpointing = false`)
//!
//! The whole DiT is resident and one `keyed_value_and_grad` traces the full forward, retaining
//! every block's activations — the configuration the memory estimate refuses unless the device
//! holds all of it.
//!
//! # A trained token refiner (SW-F369)
//!
//! When a refiner leaf is a target ([`LossSpec::refiner`]), the caption's frozen
//! `context_embedder` rows are refined under the trace. Resident, the traced `loss_fn` refines them
//! itself. Streamed, the forward runs with the concrete refiner factors installed on the trunk;
//! after the block walk hands back `dL/dh_0`, one `vjp` of `[refine(embedded) | proj_in(packed)]`
//! against it yields the refiner factors' gradients.

use std::rc::Rc;

use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::ops::{add, concatenate_axis, multiply, subtract};
use mlx_rs::transforms::{fallible_vjp, keyed_value_and_grad};
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{AttentionChunkAxis, AttentionPlan, BoundedAttention};
use mlx_gen::train::lora::{LoraParams, TrainAdapter};
use mlx_gen::train::loss::reduce_loss;
use mlx_gen::{Error, Result};

use gen_core_train::h3_image::{training_mix, TrainingStep};

use crate::denoise::schedule::SigmaSchedule;
use crate::dit::block::DitBlock;
use crate::h3_image::dit::{denoiser_parts, DenoiserParts, MiniMaxH3ImageDit, Modulation};
use crate::h3_image::layout::ImageLayout;
use crate::tensor::slice_axis;

use super::training_adapter::FrozenResiduals;

/// The LoKr reconstruct dtype the H3-Image adapter install uses (the host's LyCORIS dtype, bf16),
/// so a trained LoKr round-trips through it.
pub(crate) const LOKR_DTYPE: Dtype = Dtype::Bfloat16;

/// One block's trainable factors: an adapter restricted to that block's targets (built against
/// the whole DiT, so its keys are the run's `{path}.<factor>` keys) and those keys, sorted.
pub(crate) struct BlockTrainables {
    pub(crate) adapter: Option<TrainAdapter>,
    pub(crate) keys: Vec<Rc<str>>,
}

/// The fixed install / loss settings of a run.
pub(crate) struct LossSpec<'a> {
    /// Every target (the resident path installs them all at once).
    pub(crate) adapter: &'a TrainAdapter,
    /// The frozen training adapter's residuals on the trainable targets, appended back after every
    /// trainable install ([`FrozenResiduals::reattach`]); empty without a training adapter.
    pub(crate) frozen: &'a FrozenResiduals,
    /// Per block (the streamed path installs one block's at a time).
    pub(crate) blocks: &'a [BlockTrainables],
    /// The token-refiner targets' trainables, installed on the trunk (`adapter: None` when no
    /// refiner leaf is a target and the caption rows are a constant of the step).
    pub(crate) refiner: &'a BlockTrainables,
    pub(crate) alpha: f32,
    pub(crate) rank: f32,
    pub(crate) mae: bool,
    /// The folded LoRA residual's dtype (the activation stream's under bf16 training).
    pub(crate) lora_dtype: Option<Dtype>,
    /// Streamed + checkpointed (`true`) or resident (`false`).
    pub(crate) streamed: bool,
    /// Attention chunked on whole heads, each chunk recomputed in the backward, at inference rung
    /// 3's plan (E20): no attention call ever holds the whole `[56, S, S]` score domain.
    pub(crate) chunked_attention: bool,
}

/// One micro-step's inputs.
pub(crate) struct StepInputs<'a> {
    /// The caption's layer-50 context `[1, T, 5120]`.
    pub(crate) context: &'a Array,
    pub(crate) layout: &'a ImageLayout,
    /// The packed image stream `[1, num_packed_image_rows, 96]`, float32: an edit's noised
    /// reference rows, then the noised target.
    pub(crate) packed: &'a Array,
    /// The regression target over the generated rows, `x0 − ε`, float32.
    pub(crate) target: &'a Array,
    pub(crate) step: TrainingStep,
}

/// The noised target rows and the regression target at `step`: `x_σ = (1 − σ)·x0 + σ·ε`, target
/// `x0 − ε` ([`gen_core_train::h3_image`]'s contract), in float32.
pub(crate) fn noised_rows(x0: &Array, noise: &Array, step: TrainingStep) -> Result<(Array, Array)> {
    let (data, noise_coef) = training_mix(step.sigma);
    let x0 = x0.as_dtype(Dtype::Float32)?;
    let noise = noise.as_dtype(Dtype::Float32)?;
    let x_t = add(
        &multiply(&x0, Array::from_f32(data))?,
        &multiply(&noise, Array::from_f32(noise_coef))?,
    )?;
    Ok((x_t, subtract(&x0, &noise)?))
}

/// A one-block adapter host: `transformer_blocks.{index}.<leaf>` resolves on `block`, so a block's
/// [`TrainAdapter`] installs on a block rebuilt outside the DiT.
pub(crate) struct BlockHost<'a> {
    pub(crate) index: usize,
    pub(crate) block: &'a mut DitBlock,
}

impl AdaptableHost for BlockHost<'_> {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["transformer_blocks", i, rest @ ..] if i.parse::<usize>().ok()? == self.index => {
                self.block.adaptable_mut(rest)
            }
            _ => None,
        }
    }
}

fn mlx_err(e: impl std::fmt::Display) -> Exception {
    Exception::custom(e.to_string())
}

/// The per-step constants of the forward: the refined caption rows, rotary tables and gather
/// indices for `inputs.layout`.
pub(crate) fn parts(dit: &mut MiniMaxH3ImageDit, inputs: &StepInputs<'_>) -> Result<DenoiserParts> {
    denoiser_parts(
        dit,
        inputs.layout,
        inputs.context,
        &SigmaSchedule::h3_image_distilled()?,
    )
}

/// `[text | proj_in(image)]` — the stack's input.
pub(crate) fn stack_input(
    dit: &MiniMaxH3ImageDit,
    parts: &DenoiserParts,
    packed: &Array,
) -> Result<Array> {
    stack_input_from(dit, &parts.text_rows, packed)
}

/// [`stack_input`] over explicit refined text rows (the traced refiner's, SW-F369).
fn stack_input_from(dit: &MiniMaxH3ImageDit, text_rows: &Array, packed: &Array) -> Result<Array> {
    let stream = text_rows.dtype();
    let image = dit
        .projections()
        .proj_in
        .forward(packed)?
        .as_dtype(stream)?;
    Ok(concatenate_axis(&[text_rows.clone(), image], 1)?)
}

/// The refiner trainables' factors from `params` (concrete or traced), installed on the trunk's
/// refiner leaves, the frozen training-adapter residuals appended back. A no-op without refiner
/// targets.
fn install_refiner<H: AdaptableHost>(
    host: &mut H,
    params: &LoraParams,
    spec: &LossSpec<'_>,
) -> MlxResult<()> {
    if let Some(adapter) = &spec.refiner.adapter {
        adapter.install_as(
            &mut *host,
            params,
            spec.alpha,
            spec.rank,
            spec.lora_dtype,
            LOKR_DTYPE,
        )?;
        spec.frozen.reattach_refiner(host)?;
    }
    Ok(())
}

/// The refiner factors' gradients against `cotangent = dL/dh_0`: one `vjp` of
/// `[refine(embedded) | proj_in(packed)]` with the refiner's factors traced. The concrete factors
/// are re-installed afterwards, so no traced array stays on the trunk.
fn refiner_vjp(
    dit: &mut MiniMaxH3ImageDit,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    embedded: &Array,
    packed: &Array,
    cotangent: &Array,
) -> Result<FactorGrads> {
    let keys = &spec.refiner.keys;
    let primals = keys
        .iter()
        .map(|key| {
            params
                .get(key)
                .cloned()
                .ok_or_else(|| Error::Msg(format!("LoRA param missing: {key}")))
        })
        .collect::<Result<Vec<_>>>()?;
    let (_, grads) = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            let traced: LoraParams = keys.iter().cloned().zip(xs.iter().cloned()).collect();
            install_refiner(&mut *dit, &traced, spec)?;
            let dit: &MiniMaxH3ImageDit = dit;
            let text = dit.refine_text(embedded).map_err(mlx_err)?;
            Ok(vec![stack_input_from(dit, &text, packed).map_err(mlx_err)?])
        },
        &primals,
        std::slice::from_ref(cotangent),
    )?;
    install_refiner(dit, params, spec)?;
    let grads: FactorGrads = keys.iter().cloned().zip(grads).collect();
    mlx_gen::exec_policy::materialize_all(grads.iter().map(|(_, g)| g))?;
    Ok(grads)
}

/// The attention plan every training block runs under: [`AttentionChunkAxis::HeadsRecomputed`] at
/// the training budget ([`super::memory::training_attention_budget`]) when chunked.
pub(crate) fn attention(spec: &LossSpec<'_>, seq_len: u64) -> BoundedAttention<'static> {
    if spec.chunked_attention {
        BoundedAttention::new(
            AttentionPlan::budgeted(super::memory::training_attention_budget(seq_len)),
            AttentionChunkAxis::HeadsRecomputed,
        )
    } else {
        BoundedAttention::UNBOUNDED
    }
}

/// Block `layer` at the step's indices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_block(
    dit: &MiniMaxH3ImageDit,
    block: &DitBlock,
    layer: usize,
    x: &Array,
    modulation: &Modulation,
    parts: &DenoiserParts,
    step: usize,
    bounded: BoundedAttention<'_>,
) -> Result<Array> {
    block.forward_bounded(
        x,
        modulation.cache.modulation(layer)?,
        &parts.adaln_indices[step],
        dit.rope(),
        &parts.tables,
        bounded,
    )
}

/// `norm_out`, the step's head over the image rows, and the loss over the generated rows.
pub(crate) fn tail_loss(
    dit: &MiniMaxH3ImageDit,
    x: &Array,
    modulation: &Modulation,
    parts: &DenoiserParts,
    inputs: &StepInputs<'_>,
    mae: bool,
) -> Result<Array> {
    let step = inputs.step.index;
    let x =
        dit.projections()
            .norm_out
            .apply(x, &modulation.norm_out, &parts.timestep_indices[step])?;
    let layout = inputs.layout;
    let text = layout.num_text_tokens();
    let rows = layout.num_packed_image_rows();
    let image = slice_axis(&x, 1, text, text + rows)?;
    let v = dit.projections().pdd_heads.select(step)?.forward(&image)?;
    let generated =
        slice_axis(&v, 1, layout.num_reference_rows(), rows)?.as_dtype(Dtype::Float32)?;
    Ok(reduce_loss(
        &subtract(&generated, inputs.target)?,
        None,
        mae,
    )?)
}

/// One micro-step's `(loss, gradients)` at `params`.
pub(crate) fn loss_and_grads(
    dit: &mut MiniMaxH3ImageDit,
    modulation: &Modulation,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
) -> Result<(f32, LoraParams)> {
    // One SwiGLU implementation for the untraced forward and every traced graph.
    let _eager = crate::dit::layers::EagerSwigluScope::enter();
    let refine = spec.refiner.adapter.is_some();
    // The forward's refined caption rows run with this step's concrete refiner factors.
    install_refiner(&mut *dit, params, spec)?;
    let parts = parts(dit, inputs)?;
    // The frozen `context_embedder` rows the traced refiner starts from.
    let embedded = refine
        .then(|| dit.embed_context_rows(inputs.context))
        .transpose()?;
    // Every array the step's graph shares across blocks is forced before the graph is built, so
    // no block re-derives a lazy shared input inside it.
    mlx_gen::exec_policy::materialize_all(
        [
            &parts.text_rows,
            &parts.tables.cos,
            &parts.tables.sin,
            &parts.adaln_indices[inputs.step.index],
            &parts.timestep_indices[inputs.step.index],
        ]
        .into_iter()
        .chain(embedded.as_ref()),
    )?;
    if spec.streamed {
        let (loss, mut grads, cotangent) =
            streamed_backward(dit, modulation, &parts, params, spec, inputs, None)?;
        if let Some(embedded) = &embedded {
            grads.extend(refiner_vjp(
                dit,
                params,
                spec,
                embedded,
                inputs.packed,
                &cotangent,
            )?);
        }
        Ok((loss, grads))
    } else {
        resident_loss_and_grads(
            dit,
            modulation,
            &parts,
            embedded.as_ref(),
            params,
            spec,
            inputs,
        )
    }
}

/// The resident backward. `embedded` (a trained refiner) makes the traced `loss_fn` refine the
/// caption itself, so the refiner factors installed by `spec.adapter` are differentiated too.
fn resident_loss_and_grads(
    dit: &mut MiniMaxH3ImageDit,
    modulation: &Modulation,
    parts: &DenoiserParts,
    embedded: Option<&Array>,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
) -> Result<(f32, LoraParams)> {
    if dit.is_deferred() {
        return Err(Error::Msg(
            "minimax_h3_image trainer: the resident backward needs a resident DiT".into(),
        ));
    }
    let bounded = attention(spec, inputs.layout.seq_len() as u64);
    let loss_fn = |p: LoraParams, _: i32| -> MlxResult<Vec<Array>> {
        spec.adapter.install_as(
            &mut *dit,
            &p,
            spec.alpha,
            spec.rank,
            spec.lora_dtype,
            LOKR_DTYPE,
        )?;
        spec.frozen.reattach(&mut *dit, None)?;
        let dit: &MiniMaxH3ImageDit = dit;
        let mut x = match embedded {
            Some(embedded) => {
                let text = dit.refine_text(embedded).map_err(mlx_err)?;
                stack_input_from(dit, &text, inputs.packed)
            }
            None => stack_input(dit, parts, inputs.packed),
        }
        .map_err(mlx_err)?;
        for (layer, block) in dit.blocks().iter().enumerate() {
            x = run_block(
                dit,
                block,
                layer,
                &x,
                modulation,
                parts,
                inputs.step.index,
                bounded,
            )
            .map_err(mlx_err)?;
        }
        Ok(vec![tail_loss(
            dit, &x, modulation, parts, inputs, spec.mae,
        )
        .map_err(mlx_err)?])
    };
    let mut vg = keyed_value_and_grad(loss_fn);
    let (value, grads) = vg(params.clone(), 0)?;
    Ok((value[0].item::<f32>(), grads))
}

/// Block `layer` rebuilt from the staged tier, by itself.
pub(crate) fn materialize(dit: &MiniMaxH3ImageDit, layer: usize) -> Result<DitBlock> {
    let stream = dit.stream().ok_or_else(|| {
        Error::Msg("minimax_h3_image trainer: the streamed backward needs a deferred DiT".into())
    })?;
    // One fresh view per block: a retained view would keep every block it ever read alive.
    let mut view = stream.open()?;
    stream.materialize(&mut view, layer)
}

/// The concrete (untraced) factors of block `layer`, installed for a forward that is not
/// differentiated.
pub(crate) fn install_concrete(
    block: &mut DitBlock,
    layer: usize,
    trainables: &BlockTrainables,
    params: &LoraParams,
    spec: &LossSpec<'_>,
) -> Result<()> {
    if let Some(adapter) = &trainables.adapter {
        let mut host = BlockHost {
            index: layer,
            block,
        };
        adapter.install_as(
            &mut host,
            params,
            spec.alpha,
            spec.rank,
            spec.lora_dtype,
            LOKR_DTYPE,
        )?;
        spec.frozen.reattach(&mut host, Some(layer))?;
    }
    Ok(())
}

/// The streamed forward: every block input `h_0..h_L`, each forced, one rebuilt block at a time
/// with the concrete factors installed.
#[allow(clippy::too_many_arguments)]
fn streamed_forward(
    dit: &MiniMaxH3ImageDit,
    modulation: &Modulation,
    parts: &DenoiserParts,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
    bounded: BoundedAttention<'_>,
) -> Result<Vec<Array>> {
    let layers = dit.num_layers();
    let step = inputs.step.index;
    let mut saved = Vec::with_capacity(layers + 1);
    let h0 = stack_input(dit, parts, inputs.packed)?;
    mlx_gen::exec_policy::materialize(&h0)?;
    saved.push(h0);
    for layer in 0..layers {
        let mut block = materialize(dit, layer)?;
        install_concrete(&mut block, layer, &spec.blocks[layer], params, spec)?;
        let h = run_block(
            dit,
            &block,
            layer,
            &saved[layer],
            modulation,
            parts,
            step,
            bounded,
        )?;
        mlx_gen::exec_policy::materialize(&h)?;
        drop(block);
        saved.push(h);
    }
    Ok(saved)
}

/// The loss alone, untraced: the streamed forward, then the tail — the function
/// [`loss_and_grads`]'s streamed path reports and differentiates, without the backward (the
/// gradient gate's finite differences).
#[cfg(test)]
pub(crate) fn streamed_loss(
    dit: &mut MiniMaxH3ImageDit,
    modulation: &Modulation,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
) -> Result<f32> {
    let _eager = crate::dit::layers::EagerSwigluScope::enter();
    install_refiner(&mut *dit, params, spec)?;
    let parts = parts(dit, inputs)?;
    let dit: &MiniMaxH3ImageDit = dit;
    let bounded = attention(spec, inputs.layout.seq_len() as u64);
    let saved = streamed_forward(dit, modulation, &parts, params, spec, inputs, bounded)?;
    let last = saved.last().expect("the stack output was saved");
    Ok(tail_loss(dit, last, modulation, &parts, inputs, spec.mae)?.item::<f32>())
}

/// A block's factor gradients, in its trainables' key order.
pub(crate) type FactorGrads = Vec<(Rc<str>, Array)>;

/// One block's backward: `vjp` of `block(input, θ_block)` against the cotangent of its output.
/// Returns the input's cotangent and the block's factor gradients, in its trainables' key order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn block_vjp(
    dit: &MiniMaxH3ImageDit,
    block: &mut DitBlock,
    layer: usize,
    trainables: &BlockTrainables,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    modulation: &Modulation,
    parts: &DenoiserParts,
    step: usize,
    bounded: BoundedAttention<'_>,
    input: Array,
    cotangent: &Array,
) -> Result<(Array, FactorGrads)> {
    let mut primals = Vec::with_capacity(1 + trainables.keys.len());
    primals.push(input);
    for key in &trainables.keys {
        primals.push(
            params
                .get(key)
                .ok_or_else(|| Error::Msg(format!("LoRA param missing: {key}")))?
                .clone(),
        );
    }
    let (_, grads) = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            if let Some(adapter) = &trainables.adapter {
                let traced: LoraParams = trainables
                    .keys
                    .iter()
                    .cloned()
                    .zip(xs[1..].iter().cloned())
                    .collect();
                let mut host = BlockHost {
                    index: layer,
                    block: &mut *block,
                };
                adapter.install_as(
                    &mut host,
                    &traced,
                    spec.alpha,
                    spec.rank,
                    spec.lora_dtype,
                    LOKR_DTYPE,
                )?;
                spec.frozen.reattach(&mut host, Some(layer))?;
            }
            Ok(vec![run_block(
                dit, block, layer, &xs[0], modulation, parts, step, bounded,
            )
            .map_err(mlx_err)?])
        },
        &primals,
        std::slice::from_ref(cotangent),
    )?;
    let mut grads = grads.into_iter();
    let input_cotangent = grads.next().ok_or_else(|| {
        Error::Msg(format!(
            "minimax_h3_image trainer: block {layer} returned no input cotangent"
        ))
    })?;
    Ok((
        input_cotangent,
        trainables.keys.iter().cloned().zip(grads).collect(),
    ))
}

/// The loss's directional derivative along `dir` by **forward mode**, streamed: block `l` rebuilt
/// from the tier, then one `jvp` of `block(h_l, θ_l)` with tangents `(ṫ_l, dir_l)` — `ṫ_l` the
/// tangent arriving from block `l − 1` (zero into block 0: the stack input does not depend on the
/// factors), `dir_l` the direction's slice on block `l`'s factors — yields `(h_{l+1}, ṫ_{l+1})`;
/// a last `jvp` of the tail turns `ṫ_L` into the loss tangent. The block function, the install and
/// the attention plan are the trainer's ([`block_vjp`]'s twin), so this is the forward-mode
/// derivative of the very function the streamed backward differentiates — with no step size,
/// the gradient gate's arbiter where a finite difference's truncation error is too large.
#[cfg(test)]
pub(crate) fn streamed_jvp(
    dit: &mut MiniMaxH3ImageDit,
    modulation: &Modulation,
    params: &LoraParams,
    dir: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
) -> Result<f32> {
    use mlx_rs::transforms::fallible_jvp;
    let _eager = crate::dit::layers::EagerSwigluScope::enter();
    let parts = parts(dit, inputs)?;
    let dit: &MiniMaxH3ImageDit = dit;
    let step = inputs.step.index;
    let bounded = attention(spec, inputs.layout.seq_len() as u64);
    let mut h = stack_input(dit, &parts, inputs.packed)?;
    let mut tangent = mlx_rs::ops::zeros_like(&h)?;
    mlx_gen::exec_policy::materialize_all([&h, &tangent])?;
    for layer in 0..dit.num_layers() {
        let trainables = &spec.blocks[layer];
        let mut primals = vec![h.clone()];
        let mut tangents = vec![tangent.clone()];
        for key in &trainables.keys {
            let missing = || Error::Msg(format!("LoRA param missing: {key}"));
            primals.push(params.get(key).ok_or_else(missing)?.clone());
            tangents.push(dir.get(key).ok_or_else(missing)?.clone());
        }
        let mut block = materialize(dit, layer)?;
        let (outputs, jvps) = fallible_jvp(
            |xs: &[Array]| -> MlxResult<Vec<Array>> {
                if let Some(adapter) = &trainables.adapter {
                    let traced: LoraParams = trainables
                        .keys
                        .iter()
                        .cloned()
                        .zip(xs[1..].iter().cloned())
                        .collect();
                    let mut host = BlockHost {
                        index: layer,
                        block: &mut block,
                    };
                    adapter.install_as(
                        &mut host,
                        &traced,
                        spec.alpha,
                        spec.rank,
                        spec.lora_dtype,
                        LOKR_DTYPE,
                    )?;
                    spec.frozen.reattach(&mut host, Some(layer))?;
                }
                Ok(vec![run_block(
                    dit, &block, layer, &xs[0], modulation, &parts, step, bounded,
                )
                .map_err(mlx_err)?])
            },
            &primals,
            &tangents,
        )?;
        h = outputs.into_iter().next().ok_or_else(|| {
            Error::Msg(format!(
                "minimax_h3_image trainer: block {layer} jvp returned no output"
            ))
        })?;
        tangent = jvps.into_iter().next().ok_or_else(|| {
            Error::Msg(format!(
                "minimax_h3_image trainer: block {layer} jvp returned no tangent"
            ))
        })?;
        mlx_gen::exec_policy::materialize_all([&h, &tangent])?;
        drop(block);
    }
    let (_, jvps) = fallible_jvp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            Ok(vec![tail_loss(
                dit, &xs[0], modulation, &parts, inputs, spec.mae,
            )
            .map_err(mlx_err)?])
        },
        &[h],
        &[tangent],
    )?;
    let loss_tangent = jvps.into_iter().next().ok_or_else(|| {
        Error::Msg("minimax_h3_image trainer: the tail jvp returned no tangent".into())
    })?;
    Ok(loss_tangent.item::<f32>())
}

/// The streamed backward over the DiT blocks. `trace`, when given, receives the cotangent of every
/// block's output `(l + 1, dL/dh_{l+1})` from the stack output down, then block 0's input
/// `(0, dL/dh_0)` — the gradient gate's per-boundary diagnostic. The trainer itself calls
/// `streamed_backward` (through [`loss_and_grads`]), which also returns `dL/dh_0`.
#[cfg(test)]
pub(crate) fn streamed_loss_and_grads(
    dit: &mut MiniMaxH3ImageDit,
    modulation: &Modulation,
    parts: &DenoiserParts,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
    trace: Option<&mut Vec<(usize, Array)>>,
) -> Result<(f32, LoraParams)> {
    let (loss, grads, _) = streamed_backward(dit, modulation, parts, params, spec, inputs, trace)?;
    Ok((loss, grads))
}

/// The streamed backward over the DiT blocks, returning the loss, the block factors' gradients and
/// `dL/dh_0` — the stack input's cotangent a trained refiner's `vjp` continues from.
fn streamed_backward(
    dit: &mut MiniMaxH3ImageDit,
    modulation: &Modulation,
    parts: &DenoiserParts,
    params: &LoraParams,
    spec: &LossSpec<'_>,
    inputs: &StepInputs<'_>,
    mut trace: Option<&mut Vec<(usize, Array)>>,
) -> Result<(f32, LoraParams, Array)> {
    let dit: &MiniMaxH3ImageDit = dit;
    let layers = dit.num_layers();
    if spec.blocks.len() != layers {
        return Err(Error::Msg(format!(
            "minimax_h3_image trainer: {} block trainables for a {layers}-block stack",
            spec.blocks.len()
        )));
    }
    let step = inputs.step.index;
    let bounded = attention(spec, inputs.layout.seq_len() as u64);

    // Forward: keep every block's input, forced, and nothing else.
    let mut saved = streamed_forward(dit, modulation, parts, params, spec, inputs, bounded)?;

    // The tail's loss and its cotangent into the last block's output.
    let last = saved.pop().expect("the stack output was saved");
    let (value, grads) = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            Ok(vec![tail_loss(
                dit, &xs[0], modulation, parts, inputs, spec.mae,
            )
            .map_err(mlx_err)?])
        },
        &[last],
        &[Array::from_f32(1.0)],
    )?;
    let loss = value[0].item::<f32>();
    let mut cotangent = grads.into_iter().next().ok_or_else(|| {
        Error::Msg("minimax_h3_image trainer: the tail returned no cotangent".into())
    })?;
    mlx_gen::exec_policy::materialize(&cotangent)?;
    if let Some(trace) = trace.as_deref_mut() {
        trace.push((layers, cotangent.clone()));
    }

    // Backward: block `l` again, one vjp against the cotangent from block `l + 1`.
    let mut out = LoraParams::new();
    for layer in (0..layers).rev() {
        let input = saved.pop().expect("one saved input per block");
        let trainables = &spec.blocks[layer];
        let mut block = materialize(dit, layer)?;
        let (next, block_grads) = block_vjp(
            dit, &mut block, layer, trainables, params, spec, modulation, parts, step, bounded,
            input, &cotangent,
        )?;
        cotangent = next;
        let mut forced: Vec<&Array> = block_grads.iter().map(|(_, g)| g).collect();
        if layer > 0 {
            forced.push(&cotangent);
        }
        mlx_gen::exec_policy::materialize_all(forced)?;
        drop(block);
        out.extend(block_grads);
        if let Some(trace) = trace.as_deref_mut() {
            trace.push((layer, cotangent.clone()));
        }
    }
    Ok((loss, out, cotangent))
}
