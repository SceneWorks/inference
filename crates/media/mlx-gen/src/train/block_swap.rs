//! Shared 1-block-window trainer block-swap driver for MLX (`SW-7433` / OPT-6, E11
//! `equiv-memory`).
//!
//! Reduces MLX training weight residency from all transformer/UNet blocks to **1 block + trunk**
//! during checkpointed forward and reverse-order VJP backward (100% numerically equivalent to
//! resident checkpointed training), generalizing the gold-standard pattern shipped in
//! `mlx-gen-minimax-h3` into a single reusable driver for every MLX family trainer.
//!
//! # Algorithm
//! 1. **Materialize initial boundary state** (`crate::exec_policy::materialize_all`).
//! 2. **Streamed forward (`layer = 0..num_blocks`):**
//!    - Materialize ONLY block `layer` via `load_block(layer)`.
//!    - Run `forward_block(layer, &mut block, &saved[layer], &concrete_block_params)`.
//!    - Materialize the output boundary state via `crate::exec_policy::materialize_all` (CRITICAL
//!      on lazy MLX: cuts the lazy graph so `saved[layer + 1]` retains zero references to block
//!      `layer`'s weights!).
//!    - Drop `block` and release MLX allocator cache (`mlx_rs::memory::clear_cache()`) when
//!      `clear_cache_per_block` is enabled.
//! 3. **Tail VJP:**
//!    - Compute `(loss, tail_cotangent, tail_param_grads)` via `fallible_vjp` against
//!      `cotangent = [1.0]`, materialize, and accumulate `tail_param_grads`.
//! 4. **Reverse-order streamed backward (`layer = (0..num_blocks).rev()`):**
//!    - Materialize ONLY block `layer` via `load_block(layer)`.
//!    - Run `fallible_vjp` over `[saved[layer]..., block_params[layer]...]` against the incoming
//!      cotangent, yielding `(prev_cotangent, block_param_grads)`.
//!    - Materialize `prev_cotangent` and `block_param_grads` via
//!      `crate::exec_policy::materialize_all`, drop `block`, and clear MLX allocator cache.
//!    - Accumulate `block_param_grads` into the returned [`LoraParams`].
//! 5. **Optional upstream VJP:** callers with trainable pre-block modules (refiners, conditioners,
//!    patch/time embedders) feed `output.input_cotangents` into [`upstream_vjp`] to fold those
//!    gradients in by the exact chain rule.

use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use gen_core_train::block_residency::{
    plan_trainer_block_residency, ResolvedBlockResidency, TrainerBlockResidencyInput,
    TrainerBlockResidencyPlan,
};
use gen_core_train::TrainingConfig;
use mlx_rs::error::{Exception, Result as MlxResult};
use mlx_rs::ops::add;
use mlx_rs::transforms::fallible_vjp;
use mlx_rs::Array;

use crate::train::lora::LoraParams;
use crate::weights::Weights;
use crate::{Error, Result};

/// Diagnostics recorded over one [`streamed_checkpointed_vjp`] step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockSwapDiagnostics {
    pub residency: ResolvedBlockResidency,
    pub window_blocks: usize,
    pub total_blocks: usize,
    /// Number of forward block materializations (`total_blocks`).
    pub forward_stages: usize,
    /// Number of reverse-order backward block materializations (`total_blocks`).
    pub backward_stages: usize,
    /// Peak simultaneously live blocks (`1` when `total_blocks > 0`, `0` when empty).
    pub peak_live_blocks: usize,
    /// Number of `mlx_rs::memory::clear_cache()` evictions executed (`2 * total_blocks` when
    /// `clear_cache_per_block` is true).
    pub cache_clears: usize,
}

/// Output of one [`streamed_checkpointed_vjp`] training micro-step.
pub struct StreamedStepOutput {
    /// Scalar f32 training loss.
    pub loss: f32,
    /// Reporting-only auxiliary scalars returned by [`streamed_checkpointed_vjp_with_aux`]
    /// (materialized strictly outside the VJP trace with zero cotangents). Empty for
    /// [`streamed_checkpointed_vjp`].
    pub aux_scalars: Vec<f32>,
    /// Accumulated gradients for all block and tail trainable parameters.
    pub grads: LoraParams,
    /// Cotangent at the initial block-stack input boundary (`dL / d initial_state`), for chaining
    /// into any trainable pre-block module via [`upstream_vjp`].
    pub input_cotangents: Vec<Array>,
    /// Execution diagnostics confirming 1-block-window residency.
    pub diagnostics: BlockSwapDiagnostics,
}

/// Sorted trainable parameter keys belonging to one block (or trunk slice).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BlockParamSlice {
    pub keys: Vec<Rc<str>>,
}

impl BlockParamSlice {
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// Extract a concrete sub-map from `params` for this slice's keys.
    pub fn slice_from(&self, params: &LoraParams) -> Result<LoraParams> {
        let mut out = HashMap::with_capacity(self.keys.len());
        for key in &self.keys {
            let val = params
                .get(key)
                .ok_or_else(|| Error::Msg(format!("trainer block swap: missing param '{key}'")))?;
            out.insert(Rc::clone(key), val.clone());
        }
        Ok(out)
    }
}

/// Partition `params`'s keys into per-block [`BlockParamSlice`]s by exact key prefix (e.g.
/// `["blocks.0.", "blocks.1.", ...]`) plus a residual slice for all keys matching none of the
/// prefixes (trunk / refiner / conditioner / head targets).
///
/// Every returned slice is deterministically sorted by key so VJP primal ordering is stable.
pub fn partition_params_by_prefix(
    params: &LoraParams,
    block_prefixes: &[String],
) -> (Vec<BlockParamSlice>, BlockParamSlice) {
    let mut blocks: Vec<BlockParamSlice> = (0..block_prefixes.len())
        .map(|_| BlockParamSlice::default())
        .collect();
    let mut non_block = BlockParamSlice::default();

    let mut all_keys: Vec<Rc<str>> = params.keys().cloned().collect();
    all_keys.sort();

    for key in all_keys {
        if let Some(idx) = block_prefixes
            .iter()
            .position(|prefix| key.as_ref().starts_with(prefix.as_str()))
        {
            blocks[idx].keys.push(key);
        } else {
            non_block.keys.push(key);
        }
    }
    (blocks, non_block)
}

/// Lazy safetensors backing source for 1-block-window streaming on MLX.
///
/// Opening a fresh [`Weights`] view per block is nearly free on MLX because safetensors loading is
/// lazy per tensor, and dropping the view after draining block `layer`'s tensors guarantees no
/// refcounted `Array` handle stays alive after the block drops.
#[derive(Clone, Debug)]
pub struct LazyBlockWeights {
    files: Vec<PathBuf>,
}

impl LazyBlockWeights {
    /// Backing source from a single safetensors file.
    pub fn from_file(path: impl Into<PathBuf>) -> Self {
        Self {
            files: vec![path.into()],
        }
    }

    /// Backing source from one or more sharded safetensors files.
    pub fn from_files(files: Vec<PathBuf>) -> Result<Self> {
        if files.is_empty() {
            return Err(Error::Msg(
                "trainer block swap: lazy weights source requires at least one safetensors file"
                    .into(),
            ));
        }
        Ok(Self { files })
    }

    /// Backing source from a directory containing one or more `.safetensors` files (`SW-7433`).
    pub fn from_dir(dir: &std::path::Path) -> Result<Self> {
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| Error::Msg(format!("read {}: {e}", dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        files.sort();
        Self::from_files(files)
    }

    /// Open a fresh lazy [`Weights`] view over the backing safetensors file(s).
    pub fn open_view(&self) -> Result<Weights> {
        if self.files.len() == 1 {
            Weights::from_file(&self.files[0])
        } else {
            let source_dir = self.files[0]
                .parent()
                .unwrap_or_else(|| std::path::Path::new("."));
            Weights::from_paths(&self.files, source_dir)
        }
    }

    /// Underlying safetensors paths.
    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }
}

/// Plan block residency on MLX from a [`TrainingConfig`] and per-block frozen byte sizes.
pub fn plan_block_residency(
    cfg: &TrainingConfig,
    trunk_weight_bytes: u64,
    block_weight_bytes: Vec<u64>,
    non_block_step_bytes: u64,
    budget_bytes: Option<u64>,
) -> Result<TrainerBlockResidencyPlan> {
    let input = TrainerBlockResidencyInput::from_config(
        cfg,
        trunk_weight_bytes,
        block_weight_bytes,
        non_block_step_bytes,
        budget_bytes,
    )?;
    Ok(plan_trainer_block_residency(&input)?)
}

fn accumulate_grad(master: &mut LoraParams, key: Rc<str>, grad: Array) -> Result<()> {
    if let Some(prev) = master.remove(&key) {
        let summed = add(&prev, &grad)?;
        master.insert(key, summed);
    } else {
        master.insert(key, grad);
    }
    Ok(())
}

/// Execute one 1-block-window streamed checkpointed forward + reverse-order VJP backward step on
/// MLX.
///
/// - `num_blocks`: number of streamable blocks in the stack (`0..num_blocks`).
/// - `initial_state`: initial activation/skip tensors entering block `0`.
/// - `params`: full trainable parameter map (all keys stay resident on device).
/// - `block_slices`: per-block trainable key slices (`block_slices.len() == num_blocks`).
/// - `tail_slice`: optional trainable keys used inside `tail_loss` (empty if the tail is frozen).
/// - `clear_cache_per_block`: when `true`, calls `mlx_rs::memory::clear_cache()` after dropping
///   each block window in both forward and backward passes.
/// - `load_block`: materializes ONLY block `layer` (and is dropped before the next block loads).
/// - `forward_block`: installs the provided `LoraParams` (concrete in forward, traced in backward)
///   onto `block` and runs block `layer` on `state`, returning the next boundary state.
/// - `tail_loss`: maps the final boundary state + optional traced `tail_params` to a scalar loss.
#[allow(clippy::too_many_arguments)]
pub fn streamed_checkpointed_vjp<B, Load, Fwd, Tail>(
    num_blocks: usize,
    initial_state: Vec<Array>,
    params: &LoraParams,
    block_slices: &[BlockParamSlice],
    tail_slice: &BlockParamSlice,
    clear_cache_per_block: bool,
    load_block: Load,
    forward_block: Fwd,
    mut tail_loss: Tail,
) -> Result<StreamedStepOutput>
where
    Load: FnMut(usize) -> Result<B>,
    Fwd: FnMut(usize, &mut B, &[Array], &LoraParams) -> MlxResult<Vec<Array>>,
    Tail: FnMut(&[Array], &LoraParams) -> MlxResult<Array>,
{
    streamed_checkpointed_vjp_with_aux(
        num_blocks,
        initial_state,
        params,
        block_slices,
        tail_slice,
        clear_cache_per_block,
        0,
        load_block,
        forward_block,
        move |state, tail_params| Ok(vec![tail_loss(state, tail_params)?]),
    )
}

/// Variant of [`streamed_checkpointed_vjp`] whose `tail_loss` returns `1 + num_aux` scalar arrays:
/// element `0` is differentiated with cotangent `1.0`, while elements `1..` are reporting-only
/// scalars differentiated with cotangent `0.0` (matching `keyed_value_and_grad`) and materialized
/// strictly AFTER `fallible_vjp` exits the MLX trace.
#[allow(clippy::too_many_arguments)]
pub fn streamed_checkpointed_vjp_with_aux<B, Load, Fwd, Tail>(
    num_blocks: usize,
    initial_state: Vec<Array>,
    params: &LoraParams,
    block_slices: &[BlockParamSlice],
    tail_slice: &BlockParamSlice,
    clear_cache_per_block: bool,
    num_aux: usize,
    mut load_block: Load,
    mut forward_block: Fwd,
    mut tail_loss: Tail,
) -> Result<StreamedStepOutput>
where
    Load: FnMut(usize) -> Result<B>,
    Fwd: FnMut(usize, &mut B, &[Array], &LoraParams) -> MlxResult<Vec<Array>>,
    Tail: FnMut(&[Array], &LoraParams) -> MlxResult<Vec<Array>>,
{
    if block_slices.len() != num_blocks {
        return Err(Error::Msg(format!(
            "trainer block swap: block_slices length ({}) != num_blocks ({num_blocks})",
            block_slices.len()
        )));
    }
    if initial_state.is_empty() {
        return Err(Error::Msg(
            "trainer block swap: initial_state must contain at least one tensor".into(),
        ));
    }

    let mut live_blocks = 0usize;
    let mut peak_live_blocks = 0usize;
    let mut forward_stages = 0usize;
    let mut backward_stages = 0usize;
    let mut cache_clears = 0usize;

    // 1. Materialize initial boundary state so block 0 starts from concrete arrays.
    crate::exec_policy::materialize_all(&initial_state)?;
    let mut saved: Vec<Vec<Array>> = Vec::with_capacity(num_blocks + 1);
    saved.push(initial_state);

    // 2. Streamed forward: materialize 1 block, run with concrete params, force boundary, drop.
    for layer in 0..num_blocks {
        let mut block = load_block(layer)?;
        live_blocks += 1;
        peak_live_blocks = peak_live_blocks.max(live_blocks);
        forward_stages += 1;

        let concrete = block_slices[layer].slice_from(params)?;
        let next = forward_block(layer, &mut block, &saved[layer], &concrete)?;
        if next.is_empty() {
            return Err(Error::Msg(format!(
                "trainer block swap: block {layer} returned an empty boundary state"
            )));
        }
        // Cut the lazy graph before dropping `block` so `next` holds no reference to block weights.
        crate::exec_policy::materialize_all(&next)?;
        drop(block);
        live_blocks -= 1;
        if clear_cache_per_block {
            mlx_rs::memory::clear_cache();
            cache_clears += 1;
        }
        saved.push(next);
    }

    // 3. Tail VJP: scalar loss + initial cotangent for block `num_blocks - 1` (+ any tail grads).
    // Reporting-only auxiliary scalars receive cotangent `0.0` and are materialized outside the
    // VJP trace so `.item::<f32>()` is never invoked on an MLX tracer array.
    let last_state = saved
        .last()
        .expect("saved always holds at least initial_state");
    let last_arity = last_state.len();
    let mut tail_primals = Vec::with_capacity(last_arity + tail_slice.keys.len());
    tail_primals.extend(last_state.iter().cloned());
    for key in &tail_slice.keys {
        let p = params
            .get(key)
            .ok_or_else(|| Error::Msg(format!("trainer block swap: missing tail param '{key}'")))?;
        tail_primals.push(p.clone());
    }
    let expected_outputs = 1 + num_aux;
    let mut tail_cotangents = Vec::with_capacity(expected_outputs);
    tail_cotangents.push(Array::from_f32(1.0));
    for _ in 0..num_aux {
        tail_cotangents.push(Array::from_f32(0.0));
    }
    let (tail_outs, tail_grads) = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            let traced: LoraParams = tail_slice
                .keys
                .iter()
                .cloned()
                .zip(xs[last_arity..].iter().cloned())
                .collect();
            let outs = tail_loss(&xs[..last_arity], &traced)?;
            if outs.len() != expected_outputs {
                return Err(mlx_rs::error::Exception::custom(format!(
                    "trainer block swap: tail_loss produced {} outputs, expected {expected_outputs}",
                    outs.len()
                )));
            }
            Ok(outs)
        },
        &tail_primals,
        &tail_cotangents,
    )?;
    let tail_outs_f32: Vec<Array> = tail_outs
        .into_iter()
        .map(|a| {
            if a.dtype() == mlx_rs::Dtype::Float32 {
                Ok(a)
            } else {
                a.as_dtype(mlx_rs::Dtype::Float32)
            }
        })
        .collect::<MlxResult<Vec<_>>>()?;
    let mut tail_grad_iter = tail_grads.into_iter();
    let mut cotangent: Vec<Array> = tail_grad_iter.by_ref().take(last_arity).collect();
    let tail_param_grads: Vec<Array> = tail_grad_iter.collect();

    crate::exec_policy::materialize_all(
        tail_outs_f32
            .iter()
            .chain(cotangent.iter())
            .chain(tail_param_grads.iter()),
    )?;
    let mut out_iter = tail_outs_f32.into_iter();
    let loss = out_iter
        .next()
        .ok_or_else(|| {
            Error::Msg("trainer block swap: tail_loss produced no scalar output".into())
        })?
        .item::<f32>();
    let aux_scalars: Vec<f32> = out_iter.map(|a| a.item::<f32>()).collect();

    let mut master_grads: LoraParams = HashMap::with_capacity(params.len());
    for (key, g) in tail_slice.keys.iter().cloned().zip(tail_param_grads) {
        accumulate_grad(&mut master_grads, key, g)?;
    }

    // 4. Reverse-order streamed backward: re-materialize 1 block, run VJP, materialize grads, drop.
    for layer in (0..num_blocks).rev() {
        let mut block = load_block(layer)?;
        live_blocks += 1;
        peak_live_blocks = peak_live_blocks.max(live_blocks);
        backward_stages += 1;

        let in_state = &saved[layer];
        let in_arity = in_state.len();
        let slice = &block_slices[layer];
        let mut primals = Vec::with_capacity(in_arity + slice.keys.len());
        primals.extend(in_state.iter().cloned());
        for key in &slice.keys {
            let p = params.get(key).ok_or_else(|| {
                Error::Msg(format!(
                    "trainer block swap: missing block {layer} param '{key}'"
                ))
            })?;
            primals.push(p.clone());
        }

        let (_, vjp_grads) = fallible_vjp(
            |xs: &[Array]| -> MlxResult<Vec<Array>> {
                let traced: LoraParams = slice
                    .keys
                    .iter()
                    .cloned()
                    .zip(xs[in_arity..].iter().cloned())
                    .collect();
                forward_block(layer, &mut block, &xs[..in_arity], &traced)
            },
            &primals,
            &cotangent,
        )?;
        let mut vjp_iter = vjp_grads.into_iter();
        let next_cotangent: Vec<Array> = vjp_iter.by_ref().take(in_arity).collect();
        if next_cotangent.len() != in_arity {
            return Err(Error::Msg(format!(
                "trainer block swap: block {layer} returned {} input cotangents, expected {in_arity}",
                next_cotangent.len()
            )));
        }
        let param_grads: Vec<Array> = vjp_iter.collect();

        // Force both incoming cotangent and this block's factor gradients before dropping `block`.
        crate::exec_policy::materialize_all(next_cotangent.iter().chain(param_grads.iter()))?;
        drop(block);
        live_blocks -= 1;
        if clear_cache_per_block {
            mlx_rs::memory::clear_cache();
            cache_clears += 1;
        }

        cotangent = next_cotangent;
        for (key, g) in slice.keys.iter().cloned().zip(param_grads) {
            accumulate_grad(&mut master_grads, key, g)?;
        }
    }

    // Re-materialize any summed gradients (only triggers if a parameter key spanned >1 block).
    if !master_grads.is_empty() {
        crate::exec_policy::materialize_all(master_grads.values())?;
    }

    let residency = if num_blocks == 0 {
        ResolvedBlockResidency::Resident
    } else {
        ResolvedBlockResidency::Streamed1Block
    };

    Ok(StreamedStepOutput {
        loss,
        aux_scalars,
        grads: master_grads,
        input_cotangents: cotangent,
        diagnostics: BlockSwapDiagnostics {
            residency,
            window_blocks: residency.window_blocks(num_blocks),
            total_blocks: num_blocks,
            forward_stages,
            backward_stages,
            peak_live_blocks,
            cache_clears,
        },
    })
}

/// Propagate `cotangents = dL / d initial_state` back through a trainable pre-block stage (e.g.
/// Z-Image's `noise_refiner` / `context_refiner`, Anima's `llm_adapter` conditioner, MiniMax-H3's
/// `token_refiner`, Qwen-Image's embedder/prefix) via one `fallible_vjp`, returning materialized
/// parameter gradients for `upstream_slice`.
pub fn upstream_vjp<F>(
    params: &LoraParams,
    upstream_slice: &BlockParamSlice,
    cotangents: &[Array],
    mut f: F,
) -> Result<LoraParams>
where
    F: FnMut(&LoraParams) -> MlxResult<Vec<Array>>,
{
    if upstream_slice.is_empty() {
        return Ok(HashMap::new());
    }
    let primals: Vec<Array> = upstream_slice
        .keys
        .iter()
        .map(|key| {
            params.get(key).cloned().ok_or_else(|| {
                Error::Msg(format!(
                    "trainer block swap: missing upstream param '{key}'"
                ))
            })
        })
        .collect::<Result<_>>()?;
    let (_, grads) = fallible_vjp(
        |xs: &[Array]| -> MlxResult<Vec<Array>> {
            let traced: LoraParams = upstream_slice
                .keys
                .iter()
                .cloned()
                .zip(xs.iter().cloned())
                .collect();
            f(&traced)
        },
        &primals,
        cotangents,
    )?;
    let out: LoraParams = upstream_slice.keys.iter().cloned().zip(grads).collect();
    crate::exec_policy::materialize_all(out.values())?;
    Ok(out)
}

/// Helper to convert any displayable error into an MLX [`Exception`] inside VJP closures.
pub fn mlx_exception(err: impl std::fmt::Display) -> Exception {
    Exception::custom(err.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::train::TrainerBlockResidency;

    #[test]
    fn partition_params_by_prefix_splits_block_and_non_block_keys_deterministically() {
        let mut params = LoraParams::new();
        for key in [
            "blocks.1.attn.to_q.lora_B.weight",
            "blocks.0.attn.to_q.lora_A.weight",
            "blocks.0.attn.to_q.lora_B.weight",
            "refiner.0.to_q.lora_A.weight",
            "blocks.1.attn.to_q.lora_A.weight",
        ] {
            params.insert(Rc::from(key), Array::from_f32(0.0));
        }
        let prefixes = vec!["blocks.0.".to_string(), "blocks.1.".to_string()];
        let (blocks, non_block) = partition_params_by_prefix(&params, &prefixes);
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[0]
                .keys
                .iter()
                .map(|k| k.as_ref())
                .collect::<Vec<_>>(),
            vec![
                "blocks.0.attn.to_q.lora_A.weight",
                "blocks.0.attn.to_q.lora_B.weight"
            ]
        );
        assert_eq!(
            blocks[1]
                .keys
                .iter()
                .map(|k| k.as_ref())
                .collect::<Vec<_>>(),
            vec![
                "blocks.1.attn.to_q.lora_A.weight",
                "blocks.1.attn.to_q.lora_B.weight"
            ]
        );
        assert_eq!(
            non_block
                .keys
                .iter()
                .map(|k| k.as_ref())
                .collect::<Vec<_>>(),
            vec!["refiner.0.to_q.lora_A.weight"]
        );
    }

    #[test]
    fn mlx_residency_planner_accounts_for_1_block_plus_trunk() {
        let mut cfg = TrainingConfig {
            gradient_checkpointing: true,
            ..TrainingConfig::default()
        };
        // 30 blocks x 300 MiB = 9 GiB + 500 MiB trunk + 2 GiB step = 11.5 GiB resident.
        let mib = 1u64 << 20;
        let blocks = vec![300 * mib; 30];

        // Budget covers resident -> Resident.
        let resident = plan_block_residency(
            &cfg,
            500 * mib,
            blocks.clone(),
            2048 * mib,
            Some(16384 * mib),
        )
        .unwrap();
        assert_eq!(resident.residency, ResolvedBlockResidency::Resident);
        assert_eq!(resident.window_blocks, 30);
        assert_eq!(
            resident.peak_device_weight_bytes,
            500 * mib + 30 * 300 * mib
        );

        // Tight budget -> auto Streamed1Block with peak = 1 block + trunk.
        let streamed = plan_block_residency(
            &cfg,
            500 * mib,
            blocks.clone(),
            2048 * mib,
            Some(8192 * mib),
        )
        .unwrap();
        assert_eq!(streamed.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(streamed.window_blocks, 1);
        assert_eq!(streamed.peak_device_weight_bytes, 500 * mib + 300 * mib);
        assert!(streamed.fits_budget);

        // Explicit Streamed1Block works under checkpointing.
        cfg.block_residency = TrainerBlockResidency::Streamed1Block;
        let explicit =
            plan_block_residency(&cfg, 500 * mib, blocks, 2048 * mib, Some(65536 * mib)).unwrap();
        assert_eq!(explicit.residency, ResolvedBlockResidency::Streamed1Block);
        assert_eq!(explicit.peak_device_weight_bytes, 500 * mib + 300 * mib);
    }
}
