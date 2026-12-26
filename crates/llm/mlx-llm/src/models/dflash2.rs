//! The DFlash2 block draft on MLX (epic SW-F360, story SW-7194) — a port of the MIT z-lab DFlash
//! reference's `DFlash2DraftModel` (`dflash/model_mlx.py` @ `07ebd93d`: `GroupedDynamicCausalConv`,
//! `DFlash2DecoderLayer`, `CandidateSelector`), the architecture Inco's Apache-2.0 Splash runs on
//! Metal (`runtime/model/DFlashDraft.cpp`, `ops/DraftSelector.cpp`).
//!
//! The draft reads the target's tapped rows as every block draft does
//! ([`crate::models::block_draft`]): `fc` + `hidden_norm` fuse the five tapped layers into the
//! context, whose roped keys and values each draft layer caches over the 2,048-token window
//! (E5). A block `[anchor, mask × (block_size - 1)]` — the trained block whatever the depth, cut
//! short only at the token budget's end — embedded by the target, runs through the draft layers
//! in **one parallel pass**. In the drafts for Qwen3.8 (`is_causal: false`) every block row attends
//! to the whole block, in the one for Qwen4 (`is_causal: true`) to the rows up to itself, and the
//! block is only as long as the depth. Both attend to the context rows the window still covers. Each
//! layer wraps its attention and its MLP in a **two-tap dynamic convolution**: a grouped causal
//! convolution over the block whose per-position, per-group taps are a learned base kernel plus a
//! projection of the row, applied once before the sublayer (`prepare`) and once to its output
//! (`finish`).
//!
//! The **candidate-path selector** then keeps each draft row's top-`K` candidates under the
//! target's LM head and scores the edge from a predecessor token `p` to a candidate `c` at row
//! `i` as `unary(c) + Σ_r pred[p]_r · h_i,r · succ[c]_r` (rank-256 codebooks, `h_i` the row's
//! selector projection). [`DFlash2Draft::table`] scores every candidate of a row against every
//! candidate of the row before (row 0 against the anchor), the same `[rows, K, K]` table a DSpine
//! draft yields: the proposer walks it (greedy: the argmax path the reference takes; sampled: a
//! draw from each scored row), and the candidates are the tree verifier's (SW-7196).
//!
//! Scores are computed in f32 (the reference keeps BF16 logits and edges); the verifier commits
//! only the target's tokens, so the draft's rounding moves acceptance, never the output.

use mlx_layers::KernelLaunch;
use mlx_rs::fast::MetalKernel;
use mlx_rs::ops::indexing::{take_along_axis, TryIndexOp};
use mlx_rs::ops::{add, argpartition_axis, concatenate_axis, multiply, sort_axis, tanh};
use mlx_rs::{Array, Dtype, Stream};
use std::sync::OnceLock;

use core_llm::{BlockDraftConfig, BlockDraftHead, BlockDraftPrecision, BlockDraftRefusal};

use crate::error::{Error, Result};
use crate::models::block_draft::{
    bf16, compute_block_draft_identity, draft_norm, draft_rope_dtype, f32, glimmer_arithmetic,
    identity_from_config, rows_from, BlockDraftContext, BlockDraftIdentity, ContextWriter,
    DraftLayer, GroupReader,
};
use crate::primitives::attention::AttnMask;
use crate::primitives::decode_kernels;
use crate::primitives::projection::{Projection, QuantGrid, QuantSpec};
use crate::primitives::rope::Rope;
use crate::primitives::{contiguous, stream_is_gpu, Weights};

/// The additive mask's blocked value (the attention primitives' own).
const MASK_NEG: f32 = -1e30;

/// The block forward's activation dtype: its queries, keys and values are BF16, so its additive
/// mask is too (MLX's fused attention needs a mask that promotes to the output dtype).
const ATTN_DTYPE: Dtype = Dtype::Bfloat16;

/// One grouped dynamic causal convolution (`GroupedDynamicCausalConv`): a `[2, taps, hidden]`
/// base kernel (stage × tap) and the projection that gives every row its own per-group taps.
#[derive(Debug)]
struct DynamicConv {
    base_kernel: Array,
    kernel_projection: Projection,
    /// Accumulate `kernel_projection` in FP32 and round once ([`glimmer_arithmetic`]).
    fp32: bool,
}

/// One DFlash2 layer: the Qwen3 body and its two convolutions.
#[derive(Debug)]
struct DFlash2Layer {
    body: DraftLayer,
    attention_conv: DynamicConv,
    mlp_conv: DynamicConv,
}

/// A loaded DFlash2 draft.
#[derive(Debug)]
pub struct DFlash2Draft {
    cfg: BlockDraftConfig,
    precision: Option<BlockDraftPrecision>,
    fc: Projection,
    hidden_norm: Array,
    layers: Vec<DFlash2Layer>,
    norm: Array,
    /// `candidate_selector.hidden_projection` `[R, hidden]`.
    selector: Projection,
    /// `candidate_selector.predecessor_codebook` / `successor_codebook` `[vocab, R]`, BF16.
    predecessor: Array,
    successor: Array,
    rope: Rope,
    taps: usize,
    group_size: usize,
    causal: bool,
    embedding_scale: f32,
    output_multiplier: f32,
    softcap: Option<f32>,
    identity: OnceLock<BlockDraftIdentity>,
    pub(crate) official: Option<core_llm::glimmer::draft::DraftIdentity>,
}

/// Rows `0..n` of `[1, T, ..]` along axis 1.
fn first_rows(a: &Array, n: i32) -> Result<Array> {
    Ok(a.take_axis(&Array::arange::<i32, i32>(0, n, None)?, 1)?)
}

/// `index` along `axis`, the axis kept at size 1.
fn at(a: &Array, index: i32, axis: i32) -> Result<Array> {
    Ok(a.take_axis(Array::from_slice(&[index], &[1]), axis)?)
}

/// Fused 2-tap grouped dynamic causal convolution on Metal (GPU streams), accumulating in `f32`
/// across both taps without per-tap `zeros`/`concatenate_axis`/`take_axis` allocations. Supports both
/// 4D/2D single-stage inputs (`stages = 1, stage = 0`) and 5D/3D two-stage inputs (`stages = 2,
/// stage = 0 | 1`). Returns `Ok(None)` when the fallback path should run instead.
fn convolve_metal(
    hidden: &Array,
    dynamic: &Array,
    base: &Array,
    group_size: usize,
    stages: i32,
    stage: i32,
) -> Result<Option<Array>> {
    let s = hidden.shape();
    if s.len() != 3 {
        return Ok(None);
    }
    let (b, t, h) = (s[0], s[1], s[2]);
    let gs = i32::try_from(group_size)
        .map_err(|_| Error::Config("conv_group_size overflows i32".into()))?;
    if b <= 0 || t <= 0 || h <= 0 || gs <= 0 || h % gs != 0 {
        return Ok(None);
    }
    let groups = h / gs;
    let dt = hidden.dtype();
    if !matches!(dt, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16) {
        return Ok(None);
    }
    let stream = Stream::task_local_or_default();
    if !stream_is_gpu(&stream) {
        return Ok(None);
    }
    let expected_ok = match stages {
        1 => stage == 0 && base.shape() == [2, h] && dynamic.shape() == [b, t, 2, groups],
        2 => {
            (stage == 0 || stage == 1)
                && base.shape() == [2, 2, h]
                && dynamic.shape() == [b, t, 2, 2, groups]
        }
        _ => false,
    };
    if !expected_ok {
        return Ok(None);
    }
    let Some(total) = b.checked_mul(t).and_then(|v| v.checked_mul(h)) else {
        return Ok(None);
    };
    let hidden_c = contiguous(hidden)?;
    let dyn_cast = if dynamic.dtype() == dt {
        dynamic.clone()
    } else {
        dynamic.as_dtype(dt)?
    };
    let dyn_c = contiguous(&dyn_cast)?;
    let base_cast = if base.dtype() == dt {
        base.clone()
    } else {
        base.as_dtype(dt)?
    };
    let base_c = contiguous(&base_cast)?;

    const SOURCE: &str = r#"
    uint idx = thread_position_in_grid.x;
    int total = B * STEPS * H;
    if (idx >= uint(total)) return;
    int c = int(idx) % H;
    int rem = int(idx) / H;
    int step = rem % STEPS;
    int batch = rem / STEPS;
    int g = c / GS;
    int base_off0 = (STAGE * 2) * H + c;
    int base_off1 = base_off0 + H;
    int dyn_off0 = (((batch * STEPS + step) * STAGES + STAGE) * 2) * GROUPS + g;
    int dyn_off1 = dyn_off0 + GROUPS;
    float w0 = static_cast<float>(base[base_off0]) + static_cast<float>(dyn_w[dyn_off0]);
    float acc = w0 * static_cast<float>(hidden[idx]);
    if (step > 0) {
        float w1 = static_cast<float>(base[base_off1]) + static_cast<float>(dyn_w[dyn_off1]);
        acc += w1 * static_cast<float>(hidden[int(idx) - H]);
    }
    out[idx] = static_cast<T>(acc);
"#;
    thread_local! {
        static KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
            const { std::cell::OnceCell::new() };
    }
    mlx_layers::exec_policy::prepare_retained_compilation_thread();
    let tg = total.clamp(1, 256);
    let mut outputs = KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sc_dflash2_convolve2_v1",
                    &["hidden", "dyn_w", "base"],
                    &["out"],
                    SOURCE,
                    "",
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("DFlash2 convolve2 kernel: {e}")))?;
        Ok(kernel
            .apply()
            .inputs([&hidden_c, &dyn_c, &base_c])
            .output_shape([b, t, h], dt)
            .template_arg("T", dt)
            .template_arg("B", b)
            .template_arg("STEPS", t)
            .template_arg("H", h)
            .template_arg("GS", gs)
            .template_arg("GROUPS", groups)
            .template_arg("STAGES", stages)
            .template_arg("STAGE", stage)
            .launch(
                "sc_dflash2_convolve2_v1",
                &[&hidden_c, &dyn_c, &base_c],
                [total, 1, 1],
                [tg, 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(outputs.pop())
}

/// The reference's `_grouped_dynamic_convolve`: `hidden` `[1, T, H]` viewed as `G` groups of
/// `group_size` channels; output row `t` sums, over taps `o`, `(base[o] + dynamic[t, o, g]) ·
/// hidden[t - o]` (zero before the block), in the reference's order and dtype.
fn convolve(hidden: &Array, dynamic: &Array, base: &Array, group_size: usize) -> Result<Array> {
    if let Some(fused) = convolve_metal(hidden, dynamic, base, group_size, 1, 0)? {
        return Ok(fused);
    }
    convolve_reference(hidden, dynamic, base, group_size)
}

fn convolve_reference(
    hidden: &Array,
    dynamic: &Array,
    base: &Array,
    group_size: usize,
) -> Result<Array> {
    let s = hidden.shape();
    let (t, h) = (s[1], s[2]);
    let groups = h / group_size as i32;
    let taps = base.shape()[0];
    let blocks = hidden.reshape(&[1, t, groups, group_size as i32])?;
    let dynamic = dynamic.reshape(&[1, t, taps, groups, 1])?;
    let mut out =
        Array::zeros::<f32>(&[1, t, groups, group_size as i32])?.as_dtype(hidden.dtype())?;
    for offset in 0..taps {
        let values = if offset == 0 {
            blocks.clone()
        } else {
            let zeros = Array::zeros::<f32>(&[1, offset.min(t), groups, group_size as i32])?
                .as_dtype(hidden.dtype())?;
            if offset >= t {
                zeros
            } else {
                concatenate_axis(&[&zeros, &first_rows(&blocks, t - offset)?], 1)?
            }
        };
        let kernel = base
            .try_index(offset)?
            .reshape(&[1, 1, groups, group_size as i32])?
            .as_dtype(hidden.dtype())?;
        out = add(&out, &multiply(&kernel, &values)?)?;
        let tap = at(&dynamic, offset, 2)?.reshape(&[1, t, groups, 1])?;
        out = add(&out, &multiply(&tap, &values)?)?;
    }
    Ok(out.reshape(&[1, t, h])?)
}

impl DynamicConv {
    fn load(
        r: &GroupReader<'_>,
        prefix: &str,
        quant: Option<QuantSpec>,
        fp32: bool,
    ) -> Result<Self> {
        Ok(Self {
            fp32,
            base_kernel: bf16(r.require(&format!("{prefix}.base_kernel"))?)?,
            kernel_projection: Projection::load(
                bf16(r.require(&format!("{prefix}.kernel_projection.weight"))?)?,
                quant,
            )?,
        })
    }

    fn project(&self, hidden: &Array) -> Result<Array> {
        if !self.fp32 {
            return self.kernel_projection.forward(hidden);
        }
        if let Projection::Dense { weight, bias: None } = &self.kernel_projection {
            if let Some(out) = decode_kernels::block_rows(hidden, weight)? {
                return Ok(out);
            }
        }
        let wide = self.kernel_projection.forward_upcast(&f32(hidden)?)?;
        Ok(wide.as_dtype(hidden.dtype())?)
    }

    /// `prepare`: the first-stage convolution of `hidden`, and both stages' taps
    /// `[1, T, 2, taps, G]` for [`Self::finish`].
    fn prepare(&self, hidden: &Array, taps: usize, group_size: usize) -> Result<(Array, Array)> {
        let s = hidden.shape();
        let groups = s[2] / group_size as i32;
        let dynamic = self
            .project(hidden)?
            .reshape(&[1, s[1], 2, taps as i32, groups])?;
        if taps == 2 {
            if let Some(prepared) =
                convolve_metal(hidden, &dynamic, &self.base_kernel, group_size, 2, 0)?
            {
                return Ok((prepared, dynamic));
            }
        }
        let first = at(&dynamic, 0, 2)?;
        let base = self.base_kernel.try_index(0)?;
        Ok((convolve(hidden, &first, &base, group_size)?, dynamic))
    }

    /// `finish`: the second-stage convolution of the sublayer's output with `prepare`'s taps.
    fn finish(&self, hidden: &Array, state: &Array, group_size: usize) -> Result<Array> {
        if let Some(finished) = convolve_metal(hidden, state, &self.base_kernel, group_size, 2, 1)?
        {
            return Ok(finished);
        }
        let second = at(state, 1, 2)?;
        convolve(hidden, &second, &self.base_kernel.try_index(1)?, group_size)
    }

    fn push_arrays(&self, out: &mut Vec<Array>) {
        out.push(self.base_kernel.clone());
        self.kernel_projection.push_arrays(out);
    }
}

impl DFlash2Draft {
    /// Load the DFlash2 draft in `dir` at `precision` after checking its config's tensors
    /// ([`BlockDraftConfig::check_tensors`]). The caller checks the config against its target
    /// first.
    pub fn load(
        dir: &std::path::Path,
        cfg: BlockDraftConfig,
        precision: BlockDraftPrecision,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        let mut w = Weights::from_dir(dir)
            .map_err(|e| BlockDraftRefusal::Tensors(format!("read the weights: {e}")))?;
        Self::from_weights(&mut w, cfg, Some(precision))
    }

    /// Build from `w` — quantized at `precision`, or dense BF16 for `None` (the reference the
    /// quantized tiers are compared with).
    ///
    /// The load runs group by group ([`BlockDraftConfig::load_groups`], the structure
    /// [`BlockDraftConfig::load_bytes`] prices: one group per layer, then the head) through
    /// [`Weights::materialize_groups`]: each group reads its sources on the CPU stream, verifies
    /// them, converts and releases them before the next group reads its own, so the BF16 payload
    /// is never resident beside the converted draft (sc-24245).
    pub fn from_weights(
        w: &mut Weights,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        let tensors = |e: Error| BlockDraftRefusal::Tensors(e.to_string());
        if cfg.verifier_family == Some(core_llm::BlockDraftFamily::Glimmer) {
            return Err(BlockDraftRefusal::Precision(
                "Glimmer requires the sealed original draft loader".into(),
            ));
        }
        let stored: Vec<String> = w.keys().map(str::to_string).collect();
        cfg.check_tensors(
            |name| {
                w.shape(name)
                    .map(|s| s.iter().map(|&d| d.max(0) as usize).collect())
            },
            stored.iter().map(String::as_str),
        )?;
        let groups = cfg.load_groups();
        let draft = Self::build(w, cfg, precision, &groups).map_err(tensors)?;
        w.materialize_groups(&draft.param_groups())
            .map_err(tensors)?;
        Ok(draft)
    }

    pub(crate) fn load_glimmer(
        verified: &core_llm::glimmer::draft::VerifiedDraft,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        use core_llm::glimmer::draft::DraftTier;
        let refused = |e: core_llm::Error| BlockDraftRefusal::Tensors(e.to_string());
        let tensors = |e: Error| BlockDraftRefusal::Tensors(e.to_string());
        let plan = verified.plan();
        if plan.backend() != core_llm::DecodeBackend::Mlx || plan.tier() == DraftTier::Nvfp4 {
            return Err(BlockDraftRefusal::Precision(
                "Glimmer MLX draft requires BF16 or official INT4 W4A16".into(),
            ));
        }
        verified.ensure_unchanged().map_err(refused)?;
        core_llm::check_load_canceled().map_err(refused)?;
        // Use the shared lazy safetensors reader, bypassing generic checkpoint
        // reinterpretation: the source-sealed publisher header is authoritative.
        let paths = [verified.weights().to_owned()];
        crate::load_progress::register_files(&paths);
        let raw = crate::load_progress::load(verified.weights())
            .map_err(|e| BlockDraftRefusal::Tensors(e.to_string()))?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "mlx-llm::models::dflash2::DFlash2Draft::load_glimmer",
            crate::model_input_proof::InputRole::ModelWeights,
            &paths,
        );
        let expected = plan.tensors();
        if raw.len() != expected.len()
            || expected.iter().any(|(name, (dtype, shape))| {
                let Some(array) = raw.get(name) else {
                    return true;
                };
                let dtype = match *dtype {
                    "BF16" => Dtype::Bfloat16,
                    "F16" => Dtype::Float16,
                    "U8" => Dtype::Uint8,
                    _ => return true,
                };
                array.dtype() != dtype
                    || array
                        .shape()
                        .iter()
                        .map(|&d| d as usize)
                        .ne(shape.iter().copied())
            })
        {
            return Err(BlockDraftRefusal::Tensors(
                "Glimmer MLX draft reader changed the exact original layout".into(),
            ));
        }
        let mut w = Weights::from_map(raw);
        if plan.tier() == DraftTier::Int4 {
            let packed = core_llm::glimmer::int4::Plan::from_draft(verified).map_err(refused)?;
            w = w.with_glimmer_int4(packed);
        }
        let mut draft =
            Self::build(&w, plan.config().clone(), None, &plan.load_groups()).map_err(tensors)?;
        if w.native_bindings() != plan.packed_matrices().len() as u64 || !w.unused_keys().is_empty()
        {
            return Err(BlockDraftRefusal::Tensors(
                "incomplete Glimmer draft native projection or source tensor binding".into(),
            ));
        }
        draft.official = Some(verified.identity().clone());
        draft.read_in_place();
        w.materialize_groups(&draft.param_groups())
            .map_err(tensors)?;
        verified.ensure_unchanged().map_err(refused)?;
        core_llm::check_load_canceled().map_err(refused)?;
        Ok(draft)
    }

    /// The draft over `w`, built lazily from `groups` — one per layer, then the head — each
    /// group's arrays read only from its own tensors. Only the weight-free
    /// Glimmer frequency table is evaluated here.
    fn build(
        w: &Weights,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
        groups: &[core_llm::BlockDraftLoadGroup],
    ) -> Result<Self> {
        let BlockDraftHead::DFlash2 {
            conv_kernel_size,
            conv_group_size,
            causal,
            input_embedding_scale,
            output_multiplier,
            final_logit_softcapping,
            ..
        } = cfg.head
        else {
            return Err(Error::Msg(format!(
                "a {} config is not a DFlash2 draft",
                cfg.format.label()
            )));
        };
        let layer_count = cfg.num_hidden_layers;
        if groups.len() != layer_count + 1 {
            return Err(Error::Msg(format!(
                "{} load groups for {layer_count} layers and the head",
                groups.len()
            )));
        }
        let quant = precision.map(|p| QuantSpec {
            group_size: core_llm::BLOCK_DRAFT_GROUP_SIZE as i32,
            bits: p.bits() as i32,
            grid: QuantGrid::Computed,
        });
        let fp32 = glimmer_arithmetic(&cfg);
        let layers = groups[..layer_count]
            .iter()
            .enumerate()
            .map(|(i, group)| {
                let r = GroupReader {
                    w,
                    tensors: &group.tensors,
                };
                Ok(DFlash2Layer {
                    body: DraftLayer::load(&r, i, quant)?,
                    attention_conv: DynamicConv::load(
                        &r,
                        &format!("layers.{i}.attention_conv"),
                        quant,
                        fp32,
                    )?,
                    mlp_conv: DynamicConv::load(&r, &format!("layers.{i}.mlp_conv"), quant, fp32)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let r = GroupReader {
            w,
            tensors: &groups[layer_count].tensors,
        };
        let vec = |name: &str| bf16(r.require(name)?);
        Ok(Self {
            fc: r.projection("fc.weight", quant)?,
            hidden_norm: vec("hidden_norm.weight")?,
            norm: vec("norm.weight")?,
            selector: Projection::load(vec("candidate_selector.hidden_projection.weight")?, quant)?,
            predecessor: vec("candidate_selector.predecessor_codebook")?,
            successor: vec("candidate_selector.successor_codebook")?,
            rope: if glimmer_arithmetic(&cfg) {
                Rope::glimmer(cfg.head_dim as i32, cfg.rope_theta)?
            } else {
                Rope::standard(cfg.head_dim as i32, cfg.rope_theta)
            },
            layers,
            precision,
            taps: conv_kernel_size,
            group_size: conv_group_size,
            causal,
            embedding_scale: input_embedding_scale,
            output_multiplier,
            softcap: final_logit_softcapping,
            cfg,
            identity: OnceLock::new(),
            official: None,
        })
    }

    /// Let the packed INT4 matrices of a block and of the context rows of one step be read in place. A
    /// prompt's context has more rows and keeps its unpacked tiles.
    fn read_in_place(&mut self) {
        let rows = self.cfg.block_size;
        let bodies = self.layers.iter_mut().map(|l| &mut l.body);
        for p in bodies
            .flat_map(|b| {
                [
                    &mut b.q_proj,
                    &mut b.k_proj,
                    &mut b.v_proj,
                    &mut b.o_proj,
                    &mut b.gate_proj,
                    &mut b.up_proj,
                    &mut b.down_proj,
                ]
            })
            .chain([&mut self.fc])
        {
            if let Projection::Native(mlx_layers::NativeProjection::GlimmerInt4(p)) = p {
                p.read_in_place(rows);
            }
        }
    }

    /// The rows that each packed INT4 matrix reads in place, in no particular order.
    #[cfg(test)]
    pub(crate) fn rows_in_place(&self) -> Vec<usize> {
        let bodies = self.layers.iter().map(|l| &l.body);
        bodies
            .flat_map(|b| {
                [
                    &b.q_proj,
                    &b.k_proj,
                    &b.v_proj,
                    &b.o_proj,
                    &b.gate_proj,
                    &b.up_proj,
                    &b.down_proj,
                ]
            })
            .chain([&self.fc])
            .filter_map(|p| match p {
                Projection::Native(mlx_layers::NativeProjection::GlimmerInt4(p)) => {
                    Some(p.rows_in_place())
                }
                _ => None,
            })
            .collect()
    }

    /// Lightweight immutable identity fingerprint for prefix-cache isolation.
    pub(crate) fn identity(&self) -> &BlockDraftIdentity {
        self.identity.get_or_init(|| {
            if let Some(identity) = &self.official {
                return identity_from_config(&self.cfg, None, 0, Some(identity.clone()));
            }
            compute_block_draft_identity(
                &self.cfg,
                self.precision,
                &self.fc,
                &self.hidden_norm,
                &self.norm,
                self.layers.first().map(|l| &l.body.k_norm),
                &[
                    self.layers
                        .first()
                        .map_or(&self.predecessor, |l| &l.attention_conv.base_kernel),
                    &self.predecessor,
                ],
            )
        })
    }

    /// The draft's arrays in load order ([`BlockDraftConfig::load_groups`]): one group per layer,
    /// then the head (`fc`, the outer norms and the selector).
    fn param_groups(&self) -> Vec<Vec<Array>> {
        let mut groups: Vec<Vec<Array>> = self
            .layers
            .iter()
            .map(|l| {
                let mut out = Vec::new();
                l.body.push_arrays(&mut out);
                l.attention_conv.push_arrays(&mut out);
                l.mlp_conv.push_arrays(&mut out);
                out
            })
            .collect();
        let mut head = Vec::new();
        self.fc.push_arrays(&mut head);
        self.selector.push_arrays(&mut head);
        head.extend([
            self.hidden_norm.clone(),
            self.norm.clone(),
            self.predecessor.clone(),
            self.successor.clone(),
        ]);
        groups.push(head);
        groups
    }

    /// The parsed config.
    pub fn config(&self) -> &BlockDraftConfig {
        &self.cfg
    }

    /// The load precision (`None`: dense BF16).
    pub fn precision(&self) -> Option<BlockDraftPrecision> {
        self.precision
    }

    /// Append target rows `taps` `[1, n, tap_width]` — positions `ctx.next..` — to the context,
    /// then drop rows no later block can see.
    pub fn append_context(&self, ctx: &mut BlockDraftContext, taps: &Array) -> Result<()> {
        if self.official.is_some() {
            let shape: Vec<_> = taps.shape().iter().map(|&d| d as usize).collect();
            core_llm::glimmer::draft::check_context_input(&self.cfg, ctx.next, &shape)
                .map_err(|err| Error::Msg(err.to_string()))?;
        }
        ContextWriter {
            cfg: &self.cfg,
            rope: &self.rope,
            fc: &self.fc,
            hidden_norm: &self.hidden_norm,
            layers: self.layers.iter().map(|l| &l.body).collect(),
        }
        .append(ctx, taps)
    }

    /// The attention mask of a `t`-row block at `ctx.next..` over the context's rows then the
    /// block's: a block row at position `p` sees a context row at `c` while `p - c` is inside the
    /// window, and every block row (non-causal) or the block rows up to itself (causal) — the
    /// reference's `context | block` mask. Built in [`ATTN_DTYPE`], the queries' dtype.
    fn mask(&self, ctx: &BlockDraftContext, t: i32) -> Result<Option<Array>> {
        let rows = ctx.rows();
        let window = self.cfg.sliding_window.map(|w| w as i32);
        let sees_context = |i: i32, j: i32| window.is_none_or(|w| i + rows - j < w);
        let all_context = (0..t).all(|i| (0..rows).all(|j| sees_context(i, j)));
        if all_context && !self.causal {
            return Ok(None);
        }
        let k = rows + t;
        let mut data = vec![0f32; (t * k) as usize];
        for i in 0..t {
            for j in 0..k {
                let keep = if j < rows {
                    sees_context(i, j)
                } else {
                    !self.causal || j - rows <= i
                };
                if !keep {
                    data[(i * k + j) as usize] = MASK_NEG;
                }
            }
        }
        Ok(Some(
            Array::from_slice(&data, &[1, 1, t, k]).as_dtype(ATTN_DTYPE)?,
        ))
    }

    /// One parallel block forward over `embeds` `[1, T, hidden]` (the target's embedding of
    /// `[anchor, mask × (T - 1)]`) at positions `ctx.next..`: the final-normalized draft rows
    /// (block rows `1..`) `[T - 1, hidden]`. The context is read, not written.
    pub fn block(&self, ctx: &BlockDraftContext, embeds: &Array) -> Result<Array> {
        if self.official.is_some() {
            let shape: Vec<_> = embeds.shape().iter().map(|&d| d as usize).collect();
            core_llm::glimmer::draft::check_block_input(&self.cfg, ctx.next, &shape)
                .map_err(|err| Error::Msg(err.to_string()))?;
        }
        let t = embeds.shape()[1];
        crate::decode::step_memory::before_draft_rows(t as u64)?;
        let (cos, sin) = self
            .rope
            .cos_sin(t, ctx.next, draft_rope_dtype(&self.cfg))?;
        let additive = self.mask(ctx, t)?;
        let mask = match &additive {
            Some(m) => AttnMask::Additive(m),
            None => AttnMask::None,
        };
        let (taps, groups) = (self.taps, self.group_size);
        let mut x = bf16(embeds)?;
        if self.embedding_scale != 1.0 {
            x = bf16(&multiply(&x, Array::from_f32(self.embedding_scale))?)?;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = draft_norm(&self.cfg, &x, &layer.body.input_layernorm)?;
            let (h, second) = layer.attention_conv.prepare(&normed, taps, groups)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::attention(i, &h);
            let attn = layer
                .body
                .attend(&self.cfg, &h, ctx.layer(i)?, &cos, &sin, mask)?;
            let attn = layer.attention_conv.finish(&attn, &second, groups)?;
            x = add(&x, &attn)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::layer_row("attn_post", &attn);

            let normed = draft_norm(&self.cfg, &x, &layer.body.post_attention_layernorm)?;
            let (h, second) = layer.mlp_conv.prepare(&normed, taps, groups)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::layer_row("mlp_pre", &h);
            let mlp = layer.body.mlp(&self.cfg, &h)?;
            let mlp = layer.mlp_conv.finish(&mlp, &second, groups)?;
            x = add(&x, &mlp)?;
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::layer_row("mlp_post", &mlp);
            #[cfg(all(test, feature = "model-inference-proof"))]
            crate::provider::glimmer_draft_proof::layer_row("residual", &x);
        }
        let rows = rows_from(&x, 1, 1)?;
        Ok(draft_norm(&self.cfg, &rows, &self.norm)?.reshape(&[t - 1, -1])?)
    }

    /// The candidate-path selector's table for the draft `rows` `[n, hidden]`: each row's top-`K`
    /// candidate ids under the target's LM head (`head`: rows → logits), ascending, `[n, K]` i32,
    /// and `[n, K, K]` f32 scores — row `i`'s candidates' `unary + edge` for each candidate sender
    /// of row `i - 1` (row 0's sender is the anchor).
    pub fn table(
        &self,
        rows: &Array,
        anchor: i32,
        head: &dyn Fn(&Array) -> Result<Array>,
    ) -> Result<(Array, Array)> {
        let mut logits = f32(&head(rows)?)?;
        if self.output_multiplier != 1.0 {
            logits = multiply(&logits, Array::from_f32(self.output_multiplier))?;
        }
        if let Some(cap) = self.softcap {
            let c = Array::from_f32(cap);
            logits = multiply(&tanh(&logits.divide(&c)?)?, &c)?;
        }
        let width = logits.shape()[1];
        let k = (self.cfg.head_topk as i32).min(width);
        let top = argpartition_axis(&logits.negative()?, k - 1, -1)?;
        let cand = sort_axis(
            &top.take_axis(&Array::arange::<i32, i32>(0, k, None)?, 1)?,
            -1,
        )?
        .as_dtype(Dtype::Int32)?;
        let table = self.score_candidates(rows, anchor, &logits, &cand)?;
        Ok((cand, table))
    }

    /// Shared scoring equation for native selection and a proof's independently
    /// frozen candidate axes. The latter never enter generation.
    pub(crate) fn score_candidates(
        &self,
        rows: &Array,
        anchor: i32,
        logits: &Array,
        cand: &Array,
    ) -> Result<Array> {
        let n = rows.shape()[0];
        let k = cand.shape()[1];
        let unary = take_along_axis(logits, cand, -1)?;
        let anchor_row = mlx_rs::ops::full::<i32>(&[1, k], Array::from_int(anchor))?;
        let senders = if n > 1 {
            let prev = cand.take_axis(&Array::arange::<i32, i32>(0, n - 1, None)?, 0)?;
            concatenate_axis(&[&anchor_row, &prev], 0)?
        } else {
            anchor_row
        };
        let gather = |book: &Array, ids: &Array| -> Result<Array> {
            Ok(f32(&book.take_axis(&ids.reshape(&[-1])?, 0)?)?.reshape(&[n, k, -1])?)
        };
        let hidden = f32(&self.selector.forward(rows)?)?.expand_dims(1)?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        crate::provider::glimmer_draft_proof::selector(&hidden);
        let weighted = multiply(&gather(&self.predecessor, &senders)?, &hidden)?;
        let edges = edge_scores(&weighted, &gather(&self.successor, cand)?)?;
        let table = add(&edges, &unary.expand_dims(1)?)?;
        Ok(table)
    }
}

/// The products `[n, K, K]` of the FP32 sender rows `weighted` and candidate rows `successor`, both
/// `[n, K, R]`. MLX's matrix product keeps only 10 fraction bits of its FP32 operands on an M5, so
/// each sum is one row of a matrix-vector product, which adds in FP32 on every Mac.
fn edge_scores(weighted: &Array, successor: &Array) -> Result<Array> {
    Ok(mlx_layers::strict_training::matmul_fp32(
        weighted,
        &successor.swap_axes(1, 2)?,
    )?)
}

#[cfg(test)]
pub(crate) mod tests;
