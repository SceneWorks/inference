//! Block drafts on Candle (epic SW-F360, story SW-7197) — the port of mlx-llm's
//! `models::block_draft`, `models::dspine` and `models::dflash2`: what every format shares (the
//! draft's context over the target's tapped rows, a Qwen3 draft layer, the group-scoped load) and
//! [`BlockDraft`], the format a load resolved from the checkpoint's `architectures`.
//!
//! Both formats project the target's tapped rows with `fc` + `hidden_norm` into the draft's
//! **context**, whose per-layer roped keys and values the draft keeps over its sliding window
//! (E5: DSpine-b16 8,192 rows, DFlash2 2,048), and run a block `[anchor, mask × …]`, embedded by
//! the target, through Qwen3 layers attending to the context and to the block. They differ in how
//! a block's rows become per-row candidates and predecessor-conditioned scores: DSpine's code
//! bridge ([`DSpineDraft`]) and DFlash2's dynamic convolutions and candidate-path selector
//! ([`DFlash2Draft`]). Either way a proposal is each scored row's top-`K` candidate ids
//! (ascending) and the `[rows, K, K]` score table — row `i`'s candidates scored for each candidate
//! sender of row `i - 1` — the proposer walks (and a tree proposal, SW-7198, branches over).
//!
//! **Load** (E8): the config is checked against the target and the stored tensors before anything
//! is built (the shared [`BlockDraftConfig`] rules). The load then runs group by group
//! ([`BlockDraftConfig::load_groups`], the structure [`BlockDraftConfig::load_bytes`] prices):
//! each group's tensors are read from the memory-mapped checkpoint one at a time, converted —
//! a quantized projection is quantized on the host and placed on the device as GGML blocks (8-bit
//! `Q8_0` by default, 4-bit `Q4_K` on request: the Candle tiers' formats), everything else cast to
//! the compute dtype — and their sources released before the next group reads its own, so the
//! device never holds the BF16 payload beside the converted draft.
//!
//! **Scores** are f32. DSpine's refinement scores each refined row against its row's `K`
//! candidates only, as MLX gathers the LM head's `K` rows: the target's head reads just those rows
//! ([`TargetHead::scores`] — gathered dense rows, gathered GGML blocks, or the CUDA indexed GEMV
//! over the packed head in place; see [`crate::primitives::head_rows`]). The verifier commits only
//! the target's tokens, so the draft's rounding moves acceptance, never the output.

#[cfg(test)]
use crate::glimmer_witness as witness;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Tensor, D};
use candle_nn::ops::sigmoid;
use candle_quant_kernels::block_draft_kernels::{
    available as block_draft_kernels_available, convolve2, dflash_block_attention, greedy_chain,
    top_k_ascending as kernel_top_k_ascending, write_ring_rows_at, DFlashAttnSpec,
};

use core_llm::{
    BlockDraftConfig, BlockDraftFormat, BlockDraftHead, BlockDraftLoadGroup, BlockDraftPrecision,
    BlockDraftRefusal, DFLASH2_CONVS,
};

use crate::error::{Error, Result};
use crate::primitives::attention::{sdpa_gqa, AttnMask, MASK_NEG};
use crate::primitives::device_positions::{DeviceRope, MAX_DEVICE_STEP_TOKENS};
use crate::primitives::head_rows::HeadRows;
use crate::primitives::nn::{rms_norm, silu, silu_round_once};
use crate::primitives::projection::{Projection, QuantSpec};
use crate::primitives::rope::{apply_glimmer_rope, apply_rope, Rope};

/// `torch.finfo(torch.float32).tiny`, the clamp floor of DSpine's bridge read RMS.
const F32_TINY: f64 = 1.175_494_4e-38;

/// `a @ wᵀ` for `a` `[.., k]` and `w` `[n, k]`, as one 2-D matmul.
fn mm(a: &Tensor, w: &Tensor) -> Result<Tensor> {
    let mut dims = a.dims().to_vec();
    let k = dims.pop().unwrap_or(1);
    let out = a.reshape(((), k))?.matmul(&w.t()?)?;
    dims.push(w.dim(0)?);
    Ok(out.reshape(dims)?)
}

fn f32(a: &Tensor) -> Result<Tensor> {
    Ok(a.to_dtype(DType::F32)?)
}

/// Rows `start..` of `a` along `dim`.
fn rows_from(a: &Tensor, start: usize, dim: usize) -> Result<Tensor> {
    let n = a.dim(dim)?;
    Ok(a.narrow(dim, start, n - start)?)
}

/// The block's GGML format at `precision` (`None`: dense).
fn quant_spec(precision: Option<BlockDraftPrecision>) -> Option<QuantSpec> {
    precision.map(|p| match p {
        BlockDraftPrecision::Q8 => QuantSpec::q8(),
        BlockDraftPrecision::Q4 => QuantSpec::q4(),
    })
}

/// Where a draft's stored tensors come from: the memory-mapped checkpoint (each read on its own,
/// on the host) or an in-memory map (the tiny fixtures).
pub enum DraftSource {
    /// The checkpoint's `*.safetensors` shards, memory-mapped.
    Disk(candle_core::safetensors::MmapedSafetensors),
    /// A mapped checkpoint whose declared operands keep their source precision.
    Checkpoint(candle_checkpoint::ProjectionSource),
    /// Stored tensors already in memory.
    Map(HashMap<String, Tensor>),
}

/// Both draft routes share the registered mmap reader. Glimmer supplies only
/// the verified publisher file and handles its exact native layout explicitly.
#[derive(Clone, Copy)]
enum DraftInput<'a> {
    Directory(&'a Path),
    Glimmer(&'a core_llm::glimmer::draft::VerifiedDraft),
    GlimmerBase(&'a core_llm::SourceSeal),
}

impl DraftSource {
    /// Map every `*.safetensors` shard in `dir`.
    pub fn open(dir: &Path) -> Result<Self> {
        Self::open_on_device(DraftInput::Directory(dir), &Device::Cpu)
    }

    /// The target shares the draft's audited reader. Map each selected
    /// shard separately to preserve physical ownership and duplicates.
    pub(crate) fn open_glimmer_shard(
        seal: &core_llm::SourceSeal,
    ) -> Result<candle_core::safetensors::MmapedSafetensors> {
        let Self::Disk(mapped) = Self::open_on_device(DraftInput::GlimmerBase(seal), &Device::Cpu)?
        else {
            return Err(Error::Msg("expected original Glimmer shard".into()));
        };
        Ok(mapped)
    }

    fn open_on_device(input: DraftInput<'_>, device: &Device) -> Result<Self> {
        let shards = match input {
            DraftInput::Directory(dir) => {
                let mut shards: Vec<_> = std::fs::read_dir(dir)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                    .collect();
                if shards.is_empty() {
                    return Err(Error::Msg(format!(
                        "no .safetensors files in {}",
                        dir.display()
                    )));
                }
                shards.sort();
                shards
            }
            DraftInput::GlimmerBase(seal) => {
                seal.ensure_unchanged()
                    .map_err(|e| Error::Msg(e.to_string()))?;
                vec![seal.loader_path().to_owned()]
            }
            DraftInput::Glimmer(verified) => {
                verified
                    .ensure_unchanged()
                    .map_err(|err| Error::Msg(err.to_string()))?;
                vec![verified.weights().to_owned()]
            }
        };
        // SAFETY: the shards are read-only checkpoint files the load does not modify while mapped.
        // The Glimmer variant also retains its verified source seal through every native read.
        let mapped = unsafe { candle_core::safetensors::MmapedSafetensors::multi(&shards)? };
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            match input {
                DraftInput::Directory(_) => "candle-llm::models::block_draft::BlockDraft::load",
                DraftInput::GlimmerBase(_) => {
                    "candle-llm::models::block_draft::DraftSource::open_glimmer_shard"
                }
                DraftInput::Glimmer(_) => {
                    "candle-llm::models::block_draft::BlockDraft::load_glimmer"
                }
            },
            crate::model_input_proof::InputRole::ModelWeights,
            &shards,
        );
        if !matches!(input, DraftInput::Directory(_)) {
            return Ok(Self::Disk(mapped));
        }
        Ok(
            match candle_checkpoint::ProjectionSource::from_mapped(mapped, &shards, device)? {
                Ok(source) => Self::Checkpoint(source),
                Err(plain) => Self::Disk(plain),
            },
        )
    }

    fn names(&self) -> Vec<String> {
        match self {
            Self::Checkpoint(s) => {
                let companions: std::collections::HashSet<_> = s
                    .reader()
                    .plan()
                    .companions
                    .iter()
                    .map(|c| c.physical_key.as_str())
                    .collect();
                s.mmap()
                    .tensors()
                    .into_iter()
                    .map(|(key, _)| key)
                    .filter(|k| !companions.contains(k.as_str()))
                    .collect()
            }
            Self::Disk(m) => m.tensors().into_iter().map(|(n, _)| n).collect(),
            Self::Map(m) => m.keys().cloned().collect(),
        }
    }

    fn shape(&self, name: &str) -> Option<Vec<usize>> {
        match self {
            Self::Checkpoint(s) => s
                .reader()
                .planned(name)
                .map(|r| r.shape.clone())
                .or_else(|| s.mmap().get(name).ok().map(|v| v.shape().to_vec())),
            Self::Disk(m) => m.get(name).ok().map(|v| v.shape().to_vec()),
            Self::Map(m) => m.get(name).map(|t| t.dims().to_vec()),
        }
    }

    /// `name` as stored, on the host.
    fn host(&self, name: &str) -> Result<Tensor> {
        match self {
            Self::Checkpoint(s) if s.reader().planned(name).is_some() => Ok(s
                .on_device(&Device::Cpu)?
                .reader()
                .read_dense(name, DType::F32, &Device::Cpu)?),
            Self::Checkpoint(s) => Ok(s.mmap().load(name, &Device::Cpu)?),
            Self::Disk(m) => Ok(m.load(name, &Device::Cpu)?),
            Self::Map(m) => Ok(m
                .get(name)
                .ok_or_else(|| Error::Msg(format!("missing tensor `{name}`")))?
                .to_device(&Device::Cpu)?),
        }
    }
}

/// Exact original publisher projection bindings for a source-sealed assistant.
/// Only the packed weights use these readers; retained BF16 arrays still use
/// the ordinary group-local dense loader.
enum GlimmerPacked {
    Int4(core_llm::glimmer::int4::Plan),
    #[cfg(feature = "cuda")]
    Nvfp4(
        core_llm::modelopt::glimmer::Plan,
        crate::modelopt::glimmer::Loader,
    ),
}

pub(crate) fn glimmer_raw_range(
    mapped: &candle_core::safetensors::MmapedSafetensors,
    name: &str,
    range: std::ops::Range<usize>,
) -> candle_core::Result<Vec<u8>> {
    core_llm::check_load_canceled().map_err(candle_core::Error::wrap)?;
    let view = mapped.get(name)?;
    let data = view
        .data()
        .get(range)
        .ok_or_else(|| candle_core::Error::Msg(format!("Glimmer operand range outside {name}")))?;
    Ok(candle_core::safetensors::read_source_bytes(data, |bytes| {
        bytes.to_vec()
    }))
}

impl GlimmerPacked {
    fn contains(&self, module: &str) -> bool {
        match self {
            Self::Int4(plan) => plan.matrix(module).is_some(),
            #[cfg(feature = "cuda")]
            Self::Nvfp4(plan, _) => plan.matrix(module).is_some(),
        }
    }

    fn projection(&self, reader: &GroupReader<'_>, module: &str) -> Result<Projection> {
        let DraftSource::Disk(mapped) = reader.source else {
            return Err(Error::Msg(
                "Glimmer draft requires the original sealed safetensors mapping".into(),
            ));
        };
        let read = |name: &str, range| {
            reader
                .check_group(name)
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            glimmer_raw_range(mapped, name, range)
        };
        let op: Arc<dyn candle_nn::linear::NativeLinearWeight> = match self {
            Self::Int4(plan) => Arc::new(candle_layers::glimmer_int4::Packed::load(
                plan,
                module,
                reader.device,
                read,
            )?),
            #[cfg(feature = "cuda")]
            Self::Nvfp4(plan, loader) => Arc::new(loader.load(plan, module, read)?),
        };
        Projection::from_native(candle_nn::Linear::from_native(op, None))
    }
}

/// One load group's view of the source ([`BlockDraftConfig::load_groups`]): a read outside the
/// group's tensors is an error, so the draft converts exactly what the group was priced for. Each
/// read is converted at once; its host source is dropped with the read.
pub(crate) struct GroupReader<'a> {
    pub(crate) source: &'a DraftSource,
    pub(crate) tensors: &'a [String],
    pub(crate) device: &'a Device,
    pub(crate) dtype: DType,
    glimmer: Option<&'a GlimmerPacked>,
}

impl<'a> GroupReader<'a> {
    fn of(
        source: &'a DraftSource,
        group: &'a BlockDraftLoadGroup,
        device: &'a Device,
        dtype: DType,
    ) -> Self {
        Self {
            source,
            tensors: &group.tensors,
            device,
            dtype,
            glimmer: None,
        }
    }

    fn check_group(&self, name: &str) -> Result<()> {
        if self.tensors.iter().any(|t| t == name) {
            Ok(())
        } else {
            Err(Error::Msg(format!(
                "`{name}` is read outside its priced load group"
            )))
        }
    }

    fn host(&self, name: &str) -> Result<Tensor> {
        self.check_group(name)?;
        self.source.host(name)
    }

    /// Coefficients such as a norm, codebook or convolution kernel in the requested compute dtype.
    pub(crate) fn dense(&self, name: &str) -> Result<Tensor> {
        self.check_group(name)?;
        if self.glimmer.is_some() {
            let DraftSource::Disk(mapped) = self.source else {
                return Err(Error::Msg(
                    "Glimmer requires its sealed draft mapping".into(),
                ));
            };
            if format!("{:?}", mapped.get(name)?.dtype()) != "BF16" {
                return Err(Error::Msg(format!(
                    "packed Glimmer draft tensor {name} cannot be read as dense"
                )));
            }
        }
        if let DraftSource::Checkpoint(s) = self.source {
            if s.reader().planned(name).is_some() {
                return Ok(s.on_device(self.device)?.reader().read_dense(
                    name,
                    self.dtype,
                    self.device,
                )?);
            }
        }
        Ok(self
            .source
            .host(name)?
            .to_dtype(self.dtype)?
            .to_device(self.device)?)
    }

    /// The `[out, in]` matrix `name` as a projection: quantized on the host and placed on the
    /// device as GGML blocks under `quant`, else dense in the compute dtype.
    pub(crate) fn proj(&self, name: &str, quant: Option<QuantSpec>) -> Result<Projection> {
        if let Some(glimmer) = self.glimmer {
            let module = name.strip_suffix(".weight").unwrap_or(name);
            if glimmer.contains(module) {
                if quant.is_some() {
                    return Err(Error::Msg(
                        "cannot requantize a Glimmer draft projection".into(),
                    ));
                }
                return glimmer.projection(self, module);
            }
        }
        if let DraftSource::Checkpoint(source) = self.source {
            if source.reader().planned(name).is_some() {
                self.check_group(name)?;
                let source = source.on_device(self.device)?;
                if let Some(op) = source.native_linear(name, self.dtype, self.device, None)? {
                    return Projection::from_native(op);
                }
                return Projection::load(
                    source.reader().read_dense(name, self.dtype, self.device)?,
                    None,
                );
            }
        }
        match quant {
            None => Projection::load(self.dense(name)?, None),
            Some(q) => {
                let source = f32(&self.host(name)?)?;
                let in_dim = source.dim(1)?;
                let qt = QTensor::quantize_onto(&source, q.dtype_for_in_dim(in_dim), self.device)?;
                Projection::load_qtensor(qt, None)
            }
        }
    }
}

/// One draft decoder layer's Qwen3 attention (with q/k norms) and SwiGLU MLP.
pub(crate) struct DraftLayer {
    q_proj: Projection,
    k_proj: Projection,
    v_proj: Projection,
    o_proj: Projection,
    q_norm: Tensor,
    k_norm: Tensor,
    gate_proj: Projection,
    up_proj: Projection,
    down_proj: Projection,
    pub(crate) input_layernorm: Tensor,
    pub(crate) post_attention_layernorm: Tensor,
}

impl DraftLayer {
    fn rotate(
        family: Option<core_llm::BlockDraftFamily>,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        if family == Some(core_llm::BlockDraftFamily::Glimmer) {
            apply_glimmer_rope(x, cos, sin)
        } else {
            apply_rope(x, cos, sin, false)
        }
    }

    /// Layer `i` from its group.
    pub(crate) fn load(r: &GroupReader<'_>, i: usize, quant: Option<QuantSpec>) -> Result<Self> {
        let proj = |s: &str| r.proj(&format!("layers.{i}.{s}"), quant);
        let vec = |s: &str| r.dense(&format!("layers.{i}.{s}"));
        Ok(Self {
            q_proj: proj("self_attn.q_proj.weight")?,
            k_proj: proj("self_attn.k_proj.weight")?,
            v_proj: proj("self_attn.v_proj.weight")?,
            o_proj: proj("self_attn.o_proj.weight")?,
            q_norm: vec("self_attn.q_norm.weight")?,
            k_norm: vec("self_attn.k_norm.weight")?,
            gate_proj: proj("mlp.gate_proj.weight")?,
            up_proj: proj("mlp.up_proj.weight")?,
            down_proj: proj("mlp.down_proj.weight")?,
            input_layernorm: vec("input_layernorm.weight")?,
            post_attention_layernorm: vec("post_attention_layernorm.weight")?,
        })
    }

    pub(crate) fn is_quantized(&self) -> bool {
        self.q_proj.is_quantized() && self.down_proj.is_quantized()
    }

    /// Roped, normalized keys and the values of rows `x` `[1, S, hidden]`, `[1, kv, S, head_dim]`.
    fn key_values(
        &self,
        cfg: &BlockDraftConfig,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (kv, hd, s) = (cfg.num_key_value_heads, cfg.head_dim, x.dim(1)?);
        let eps = f64::from(cfg.rms_norm_eps);
        let projected = self.k_proj.forward(x)?.reshape((1, s, kv, hd))?;
        #[cfg(test)]
        witness::draft_operand("k_proj", &projected);
        let k = rms_norm(&projected, &self.k_norm, eps)?;
        drop(projected);
        #[cfg(test)]
        {
            witness::record("k_norm", &k);
            witness::draft_operand("k_norm", &k);
        }
        let k = Self::rotate(cfg.verifier_family, &k, cos, sin)?;
        #[cfg(test)]
        {
            witness::record("k_rope", &k);
            witness::draft_operand("k_rope", &k);
        }
        let k = k.transpose(1, 2)?.contiguous()?;
        let v = self.v_proj.forward(x)?.reshape((1, s, kv, hd))?;
        #[cfg(test)]
        {
            witness::record("v", &v);
            witness::draft_operand("v_proj", &v);
        }
        Ok((k, v.transpose(1, 2)?.contiguous()?))
    }

    /// The block's attention output `o_proj(attn)` `[1, T, hidden]` for block rows `x` roped by
    /// (`cos`, `sin`): the block's keys and values appended to this layer's context.
    pub(crate) fn attend(
        &self,
        cfg: &BlockDraftConfig,
        x: &Tensor,
        context: Option<(&Tensor, &Tensor)>,
        rope: (&Tensor, &Tensor),
        mask: AttnMask<'_>,
    ) -> Result<Tensor> {
        let (cos, sin) = rope;
        let (nq, hd, t) = (cfg.num_attention_heads, cfg.head_dim, x.dim(1)?);
        let q = self.q_proj.forward(x)?.reshape((1, t, nq, hd))?;
        let q = rms_norm(&q, &self.q_norm, f64::from(cfg.rms_norm_eps))?;
        let q = Self::rotate(cfg.verifier_family, &q, cos, sin)?
            .transpose(1, 2)?
            .contiguous()?;
        let (k, v) = self.key_values(cfg, x, cos, sin)?;
        let (k, v) = match context {
            Some((ck, cv)) => (Tensor::cat(&[ck, &k], 2)?, Tensor::cat(&[cv, &v], 2)?),
            None => (k, v),
        };
        let scale = (hd as f32).powf(-0.5);
        let attn = sdpa_gqa(&q, &k, &v, scale, mask)?
            .transpose(1, 2)?
            .reshape((1, t, nq * hd))?;
        self.o_proj.forward(&attn)
    }

    /// Attend `[1, T, hidden]` against a static circular context ring (`ctx_k`, `ctx_v`) and
    /// device counter `state[0]` via [`dflash_block_attention`], avoiding mask uploads and
    /// context concatenation so the step can be CUDA-graph captured (SW-7353).
    #[allow(clippy::too_many_arguments)]
    fn attend_dflash_ring(
        &self,
        cfg: &BlockDraftConfig,
        x: &Tensor,
        ctx_k: &Tensor,
        ctx_v: &Tensor,
        state: &Tensor,
        rope: (&Tensor, &Tensor),
        causal: bool,
    ) -> Result<Tensor> {
        let (cos, sin) = rope;
        let (nq, hd, t) = (cfg.num_attention_heads, cfg.head_dim, x.dim(1)?);
        let q = self.q_proj.forward(x)?.reshape((1, t, nq, hd))?;
        #[cfg(test)]
        witness::draft_operand("q_proj", &q);
        let q = rms_norm(&q, &self.q_norm, f64::from(cfg.rms_norm_eps))?;
        #[cfg(test)]
        {
            witness::record("q_norm", &q);
            witness::draft_operand("q_norm", &q);
        }
        let q = Self::rotate(cfg.verifier_family, &q, cos, sin)?;
        #[cfg(test)]
        {
            witness::record("q_rope", &q);
            witness::draft_operand("q_rope", &q);
        }
        let q = q.transpose(1, 2)?.contiguous()?;
        let (k, v) = self.key_values(cfg, x, cos, sin)?;
        let spec = DFlashAttnSpec {
            scale: (hd as f32).powf(-0.5),
            window: cfg.sliding_window,
            causal,
        };
        #[cfg(test)]
        if witness::draft_same_input_active() {
            assert_eq!(state.to_vec1::<u32>()?[0], 11);
            for (key, tensor) in [("context_k", ctx_k), ("context_v", ctx_v)] {
                let valid = tensor.narrow(2, 0, 11)?.transpose(1, 2)?.contiguous()?;
                witness::draft_operand(key, &valid);
            }
        }
        let ring = || {
            dflash_block_attention(&q, ctx_k, ctx_v, &k, &v, state, spec)?
                .transpose(1, 2)?
                .reshape((1, t, nq * hd))
        };
        #[cfg(all(test, feature = "model-inference-proof"))]
        let attn = if witness::draft_arithmetic(witness::DraftArithmetic::Attention) {
            assert_eq!(
                cfg.verifier_family,
                Some(core_llm::BlockDraftFamily::Glimmer)
            );
            witness::count_draft_arithmetic();
            draft_attention_f32_control(&q, ctx_k, ctx_v, &k, &v, state, spec)?
        } else {
            ring()?
        };
        #[cfg(not(all(test, feature = "model-inference-proof")))]
        let attn = ring()?;
        #[cfg(test)]
        witness::draft_operand("attention", &attn);
        let output = self.o_proj.forward(&attn)?;
        #[cfg(test)]
        witness::draft_operand("o_proj", &output);
        Ok(output)
    }

    fn activate_gate(family: Option<core_llm::BlockDraftFamily>, gate: &Tensor) -> Result<Tensor> {
        if family == Some(core_llm::BlockDraftFamily::Glimmer) {
            silu_round_once(gate)
        } else {
            silu(gate)
        }
    }

    /// The SwiGLU MLP over already-normalized rows.
    pub(crate) fn mlp(&self, cfg: &BlockDraftConfig, normed: &Tensor) -> Result<Tensor> {
        #[cfg(test)]
        if witness::draft_same_input_active() {
            let raw_gate = self.gate_proj.forward(normed)?;
            witness::draft_operand("gate_proj", &raw_gate);
            let gate = Self::activate_gate(cfg.verifier_family, &raw_gate)?;
            drop(raw_gate);
            witness::draft_operand("gate_activated", &gate);
            let up = self.up_proj.forward(normed)?;
            witness::draft_operand("up_proj", &up);
            let product = (gate * up)?;
            witness::draft_operand("gate_up", &product);
            let output = self.down_proj.forward(&product)?;
            witness::draft_operand("down_proj", &output);
            return Ok(output);
        }
        let gate = Self::activate_gate(cfg.verifier_family, &self.gate_proj.forward(normed)?)?;
        self.down_proj
            .forward(&(gate * self.up_proj.forward(normed)?)?)
    }
}

#[cfg(all(test, feature = "model-inference-proof"))]
fn draft_attention_control_layout(
    total: usize,
    cap: usize,
    rows: usize,
) -> (usize, usize, Vec<f32>) {
    assert!((1..=16).contains(&rows) && (1..=2048).contains(&cap));
    let filled = total.min(cap);
    let oldest = if total > cap { total % cap } else { 0 };
    let width = filled + rows;
    let mask = (0..rows)
        .flat_map(|i| {
            let lo = (filled + i + 1).saturating_sub(2048);
            (0..width).map(move |j| if j < lo { f32::NEG_INFINITY } else { 0.0 })
        })
        .collect();
    (filled, oldest, mask)
}

#[cfg(all(test, feature = "model-inference-proof"))]
#[test]
fn draft_arithmetic_window_geometry() {
    for (total, cap, rows, expected_oldest) in [
        (11, 2047, 16, 0),
        (37, 2047, 5, 0),
        (2047, 2047, 16, 0),
        (2060, 2047, 16, 13),
    ] {
        let (filled, oldest, mask) = draft_attention_control_layout(total, cap, rows);
        assert_eq!(filled, total.min(cap));
        assert_eq!(oldest, expected_oldest);
        let width = filled + rows;
        assert_eq!(mask.len(), rows * width);
        for (i, row) in mask.chunks_exact(width).enumerate() {
            // Every block row is visible. Context visibility is the frozen
            // absolute position difference, independently of ring wrapping.
            assert!(row[filled..].iter().all(|&value| value == 0.));
            for (j, value) in row[..filled].iter().enumerate() {
                let age = total + i - (total - filled + j);
                assert_eq!(*value, if age < 2048 { 0.0 } else { f32::NEG_INFINITY });
            }
        }
    }
}

/// Same official noncausal visibility and chronological ring rows, explicit
/// F32 QK / softmax / PV, then one BF16 round. The frozen teacher places
/// query positions before GQA groups in its batched matrix products.
#[cfg(all(test, feature = "model-inference-proof"))]
fn draft_attention_f32_control(
    q: &Tensor,
    ck: &Tensor,
    cv: &Tensor,
    k: &Tensor,
    v: &Tensor,
    state: &Tensor,
    spec: DFlashAttnSpec,
) -> Result<Tensor> {
    let (b, heads, t, hd) = q.dims4()?;
    let (_, kv, cap, _) = ck.dims4()?;
    assert_eq!((b, heads, kv, hd), (1, 32, 8, 128));
    assert_eq!(spec.window, Some(2048));
    assert!(!spec.causal);
    let total = state.to_vec1::<u32>()?[0] as usize;
    let (filled, oldest, mask) = draft_attention_control_layout(total, cap, t);
    let chronological = |ring: &Tensor, block: &Tensor| -> Result<Tensor> {
        if filled == 0 {
            return Ok(block.clone());
        }
        let left = filled.min(cap - oldest);
        let a = ring.narrow(2, oldest, left)?;
        if left == filled {
            Ok(Tensor::cat(&[&a, block], 2)?)
        } else {
            let tail = ring.narrow(2, 0, filled - left)?;
            Ok(Tensor::cat(&[&a, &tail, block], 2)?)
        }
    };
    let keys = chronological(ck, k)?.squeeze(0)?.to_dtype(DType::F32)?;
    let values = chronological(cv, v)?.squeeze(0)?.to_dtype(DType::F32)?;
    let groups = heads / kv;
    let query = q
        .transpose(1, 2)?
        .contiguous()?
        .reshape((t, kv, groups, hd))?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((kv, t * groups, hd))?
        .to_dtype(DType::F32)?;
    let width = filled + t;
    let scores = (query.matmul(&keys.transpose(1, 2)?)? * f64::from(spec.scale))?
        .reshape((kv, t, groups, width))?;
    let mask = Tensor::from_vec(mask, (1, t, 1, width), q.device())?;
    let scores = scores
        .broadcast_add(&mask)?
        .reshape((kv, t * groups, width))?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    Ok(probs
        .matmul(&values)?
        .reshape((kv, t, groups, hd))?
        .transpose(0, 1)?
        .contiguous()?
        .reshape((1, t, heads * hd))?
        .to_dtype(DType::BF16)?)
}

/// Static circular ring context storage for CUDA / graph-captured DFlash2 execution.
#[derive(Clone, Debug)]
struct StaticRing {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    cap: usize,
    appended: usize,
    state: Tensor,
    rope_pos: Tensor,
    staged_state: std::cell::Cell<Option<usize>>,
    staged_rope: std::cell::Cell<Option<(i32, usize)>>,
    snapshot: std::cell::OnceCell<Vec<Tensor>>,
}

impl StaticRing {
    fn new(
        layers: usize,
        kv_heads: usize,
        head_dim: usize,
        cap: usize,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        for _ in 0..layers {
            keys.push(Tensor::zeros((1, kv_heads, cap, head_dim), dtype, device)?);
            values.push(Tensor::zeros((1, kv_heads, cap, head_dim), dtype, device)?);
        }
        Ok(Self {
            keys,
            values,
            cap,
            appended: 0,
            state: Tensor::zeros(1, DType::U32, device)?,
            rope_pos: Tensor::zeros(MAX_DEVICE_STEP_TOKENS, DType::F32, device)?,
            staged_state: std::cell::Cell::new(None),
            staged_rope: std::cell::Cell::new(None),
            snapshot: std::cell::OnceCell::new(),
        })
    }

    fn rows(&self) -> usize {
        self.appended.min(self.cap)
    }

    fn invalidate_snapshot(&mut self) {
        self.snapshot = std::cell::OnceCell::new();
    }

    fn stage_state(&self, value: usize, device: &Device) -> Result<()> {
        if crate::decode::graph::capturing() || self.staged_state.get() == Some(value) {
            return Ok(());
        }
        self.staged_state.set(None);
        self.state
            .slice_set(&Tensor::new(&[value as u32], device)?, 0, 0)?;
        self.staged_state.set(Some(value));
        Ok(())
    }

    fn stage_rope(&self, start: i32, len: usize, device: &Device) -> Result<()> {
        if len > MAX_DEVICE_STEP_TOKENS {
            return Err(Error::Msg(format!(
                "BlockDraft static ring: rope len {len} > {MAX_DEVICE_STEP_TOKENS}"
            )));
        }
        if crate::decode::graph::capturing() || self.staged_rope.get() == Some((start, len)) {
            return Ok(());
        }
        self.staged_rope.set(None);
        let mut pos = vec![0f32; MAX_DEVICE_STEP_TOKENS];
        for (i, slot) in pos[..len].iter_mut().enumerate() {
            *slot = (start + i as i32) as f32;
        }
        self.rope_pos.slice_set(
            &Tensor::from_vec(pos, MAX_DEVICE_STEP_TOKENS, device)?,
            0,
            0,
        )?;
        self.staged_rope.set(Some((start, len)));
        Ok(())
    }

    fn rope_positions(&self, len: usize) -> Result<Tensor> {
        Ok(self.rope_pos.narrow(0, 0, len)?)
    }

    fn materialize_ring_tensors(&self) -> Vec<Tensor> {
        let (filled, oldest) = if self.appended <= self.cap {
            (self.appended, 0usize)
        } else {
            (self.cap, self.appended % self.cap)
        };
        let slice_layer = |bufs: &[Tensor]| -> Vec<Tensor> {
            bufs.iter()
                .map(|t| {
                    if filled == 0 {
                        t.narrow(2, 0, 0).expect("empty ring slice")
                    } else if oldest == 0 {
                        t.narrow(2, 0, filled).expect("prefix ring slice")
                    } else {
                        let tail = t.narrow(2, oldest, self.cap - oldest).expect("ring tail");
                        let head = t.narrow(2, 0, oldest).expect("ring head");
                        Tensor::cat(&[&tail, &head], 2).expect("ring cat")
                    }
                })
                .collect()
        };
        let mut out = slice_layer(&self.keys);
        out.extend(slice_layer(&self.values));
        out
    }
}

/// The draft's context: per layer, the roped keys and the values of the target rows it has read,
/// at most [`BlockDraftConfig::context_rows`] of them (E5).
#[derive(Debug, Default)]
pub struct BlockDraftContext {
    keys: Vec<Tensor>,
    values: Vec<Tensor>,
    /// The absolute position the next context row (and so the next block's anchor) occupies.
    next: i32,
    ring: Option<StaticRing>,
    #[cfg(feature = "cuda")]
    graphs: std::cell::RefCell<dflash_graphs::DFlash2GraphState>,
}

impl Clone for BlockDraftContext {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            values: self.values.clone(),
            next: self.next,
            ring: self.ring.clone(),
            #[cfg(feature = "cuda")]
            graphs: std::cell::RefCell::new(dflash_graphs::DFlash2GraphState::default()),
        }
    }
}

impl BlockDraftContext {
    /// An empty dynamic context at absolute position `start`.
    pub fn new(start: i32) -> Self {
        Self {
            next: start,
            ..Self::default()
        }
    }

    /// An empty preallocated static circular ring context for `cfg` at absolute position `start`.
    /// Falls back to a dynamic context if `cfg.context_rows()` is `None`.
    pub fn new_ring(
        cfg: &BlockDraftConfig,
        device: &Device,
        dtype: DType,
        start: i32,
    ) -> Result<Self> {
        let Some(cap) = cfg.context_rows() else {
            return Ok(Self::new(start));
        };
        let ring = StaticRing::new(
            cfg.num_hidden_layers,
            cfg.num_key_value_heads,
            cfg.head_dim,
            cap,
            dtype,
            device,
        )?;
        Ok(Self {
            keys: Vec::new(),
            values: Vec::new(),
            next: start,
            ring: Some(ring),
            #[cfg(feature = "cuda")]
            graphs: std::cell::RefCell::new(dflash_graphs::DFlash2GraphState::default()),
        })
    }

    /// The absolute position of the next row — the next block's anchor.
    pub fn next_position(&self) -> i32 {
        self.next
    }

    /// Context rows held (bounded by the window).
    pub fn rows(&self) -> usize {
        if let Some(ring) = &self.ring {
            ring.rows()
        } else {
            self.keys.first().map_or(0, |k| k.dim(2).unwrap_or(0))
        }
    }

    /// Every layer's keys then values (equivalence tests compare these in chronological order).
    pub fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        let (first, second): (&[Tensor], &[Tensor]) = match &self.ring {
            None => (&self.keys, &self.values),
            Some(ring) => (
                ring.snapshot
                    .get_or_init(|| ring.materialize_ring_tensors()),
                &[],
            ),
        };
        first.iter().chain(second)
    }

    /// Resident byte footprint of this live draft context (preallocated circular ring when active,
    /// else compact per-layer KV tensors).
    pub fn resident_bytes(&self) -> u64 {
        use crate::primitives::decode_cache::tensor_bytes;
        let bytes = if let Some(ring) = &self.ring {
            ring.keys
                .iter()
                .chain(&ring.values)
                .map(tensor_bytes)
                .sum::<usize>()
                .saturating_add(tensor_bytes(&ring.state))
                .saturating_add(tensor_bytes(&ring.rope_pos))
        } else {
            self.keys
                .iter()
                .chain(&self.values)
                .map(tensor_bytes)
                .sum::<usize>()
        };
        bytes as u64
    }

    /// Append synthetic chronological KV rows directly into a ring context for unit tests without
    /// running any learned layer forward.
    #[cfg(test)]
    pub(crate) fn seed_ring_rows_for_test(
        &mut self,
        layer_keys: &[Tensor],
        layer_values: &[Tensor],
    ) -> Result<()> {
        let ring = self
            .ring
            .as_mut()
            .ok_or_else(|| Error::Msg("seed_ring_rows_for_test requires StaticRing".into()))?;
        let n = layer_keys.first().map_or(0, |k| k.dim(2).unwrap_or(0));
        if n == 0 {
            return Ok(());
        }
        ring.stage_state(ring.appended, ring.state.device())?;
        for (i, (k, v)) in layer_keys.iter().zip(layer_values).enumerate() {
            let k = k.contiguous()?;
            let v = v.contiguous()?;
            write_ring_rows_at(&ring.keys[i], &k, &ring.state, 2)?;
            write_ring_rows_at(&ring.values[i], &v, &ring.state, 2)?;
        }
        ring.appended += n;
        ring.staged_state.set(None);
        ring.invalidate_snapshot();
        self.next += n as i32;
        Ok(())
    }

    fn layer(&self, i: usize) -> Option<(&Tensor, &Tensor)> {
        self.keys.get(i).zip(self.values.get(i))
    }
}

/// Fingerprint of a loaded block draft so a prefix-cache entry never restores draft KV across a
/// distinct draft config, precision, dtype, or weight set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockDraftIdentity {
    format_tag: u8,
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    sliding_window: Option<usize>,
    rope_theta_bits: u32,
    rms_norm_eps_bits: u32,
    target_layer_ids: Vec<usize>,
    block_size: usize,
    head_topk: usize,
    vocab_size: usize,
    mask_token_id: i64,
    precision_tag: Option<u8>,
    dtype_tag: &'static str,
    head_tag: u64,
    weight_digest: u64,
    official: Option<core_llm::glimmer::draft::DraftIdentity>,
}

impl std::hash::Hash for BlockDraftIdentity {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.format_tag.hash(state);
        self.hidden_size.hash(state);
        self.num_hidden_layers.hash(state);
        self.num_attention_heads.hash(state);
        self.num_key_value_heads.hash(state);
        self.head_dim.hash(state);
        self.intermediate_size.hash(state);
        self.sliding_window.hash(state);
        self.rope_theta_bits.hash(state);
        self.rms_norm_eps_bits.hash(state);
        self.target_layer_ids.hash(state);
        self.block_size.hash(state);
        self.head_topk.hash(state);
        self.vocab_size.hash(state);
        self.mask_token_id.hash(state);
        self.precision_tag.hash(state);
        self.dtype_tag.hash(state);
        self.head_tag.hash(state);
        self.weight_digest.hash(state);
        self.official.hash(state);
    }
}

impl BlockDraftIdentity {
    pub(crate) fn requires_exact_prefix(&self) -> bool {
        self.official.is_some()
    }

    #[cfg(test)]
    pub(crate) fn glimmer_for_test(tag: u8) -> Self {
        let mut id = Self::for_test(1);
        id.official = Some(core_llm::glimmer::draft::DraftIdentity {
            tier: core_llm::glimmer::draft::DraftTier::Bf16,
            target: core_llm::adapter::glimmer::Variant::Bf16,
            backend: core_llm::DecodeBackend::CandleCuda,
            target_repository: String::new(),
            target_revision: String::new(),
            target_config_sha256: String::new(),
            weight_sha256: [tag; 32],
        });
        id
    }

    /// Synthetic distinct identity for non-inference prefix-cache isolation unit tests.
    #[cfg(test)]
    pub(crate) fn for_test(tag: u64) -> Self {
        Self {
            format_tag: 1,
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 16,
            intermediate_size: 128,
            sliding_window: Some(2048),
            rope_theta_bits: 10000.0f32.to_bits(),
            rms_norm_eps_bits: 1e-6f32.to_bits(),
            target_layer_ids: vec![0, 1],
            block_size: 8,
            head_topk: 4,
            vocab_size: 50,
            mask_token_id: 49,
            precision_tag: Some(8),
            dtype_tag: "f32",
            head_tag: 0,
            weight_digest: tag,
            official: None,
        }
    }
}

fn fnv1a_mix(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x100_0000_01b3);
    }
}

fn hash_head(head: &BlockDraftHead) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    match *head {
        BlockDraftHead::DSpine {
            code_size,
            bridge_rank,
            bridge_eps,
        } => {
            fnv1a_mix(&mut h, &[1]);
            fnv1a_mix(&mut h, &(code_size as u64).to_le_bytes());
            fnv1a_mix(&mut h, &(bridge_rank as u64).to_le_bytes());
            fnv1a_mix(&mut h, &bridge_eps.to_bits().to_le_bytes());
        }
        BlockDraftHead::DFlash2 {
            conv_kernel_size,
            conv_group_size,
            selector_rank,
            causal,
            input_embedding_scale,
            output_multiplier,
            final_logit_softcapping,
        } => {
            fnv1a_mix(&mut h, &[2, u8::from(causal)]);
            fnv1a_mix(&mut h, &(conv_kernel_size as u64).to_le_bytes());
            fnv1a_mix(&mut h, &(conv_group_size as u64).to_le_bytes());
            fnv1a_mix(&mut h, &(selector_rank as u64).to_le_bytes());
            fnv1a_mix(&mut h, &input_embedding_scale.to_bits().to_le_bytes());
            fnv1a_mix(&mut h, &output_multiplier.to_bits().to_le_bytes());
            fnv1a_mix(
                &mut h,
                &final_logit_softcapping
                    .map_or(u32::MAX, f32::to_bits)
                    .to_le_bytes(),
            );
        }
    }
    h
}

fn dtype_tag(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F64 => "f64",
        _ => "other",
    }
}

fn mix_tensor_sample(digest: &mut u64, t: &Tensor) {
    const MAX_SAMPLE_ELEMS: usize = 64;
    let dims = t.dims();
    fnv1a_mix(digest, &(dims.len() as u64).to_le_bytes());
    for &d in dims {
        fnv1a_mix(digest, &(d as u64).to_le_bytes());
    }
    let take = t.elem_count().min(MAX_SAMPLE_ELEMS);
    if take > 0 {
        if let Ok(flat) = t.flatten_all() {
            if let Ok(vals) = flat
                .narrow(0, 0, take)
                .and_then(|s| s.to_device(&Device::Cpu))
                .and_then(|s| s.to_dtype(DType::F32))
                .and_then(|s| s.to_vec1::<f32>())
            {
                for v in vals {
                    fnv1a_mix(digest, &v.to_bits().to_le_bytes());
                }
            }
        }
    }
}

fn compute_block_draft_identity(
    body: &DraftBody,
    layers: &[&DraftLayer],
    extra: &[&Tensor],
) -> BlockDraftIdentity {
    let mut digest = 0xcbf2_9ce4_8422_2325u64;
    let fc_tag: u8 = match &body.fc {
        Projection::Dense(_) => 0,
        Projection::Quantized(_) => 1,
        Projection::Prism(_) => 2,
        Projection::Nvfp4(_) => 3,
        Projection::Adapted(_) => 4,
        Projection::Checkpoint(_, _) => 5,
    };
    fnv1a_mix(&mut digest, &[fc_tag]);
    fnv1a_mix(
        &mut digest,
        &body.fc.resident_bytes().unwrap_or(0).to_le_bytes(),
    );
    if let Projection::Dense(linear) = &body.fc {
        mix_tensor_sample(&mut digest, linear.weight());
    }
    mix_tensor_sample(&mut digest, &body.hidden_norm);
    mix_tensor_sample(&mut digest, &body.norm);
    if let Some(first) = layers.first() {
        mix_tensor_sample(&mut digest, &first.k_norm);
        fnv1a_mix(
            &mut digest,
            &first.k_proj.resident_bytes().unwrap_or(0).to_le_bytes(),
        );
    }
    for &t in extra {
        mix_tensor_sample(&mut digest, t);
    }

    identity_from_body(body, digest, None)
}

fn identity_from_body(
    body: &DraftBody,
    digest: u64,
    official: Option<core_llm::glimmer::draft::DraftIdentity>,
) -> BlockDraftIdentity {
    let cfg = &body.cfg;
    BlockDraftIdentity {
        format_tag: match cfg.format {
            BlockDraftFormat::DSpine => 1,
            BlockDraftFormat::DFlash2 => 2,
        },
        hidden_size: cfg.hidden_size,
        num_hidden_layers: cfg.num_hidden_layers,
        num_attention_heads: cfg.num_attention_heads,
        num_key_value_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        intermediate_size: cfg.intermediate_size,
        sliding_window: cfg.sliding_window,
        rope_theta_bits: cfg.rope_theta.to_bits(),
        rms_norm_eps_bits: cfg.rms_norm_eps.to_bits(),
        target_layer_ids: cfg.target_layer_ids.clone(),
        block_size: cfg.block_size,
        head_topk: cfg.head_topk,
        vocab_size: cfg.vocab_size,
        mask_token_id: cfg.mask_token_id,
        precision_tag: body.precision.map(|p| match p {
            BlockDraftPrecision::Q8 => 8,
            BlockDraftPrecision::Q4 => 4,
        }),
        dtype_tag: dtype_tag(body.dtype),
        head_tag: hash_head(&cfg.head),
        weight_digest: digest,
        official,
    }
}

/// Compact prefix-cache snapshot of a [`BlockDraftContext`]: contiguous chronological per-layer
/// roped keys and values `[1, kv_heads, rows, head_dim]` (never a full `StaticRing` allocation or
/// CUDA graph handle) plus `next` position and [`BlockDraftIdentity`] fingerprint.
#[derive(Clone, Debug)]
pub struct BlockDraftPrefixSnapshot {
    /// Draft identity that produced this snapshot (prevents cross-model / precision collisions).
    pub identity: BlockDraftIdentity,
    /// Per-layer chronological keys `[1, kv_heads, rows, head_dim]`.
    pub keys: Vec<Tensor>,
    /// Per-layer chronological values `[1, kv_heads, rows, head_dim]`.
    pub values: Vec<Tensor>,
    /// Next sequence position past the snapshotted context (`reused_len`).
    pub next: i32,
}

impl BlockDraftPrefixSnapshot {
    /// Exact byte footprint of the compact stored key/value tensors.
    pub fn bytes(&self) -> u64 {
        use crate::primitives::decode_cache::tensor_bytes;
        self.keys
            .iter()
            .chain(&self.values)
            .map(tensor_bytes)
            .sum::<usize>() as u64
    }

    /// Context rows stored in this snapshot.
    pub fn rows(&self) -> usize {
        self.keys.first().map_or(0, |k| k.dim(2).unwrap_or(0))
    }

    /// Target sequence offset aligned with this snapshot (`next_position == reused_len`).
    pub fn next_position(&self) -> i32 {
        self.next
    }

    /// Return a snapshot aligned to `len` (`next == len`), slicing `[0..len]` when this snapshot
    /// retains all rows from position `0` (`rows == next >= len`), or `None` when older rows
    /// inside the draft's window were already evicted before `len`.
    pub(crate) fn slice_to(&self, len: usize) -> Result<Option<Self>> {
        let next = self.next.max(0) as usize;
        if len == next {
            return Ok(Some(self.clone()));
        }
        if len == 0 || len > next {
            return Ok(None);
        }
        if self.rows() != next {
            return Ok(None);
        }
        let mut keys = Vec::with_capacity(self.keys.len());
        let mut values = Vec::with_capacity(self.values.len());
        for (k, v) in self.keys.iter().zip(&self.values) {
            keys.push(k.narrow(2, 0, len)?.force_contiguous()?);
            values.push(v.narrow(2, 0, len)?.force_contiguous()?);
        }
        Ok(Some(Self {
            identity: self.identity.clone(),
            keys,
            values,
            next: len as i32,
        }))
    }

    /// Synthetic snapshot for non-inference prefix-cache accounting & isolation unit tests.
    #[cfg(test)]
    pub(crate) fn dummy_for_test(
        identity: BlockDraftIdentity,
        layers: usize,
        kv_heads: usize,
        rows: usize,
        head_dim: usize,
        next: i32,
    ) -> Self {
        let mut keys = Vec::with_capacity(layers);
        let mut values = Vec::with_capacity(layers);
        if rows > 0 {
            let shape = (1, kv_heads, rows, head_dim);
            for _ in 0..layers {
                keys.push(Tensor::zeros(shape, DType::F32, &Device::Cpu).expect("dummy draft k"));
                values.push(Tensor::zeros(shape, DType::F32, &Device::Cpu).expect("dummy draft v"));
            }
        }
        Self {
            identity,
            keys,
            values,
            next,
        }
    }
}

/// What both formats load identically: `fc`, the two outer norms and the RoPE table.
pub(crate) struct DraftBody {
    pub(crate) cfg: BlockDraftConfig,
    pub(crate) precision: Option<BlockDraftPrecision>,
    pub(crate) fc: Projection,
    pub(crate) hidden_norm: Tensor,
    pub(crate) norm: Tensor,
    pub(crate) rope: Rope,
    pub(crate) device_rope: DeviceRope,
    pub(crate) device: Device,
    pub(crate) dtype: DType,
}

impl DraftBody {
    /// `fc` and the outer norms from the head group `r`.
    pub(crate) fn load(
        r: &GroupReader<'_>,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
    ) -> Result<Self> {
        let rope = if cfg.verifier_family == Some(core_llm::BlockDraftFamily::Glimmer) {
            Rope::glimmer(cfg.head_dim, cfg.rope_theta, r.device)?
        } else {
            Rope::standard(cfg.head_dim as i32, cfg.rope_theta)
        };
        let device_rope = DeviceRope::new(&rope, r.device)?;
        Ok(Self {
            fc: r.proj("fc.weight", quant_spec(precision))?,
            hidden_norm: r.dense("hidden_norm.weight")?,
            norm: r.dense("norm.weight")?,
            rope,
            device_rope,
            device: r.device.clone(),
            dtype: r.dtype,
            precision,
            cfg,
        })
    }

    fn eps(&self) -> f64 {
        f64::from(self.cfg.rms_norm_eps)
    }

    fn rope_dtype(&self) -> DType {
        if self.cfg.verifier_family == Some(core_llm::BlockDraftFamily::Glimmer) {
            DType::F32
        } else {
            self.dtype
        }
    }

    /// `(cos, sin)` for `n` positions from `start`.
    pub(crate) fn cos_sin(&self, n: usize, start: i32) -> Result<(Tensor, Tensor)> {
        self.rope
            .cos_sin(n as i32, start, self.rope_dtype(), &self.device)
    }

    /// One device-staged ring append pass (`taps` already in `self.dtype`, `n <= cap`), using
    /// staged `ring.state` (`appended` before write) and `ring.rope_pos` (`next..next+n`).
    fn append_ring_device_ops(
        &self,
        layers: &[&DraftLayer],
        ring: &StaticRing,
        taps: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<()> {
        let fc = self.fc.forward(taps)?;
        #[cfg(test)]
        witness::record("context_fc", &fc);
        let x = rms_norm(&fc, &self.hidden_norm, self.eps())?;
        drop(fc);
        #[cfg(test)]
        witness::record("context_norm", &x);
        for (i, layer) in layers.iter().enumerate() {
            #[cfg(test)]
            witness::layer(i, true);
            let (k, v) = layer.key_values(&self.cfg, &x, cos, sin)?;
            write_ring_rows_at(&ring.keys[i], &k, &ring.state, 2)?;
            write_ring_rows_at(&ring.values[i], &v, &ring.state, 2)?;
        }
        Ok(())
    }

    /// Eagerly append `taps` `[1, n, tap_width]` into a static ring (`StaticRing`).
    fn append_ring_eager(
        &self,
        layers: &[&DraftLayer],
        ctx: &mut BlockDraftContext,
        taps: &Tensor,
    ) -> Result<()> {
        let n = taps.dim(1)?;
        if n == 0 {
            return Ok(());
        }
        let ring = ctx
            .ring
            .as_mut()
            .ok_or_else(|| Error::Msg("append_ring_eager requires StaticRing".into()))?;
        let skipped = n.saturating_sub(ring.cap);
        if skipped > 0 {
            ring.appended += skipped;
            ctx.next += skipped as i32;
        }
        let kept = n - skipped;
        let taps = rows_from(taps, skipped, 1)?.to_dtype(self.dtype)?;
        ring.stage_state(ring.appended, &self.device)?;
        let (cos, sin) = if kept <= MAX_DEVICE_STEP_TOKENS {
            ring.stage_rope(ctx.next, kept, &self.device)?;
            let pos = ring.rope_positions(kept)?;
            self.device_rope.cos_sin(&pos, self.rope_dtype())?
        } else {
            self.cos_sin(kept, ctx.next)?
        };
        ring.invalidate_snapshot();
        self.append_ring_device_ops(layers, ring, &taps, &cos, &sin)?;
        let Some(ring) = ctx.ring.as_mut() else {
            unreachable!()
        };
        ring.appended += kept;
        ctx.next += kept as i32;
        Ok(())
    }

    /// Append target rows `taps` `[1, n, tap_width]` — positions `ctx.next..` — to the context
    /// through `layers`' key/value side, then drop rows no later block can see.
    pub(crate) fn append(
        &self,
        layers: &[&DraftLayer],
        ctx: &mut BlockDraftContext,
        taps: &Tensor,
    ) -> Result<()> {
        if ctx.ring.is_some() {
            return self.append_ring_eager(layers, ctx, taps);
        }
        let n = taps.dim(1)?;
        if n == 0 {
            return Ok(());
        }
        // A row older than the window can never be seen again: feed only the last ones.
        let keep = self.cfg.context_rows();
        let skipped = keep.map_or(0, |k| n.saturating_sub(k));
        let taps = rows_from(taps, skipped, 1)?.to_dtype(self.dtype)?;
        let x = rms_norm(&self.fc.forward(&taps)?, &self.hidden_norm, self.eps())?;
        let (cos, sin) = self.cos_sin(n - skipped, ctx.next + skipped as i32)?;
        let (mut keys, mut values) = (Vec::new(), Vec::new());
        for (i, layer) in layers.iter().enumerate() {
            let (k, v) = layer.key_values(&self.cfg, &x, &cos, &sin)?;
            let (k, v) = match ctx.layer(i) {
                Some((ok, ov)) => (Tensor::cat(&[ok, &k], 2)?, Tensor::cat(&[ov, &v], 2)?),
                None => (k, v),
            };
            let held = k.dim(2)?;
            let (k, v) = match keep {
                Some(keep) if held > keep => (
                    k.narrow(2, held - keep, keep)?.contiguous()?,
                    v.narrow(2, held - keep, keep)?.contiguous()?,
                ),
                _ => (k, v),
            };
            keys.push(k);
            values.push(v);
        }
        ctx.keys = keys;
        ctx.values = values;
        ctx.next += n as i32;
        Ok(())
    }

    /// The attention mask of a `t`-row block at `ctx.next..` over the context's rows then the
    /// block's: a block row at position `p` sees a context row at `c` while `p - c` is inside the
    /// window, and every block row (non-causal) or the block rows up to itself (causal). Built in
    /// the compute dtype — the queries' — on the device; `None` when it masks nothing.
    pub(crate) fn mask(
        &self,
        ctx: &BlockDraftContext,
        t: usize,
        causal: bool,
    ) -> Result<Option<Tensor>> {
        let rows = ctx.rows();
        let window = self.cfg.sliding_window;
        let sees = |i: usize, j: usize| window.is_none_or(|w| i + rows - j < w);
        if !causal && (rows == 0 || sees(t - 1, 0)) {
            return Ok(None);
        }
        let k = rows + t;
        let mut data = vec![0f32; t * k];
        for i in 0..t {
            for j in 0..k {
                let keep = if j < rows {
                    sees(i, j)
                } else {
                    !causal || j - rows <= i
                };
                if !keep {
                    data[i * k + j] = MASK_NEG;
                }
            }
        }
        Ok(Some(
            Tensor::from_vec(data, (1, 1, t, k), &self.device)?.to_dtype(self.dtype)?,
        ))
    }
}

/// Top-`k` token indices (ascending per row) and matching `f32` values on the device via the fused
/// CUDA warp/block kernel (or CPU reference on CPU devices).
fn top_k_ascending_device(logits: &Tensor, k: usize) -> Result<(Tensor, Tensor)> {
    Ok(kernel_top_k_ascending(logits, k)?)
}

/// Host wrapper over [`top_k_ascending_device`] returning `(Vec<Vec<i32>>, cand_u32_tensor)`.
#[cfg(test)]
fn top_k_ascending(logits: &Tensor, k: usize) -> Result<(Vec<Vec<i32>>, Tensor)> {
    let (cand, _) = top_k_ascending_device(logits, k)?;
    let rows: Vec<Vec<i32>> = cand
        .to_vec2::<u32>()?
        .into_iter()
        .map(|row| row.into_iter().map(|t| t as i32).collect())
        .collect();
    Ok((rows, cand))
}

/// The ids every scored row's candidates are scored against: the anchor for row 0, row `i - 1`'s
/// candidates for row `i` — `[n · k]` `u32` on the device.
#[cfg(test)]
fn senders(anchor: i32, cand: &Tensor) -> Result<Tensor> {
    let (n, k) = cand.dims2()?;
    let anchor = Tensor::full(anchor as u32, (1, k), cand.device())?;
    let senders = if n > 1 {
        Tensor::cat(&[&anchor, &cand.narrow(0, 0, n - 1)?], 0)?
    } else {
        anchor
    };
    Ok(senders.flatten_all()?)
}

/// Device-only equivalent of `senders` using a pre-staged `[1, 1]` `U32` `anchor_id` tensor.
fn senders_device(anchor_id: &Tensor, cand: &Tensor) -> Result<Tensor> {
    let (n, k) = cand.dims2()?;
    let anchor = anchor_id.reshape((1, 1))?.broadcast_as((1, k))?;
    let senders = if n > 1 {
        Tensor::cat(&[&anchor, &cand.narrow(0, 0, n - 1)?], 0)?
    } else {
        anchor
    };
    Ok(senders.flatten_all()?.contiguous()?)
}

/// Quantized draft-only shadow `lm_head` built from a dense BF16 target's head (respecting
/// `tie_word_embeddings`), completely outside the target decoder's quantization guards and census
/// (`is_quantized()`, `apply_qwen_lora_adapter()`, `weight_census()`) so target verification remains
/// unmodified BF16 and lossless (SW-7353 AC2).
pub struct DraftShadowHead {
    proj: Projection,
    rows: HeadRows,
}

impl DraftShadowHead {
    /// Quantize a dense `[vocab, hidden]` weight (and optional bias) row-wise in chunks of
    /// [`core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS`] rows onto `device` at `precision`.
    pub fn from_dense_weight(
        weight: &Tensor,
        bias: Option<&Tensor>,
        precision: BlockDraftPrecision,
        device: &Device,
    ) -> Result<Self> {
        let (vocab, hidden) = weight.dims2()?;
        if vocab == 0 {
            return Err(Error::Msg("DraftShadowHead: empty vocab weight".into()));
        }
        let spec = quant_spec(Some(precision)).expect("block draft precision");
        let ggml_dtype = spec.dtype_for_in_dim(hidden);
        let chunk_rows = core_llm::BLOCK_DRAFT_SHADOW_HEAD_CHUNK_ROWS.max(1);
        let first_take = vocab.min(chunk_rows);
        let first_slice = weight
            .narrow(0, 0, first_take)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F32)?;
        let first_qt = QTensor::quantize(&first_slice, ggml_dtype)?;
        let first_data = first_qt.data()?;
        if first_data.len() % first_take != 0 {
            return Err(Error::Msg(format!(
                "DraftShadowHead: quantized chunk byte length {} not divisible by {first_take} rows",
                first_data.len()
            )));
        }
        let row_bytes = first_data.len() / first_take;
        let total_bytes = vocab.checked_mul(row_bytes).ok_or_else(|| {
            Error::Msg(format!(
                "DraftShadowHead: byte length overflow for {vocab} rows of {row_bytes} bytes"
            ))
        })?;
        // Single 8-byte-aligned host buffer: chunks write directly in place without a second
        // full-sized `Vec<u8>` copy on host RAM.
        let mut words = vec![0u64; total_bytes.div_ceil(8)];
        // SAFETY: `words` owns `words.len() * 8 >= total_bytes` initialized bytes and `u8` has
        // alignment 1; `aligned` does not outlive `words`.
        let aligned =
            unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), total_bytes) };
        aligned[..first_data.len()].copy_from_slice(&first_data);
        drop(first_qt);
        drop(first_slice);
        for start in (first_take..vocab).step_by(chunk_rows) {
            let take = (vocab - start).min(chunk_rows);
            let slice = weight
                .narrow(0, start, take)?
                .to_device(&Device::Cpu)?
                .to_dtype(DType::F32)?;
            let qt = QTensor::quantize(&slice, ggml_dtype)?;
            let data = qt.data()?;
            let expected = take * row_bytes;
            if data.len() != expected {
                return Err(Error::Msg(format!(
                    "DraftShadowHead: quantized chunk byte length {} != expected {expected}",
                    data.len()
                )));
            }
            let offset = start * row_bytes;
            aligned[offset..offset + expected].copy_from_slice(&data);
        }
        let qtensor = candle_core::quantized::ggml_file::qtensor_from_ggml(
            ggml_dtype,
            aligned,
            vec![vocab, hidden],
            device,
        )?;
        let bias = bias.map(|b| b.to_device(device)).transpose()?;
        let proj = Projection::load_qtensor(qtensor, bias)?;
        let rows = HeadRows::new(&proj)?;
        Ok(Self { proj, rows })
    }

    /// Quantized projection underlying this shadow head.
    pub fn projection(&self) -> &Projection {
        &self.proj
    }

    /// Row accessor for DSpine candidate refinement over the shadow head.
    pub fn head_rows(&self) -> &HeadRows {
        &self.rows
    }
}

impl TargetHead for DraftShadowHead {
    fn logits(&self, rows: &Tensor) -> Result<Tensor> {
        self.proj.forward(rows)
    }

    fn scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor> {
        self.rows.scores(&self.proj, rows, ids)
    }
}

/// A proposal's per-row candidates (ascending) and its `[rows, K, K]` row-major score table.
pub type BlockProposal = (Vec<Vec<i32>>, Vec<f32>);

/// The target's LM head as a block draft reads it.
pub trait TargetHead {
    /// The whole vocabulary's logits of normalized rows `[n, hidden]` → `[n, vocab]`.
    fn logits(&self, rows: &Tensor) -> Result<Tensor>;

    /// The logits of only `ids` `[groups, K]` (`U32`) for normalized rows
    /// `[groups, senders, hidden]` → `[groups, senders, K]` f32: the [`Self::logits`] columns of
    /// those ids, read without the rest of the vocabulary where the head allows (DSpine's
    /// refinement rescores each row's candidates only).
    fn scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor>;
}

impl TargetHead for crate::models::qwen35::Qwen35Model {
    fn logits(&self, rows: &Tensor) -> Result<Tensor> {
        self.lm_head(rows)
    }

    fn scores(&self, rows: &Tensor, ids: &Tensor) -> Result<Tensor> {
        self.lm_head_scores(rows, ids)
    }
}

/// The code bridge's tensors (never quantized: the refinement depends on their rounding), plus
/// the f32 copies the refinement computes with.
struct Bridge {
    read_weight: Tensor,
    early_read_weights: Tensor,
    feature_write_weights: Tensor,
    codebook: Tensor,
    gate_bias: Tensor,
    /// `[3R, C]` = `[gate; predecessor_gate; prev]`: one matmul yields a row's query, sender and
    /// value parts.
    packed: Tensor,
    predecessor_gate_f32: Tensor,
    prev_f32: Tensor,
    last_write_f32: Tensor,
}

/// A loaded DSpine draft (Tencent's `DSpineDraftModel`): a causal block whose every layer carries
/// a code-bridge write from each row's predecessor, the last write redone per candidate sender.
pub struct DSpineDraft {
    body: DraftBody,
    layers: Vec<DraftLayer>,
    bridge: Bridge,
    code_size: usize,
    bridge_rank: usize,
    bridge_eps: f64,
    identity: std::sync::OnceLock<BlockDraftIdentity>,
}

/// One DSpine block forward's outputs: the final-normalized draft rows, and the last write's
/// pre-write state for those rows, which the refinement redoes per sender.
struct DSpineBlock {
    rows: Tensor,
    raw: Tensor,
    rms: Tensor,
    query: Tensor,
}

impl DSpineDraft {
    /// Check the version markers and the disabled terminal projection (the checks group, read and
    /// dropped before anything is built), then build from the remaining groups.
    fn load(
        source: &DraftSource,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
        groups: &[BlockDraftLoadGroup],
        device: &Device,
        dtype: DType,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        let tensors = |e: Error| BlockDraftRefusal::Tensors(e.to_string());
        let (checks, built) = groups
            .split_first()
            .ok_or_else(|| BlockDraftRefusal::Tensors("a DSpine load has a checks group".into()))?;
        let reader = GroupReader {
            source,
            tensors: &checks.tensors,
            device: &Device::Cpu,
            dtype: DType::F32,
            glimmer: None,
        };
        let (markers, out) = checks.tensors.split_at(checks.tensors.len() - 1);
        for marker in markers {
            let version = reader
                .host(marker)
                .and_then(|t| Ok(t.to_dtype(DType::I64)?.flatten_all()?.to_vec1::<i64>()?))
                .map_err(tensors)?;
            if version != [1] {
                return Err(BlockDraftRefusal::Tensors(format!(
                    "`{marker}` is not version 1"
                )));
            }
        }
        let peak = reader
            .host(&out[0])
            .and_then(|t| Ok(f32(&t)?.abs()?.max_all()?.to_scalar::<f32>()?))
            .map_err(tensors)?;
        if peak != 0.0 {
            return Err(BlockDraftRefusal::Tensors(
                "the terminal-disabled checkpoint has a nonzero terminal projection".into(),
            ));
        }
        Self::build(source, cfg, precision, built, device, dtype).map_err(tensors)
    }

    fn build(
        source: &DraftSource,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
        groups: &[BlockDraftLoadGroup],
        device: &Device,
        dtype: DType,
    ) -> Result<Self> {
        let BlockDraftHead::DSpine {
            code_size,
            bridge_rank,
            bridge_eps,
        } = cfg.head
        else {
            return Err(Error::Msg("not a DSpine config".into()));
        };
        let reader = |g| GroupReader::of(source, g, device, dtype);
        let (head, layer_groups) = groups
            .split_last()
            .ok_or_else(|| Error::Msg("a DSpine load has a head group".into()))?;
        let layers = layer_groups
            .iter()
            .enumerate()
            .map(|(i, g)| DraftLayer::load(&reader(g), i, quant_spec(precision)))
            .collect::<Result<Vec<_>>>()?;
        if layers.len() != cfg.num_hidden_layers {
            return Err(Error::Msg(format!(
                "{} load groups for {} layers",
                layers.len(),
                cfg.num_hidden_layers
            )));
        }
        let r = reader(head);
        let b = |s: &str| r.dense(&format!("selected_prefix_bridge.{s}"));
        let (gate, predecessor, prev) = (
            b("gate.weight")?,
            b("predecessor_gate.weight")?,
            b("prev.weight")?,
        );
        let feature_write_weights = b("feature_write_weights")?;
        let bridge = Bridge {
            read_weight: b("read_weight")?,
            early_read_weights: b("early_read_weights")?,
            codebook: b("codebook")?,
            gate_bias: f32(&b("gate.bias")?)?,
            packed: Tensor::cat(&[&gate, &predecessor, &prev], 0)?,
            predecessor_gate_f32: f32(&predecessor)?,
            prev_f32: f32(&prev)?,
            last_write_f32: f32(&feature_write_weights.get(layers.len() - 1)?)?,
            feature_write_weights,
        };
        Ok(Self {
            body: DraftBody::load(&r, cfg, precision)?,
            layers,
            bridge,
            code_size,
            bridge_rank,
            bridge_eps: f64::from(bridge_eps),
            identity: std::sync::OnceLock::new(),
        })
    }

    /// One block forward over `embeds` `[1, T, hidden]` at positions `ctx.next..`, attending to
    /// the context and causally within the block. The context is read, not written.
    fn block(&self, ctx: &BlockDraftContext, embeds: &Tensor, anchor: i32) -> Result<DSpineBlock> {
        let body = &self.body;
        let t = embeds.dim(1)?;
        let (cos, sin) = body.cos_sin(t, ctx.next)?;
        let additive = body.mask(ctx, t, true)?;
        let mask = additive
            .as_ref()
            .map_or(AttnMask::Causal, AttnMask::Additive);
        let sqrt_c = (self.code_size as f64).sqrt();
        let anchor_code = (f32(&self.bridge.codebook.get(anchor as usize)?)? * sqrt_c)?
            .to_dtype(body.dtype)?
            .reshape((1, 1, ()))?;
        let mut residual = embeds.to_dtype(body.dtype)?;
        let mut x_in = rms_norm(&residual, &self.layers[0].input_layernorm, body.eps())?;
        let last = self.layers.len() - 1;
        let mut stash = None;
        for (i, layer) in self.layers.iter().enumerate() {
            let attn = layer.attend(&body.cfg, &x_in, ctx.layer(i), (&cos, &sin), mask)?;
            let h = (&residual + attn)?;
            let normed = rms_norm(&h, &layer.post_attention_layernorm, body.eps())?;
            let out = (&h + layer.mlp(&body.cfg, &normed)?)?;
            let next_norm = match self.layers.get(i + 1) {
                Some(next) => &next.input_layernorm,
                None => &body.norm,
            };
            let (normed, written, pre) = self.write(&out, i, next_norm, &anchor_code)?;
            if i == last {
                stash = Some(pre);
            }
            x_in = normed;
            residual = written;
        }
        let (raw, rms, query) = stash.ok_or_else(|| Error::Msg("DSpine: no draft layer".into()))?;
        let tail = |a: &Tensor| -> Result<Tensor> { Ok(rows_from(a, 1, 1)?.squeeze(0)?) };
        Ok(DSpineBlock {
            rows: tail(&x_in)?,
            raw: tail(&raw)?,
            rms: tail(&rms)?,
            query: tail(&query)?,
        })
    }

    /// One code-bridge write after `layer` (the reference's `DSpineCodeBridge.__call__`): returns
    /// `(next_norm(out), out, (raw f32, rms, query f32))`.
    #[allow(clippy::type_complexity)]
    fn write(
        &self,
        hidden: &Tensor,
        layer: usize,
        next_norm: &Tensor,
        anchor_code: &Tensor,
    ) -> Result<(Tensor, Tensor, (Tensor, Tensor, Tensor))> {
        let (b, body) = (&self.bridge, &self.body);
        let (t, r) = (hidden.dim(1)?, self.bridge_rank);
        let sqrt_c = (self.code_size as f64).sqrt();
        let f = f32(hidden)?;
        let rms = f
            .sqr()?
            .mean_keepdim(D::Minus1)?
            .maximum(F32_TINY)?
            .sqrt()?; // [1, T, 1]
        let normalized = f
            .broadcast_div(&(&rms + self.bridge_eps)?)?
            .to_dtype(body.dtype)?;
        let read = if layer + 1 == self.layers.len() {
            b.read_weight.clone()
        } else {
            b.early_read_weights.get(layer)?
        };
        let projected = f32(&mm(&normalized, &read)?)?;
        let norm = projected.sqr()?.sum_keepdim(D::Minus1)?.sqrt()?;
        let codes = (projected * sqrt_c)?
            .broadcast_div(&(norm + self.bridge_eps)?)?
            .to_dtype(body.dtype)?;
        let codes = Tensor::cat(&[anchor_code, &rows_from(&codes, 1, 1)?], 1)?;
        let packed = f32(&mm(&codes, &b.packed)?)?;
        let (q, s, v) = (
            packed.narrow(2, 0, r)?,
            packed.narrow(2, r, r)?,
            packed.narrow(2, 2 * r, r)?,
        );
        let gate = sigmoid(
            &(rows_from(&q, 1, 1)? + s.narrow(1, 0, t - 1)?)?.broadcast_add(&b.gate_bias)?,
        )?;
        let zeros = Tensor::zeros((1, 1, r), DType::F32, &body.device)?;
        let message =
            Tensor::cat(&[&zeros, &(gate * v.narrow(1, 0, t - 1)?)?], 1)?.to_dtype(body.dtype)?;
        let write = b.feature_write_weights.get(layer)?;
        let delta = f32(&mm(&message, &write)?)?;
        let mut not_anchor = vec![1f32; t];
        not_anchor[0] = 0.0;
        let not_anchor = Tensor::from_vec(not_anchor, (1, t, 1), &body.device)?;
        let out =
            (&f + delta.broadcast_mul(&rms)?.broadcast_mul(&not_anchor)?)?.to_dtype(body.dtype)?;
        let x = f32(&out)?;
        let y = x
            .broadcast_mul(
                &(x.sqr()?.mean_keepdim(D::Minus1)? + body.eps())?
                    .recip()?
                    .sqrt()?,
            )?
            .to_dtype(body.dtype)?;
        let normed = f32(&y)?
            .broadcast_mul(&f32(next_norm)?)?
            .to_dtype(body.dtype)?;
        Ok((normed, out, (f, rms.squeeze(D::Minus1)?, q)))
    }

    /// Device-only refinement table (`cand [n, K] U32`, `table [n, K, K] F32`).
    fn table_device(
        &self,
        block: &DSpineBlock,
        anchor_ids: &Tensor,
        head: &dyn TargetHead,
    ) -> Result<(Tensor, Tensor)> {
        let (b, body) = (&self.bridge, &self.body);
        let n = block.rows.dim(0)?;
        let logits = head.logits(&block.rows)?;
        let (cand, _) = top_k_ascending_device(&logits, body.cfg.head_topk)?;
        let k = cand.dim(1)?;
        let sqrt_c = (self.code_size as f64).sqrt();
        let s_ids = senders_device(anchor_ids, &cand)?;
        let e = (f32(&b.codebook.index_select(&s_ids, 0)?)? * sqrt_c)?.reshape((n, k, ()))?;
        let gate = sigmoid(
            &mm(&e, &b.predecessor_gate_f32)?
                .broadcast_add(&block.query.unsqueeze(1)?)?
                .broadcast_add(&b.gate_bias)?,
        )?;
        let delta = mm(&(gate * mm(&e, &b.prev_f32)?)?, &b.last_write_f32)?;
        let refined = delta
            .broadcast_mul(&block.rms.reshape((n, 1, 1))?)?
            .broadcast_add(&block.raw.unsqueeze(1)?)?;
        let norm = (refined.sqr()?.mean_keepdim(D::Minus1)? + body.eps())?.sqrt()?;
        let normalized = refined
            .broadcast_div(&norm)?
            .broadcast_mul(&f32(&body.norm)?)?
            .to_dtype(body.dtype)?;
        let table = head.scores(&normalized, &cand)?;
        Ok((cand, table))
    }

    /// The exact-sender refinement table (the reference's `sampled_table`): each draft row's
    /// top-`K` candidates under the target's LM head `head`, and their scores for every candidate
    /// sender of the row before — the refined rows scored by the same head.
    fn table(
        &self,
        block: &DSpineBlock,
        anchor: i32,
        head: &dyn TargetHead,
    ) -> Result<BlockProposal> {
        let anchor_t = Tensor::new(&[anchor as u32], &self.body.device)?;
        let (cand, table) = self.table_device(block, &anchor_t, head)?;
        let candidates: Vec<Vec<i32>> = cand
            .to_vec2::<u32>()?
            .into_iter()
            .map(|row| row.into_iter().map(|t| t as i32).collect())
            .collect();
        Ok((candidates, table.flatten_all()?.to_vec1::<f32>()?))
    }
}

/// One grouped dynamic causal convolution (`GroupedDynamicCausalConv`): a `[2, taps, hidden]`
/// base kernel (stage × tap) and the projection that gives every row its own per-group taps.
struct DynamicConv {
    base_kernel: Tensor,
    kernel_projection: Projection,
}

/// The reference's `_grouped_dynamic_convolve`: `hidden` `[1, T, H]` viewed as `G` groups of
/// `group_size` channels; output row `t` sums, over taps `o`, `(base[o] + dynamic[t, o, g]) ·
/// hidden[t - o]` (zero before the block). Fuses the common 2-tap `F32`/`BF16` path without
/// per-tap zero-pad `cat` allocations (SW-7353 AC1).
fn convolve(hidden: &Tensor, dynamic: &Tensor, base: &Tensor, group_size: usize) -> Result<Tensor> {
    let taps = base.dim(0)?;
    if taps == 2 && matches!(hidden.dtype(), DType::F32 | DType::BF16) {
        return Ok(convolve2(hidden, base, dynamic, group_size, 0)?);
    }
    let (_, t, h) = hidden.dims3()?;
    let groups = h / group_size;
    let blocks = hidden.reshape((1, t, groups, group_size))?;
    let mut out = blocks.zeros_like()?;
    for offset in 0..taps {
        let values = if offset == 0 {
            blocks.clone()
        } else {
            let zeros = Tensor::zeros(
                (1, offset.min(t), groups, group_size),
                hidden.dtype(),
                hidden.device(),
            )?;
            if offset >= t {
                zeros
            } else {
                Tensor::cat(&[&zeros, &blocks.narrow(1, 0, t - offset)?], 1)?
            }
        };
        let kernel = base.get(offset)?.reshape((1, 1, groups, group_size))?;
        out = (out + values.broadcast_mul(&kernel)?)?;
        let tap = dynamic.narrow(2, offset, 1)?.reshape((1, t, groups, 1))?;
        out = (out + values.broadcast_mul(&tap)?)?;
    }
    Ok(out.reshape((1, t, h))?)
}

impl DynamicConv {
    fn load(r: &GroupReader<'_>, prefix: &str, quant: Option<QuantSpec>) -> Result<Self> {
        Ok(Self {
            base_kernel: r.dense(&format!("{prefix}.base_kernel"))?,
            kernel_projection: r.proj(&format!("{prefix}.kernel_projection.weight"), quant)?,
        })
    }

    /// The dynamic taps of `hidden`. `fp32` widens the matmul's operands and rounds its product
    /// once to `hidden`'s dtype ([`fp32_kernels`]).
    fn project(&self, hidden: &Tensor, fp32: bool) -> Result<Tensor> {
        if fp32 {
            let wide = self.kernel_projection.forward_upcast(&f32(hidden)?)?;
            return Ok(wide.to_dtype(hidden.dtype())?);
        }
        self.kernel_projection.forward(hidden)
    }

    /// `prepare`: the first-stage convolution of `hidden` and the second stage's taps.
    fn prepare(
        &self,
        hidden: &Tensor,
        taps: usize,
        group_size: usize,
        fp32: bool,
    ) -> Result<(Tensor, Tensor)> {
        let (_, t, h) = hidden.dims3()?;
        #[cfg(all(test, feature = "model-inference-proof"))]
        if witness::draft_arithmetic(witness::DraftArithmetic::Dense) {
            // SW-7679 made this recorded arm the stock arithmetic: only its count remains.
            assert!(
                fp32,
                "the dense arm is the official draft's stock arithmetic"
            );
            witness::count_draft_arithmetic();
        }
        let dynamic = self
            .project(hidden, fp32)?
            .reshape((1, t, 2, taps, h / group_size))?;
        #[cfg(test)]
        witness::draft_operand("dynamic", &dynamic);
        if taps == 2 && matches!(hidden.dtype(), DType::F32 | DType::BF16) {
            let base = self.base_kernel.get(0)?;
            let out = convolve2(hidden, &base, &dynamic, group_size, 0)?;
            return Ok((out, dynamic));
        }
        let first = dynamic.narrow(2, 0, 1)?.squeeze(2)?;
        let second = dynamic.narrow(2, 1, 1)?.squeeze(2)?;
        let base = self.base_kernel.get(0)?;
        Ok((convolve(hidden, &first, &base, group_size)?, second))
    }

    /// `finish`: the second-stage convolution of the sublayer's output with `prepare`'s taps.
    fn finish(&self, hidden: &Tensor, second: &Tensor, group_size: usize) -> Result<Tensor> {
        let base = self.base_kernel.get(1)?;
        if second.rank() == 5
            && base.dim(0)? == 2
            && matches!(hidden.dtype(), DType::F32 | DType::BF16)
        {
            return Ok(convolve2(hidden, &base, second, group_size, 1)?);
        }
        convolve(hidden, second, &base, group_size)
    }
}

/// One DFlash2 layer: the Qwen3 body and its two convolutions.
struct DFlash2Layer {
    body: DraftLayer,
    attention_conv: DynamicConv,
    mlp_conv: DynamicConv,
}

/// A loaded DFlash2 draft (Inco's `DFlash2DraftModel`): a parallel block whose layers carry
/// two-tap dynamic convolutions, with a candidate-path selector that scores each row's top-`K`
/// candidates against its predecessor: `unary(c) + Σ_r pred[p]_r · h_i,r · succ[c]_r`.
pub struct DFlash2Draft {
    body: DraftBody,
    layers: Vec<DFlash2Layer>,
    selector: Projection,
    predecessor: Tensor,
    successor: Tensor,
    taps: usize,
    group_size: usize,
    causal: bool,
    embedding_scale: f32,
    output_multiplier: f32,
    softcap: Option<f32>,
    identity: std::sync::OnceLock<BlockDraftIdentity>,
    official: Option<core_llm::glimmer::draft::DraftIdentity>,
}

/// Whether an official draft's two `kernel_projection`s per layer accumulate in FP32 and round
/// once. cuBLAS serves this BF16 shape with one long truncating chain, whose error the layers
/// amplify (SW-7679). The matmul widens the retained BF16 weight for one call at a time: keeping
/// ten FP32 copies would hold five times the bytes for the life of the load.
fn fp32_kernels(tier: core_llm::glimmer::draft::DraftTier) -> bool {
    use core_llm::glimmer::draft::DraftTier;
    match tier {
        DraftTier::Bf16 | DraftTier::Nvfp4 => true,
        DraftTier::Int4 => false,
    }
}

/// Captures retain independent pools for multiple append and block shapes.
/// The official assistant's source-bound estimate currently accounts only
/// for eager request workspace. Expose that refusal until SW-7600 qualifies
/// and prices those additional pools.
fn dflash_graph_refusal(official_glimmer: bool) -> Option<&'static str> {
    official_glimmer.then_some("Glimmer official draft CUDA graph pools are not memory-qualified")
}

#[cfg(any(feature = "cuda", test))]
fn dflash_capture_allowed(official_glimmer: bool, has_ring: bool) -> bool {
    has_ring && dflash_graph_refusal(official_glimmer).is_none()
}

impl DFlash2Draft {
    /// [`fp32_kernels`] of the sealed official draft; every other draft keeps its own dtype.
    fn fp32_kernels(&self) -> bool {
        self.official.as_ref().is_some_and(|d| fp32_kernels(d.tier))
    }

    fn build(
        source: &DraftSource,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
        groups: &[BlockDraftLoadGroup],
        device: &Device,
        dtype: DType,
        glimmer: Option<&GlimmerPacked>,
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
            return Err(Error::Msg("not a DFlash2 config".into()));
        };
        let quant = quant_spec(precision);
        let reader = |g| GroupReader {
            glimmer,
            ..GroupReader::of(source, g, device, dtype)
        };
        let (head, layer_groups) = groups
            .split_last()
            .ok_or_else(|| Error::Msg("a DFlash2 load has a head group".into()))?;
        let layers = layer_groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let r = reader(g);
                let [attention, mlp] = DFLASH2_CONVS;
                Ok(DFlash2Layer {
                    body: DraftLayer::load(&r, i, quant)?,
                    attention_conv: DynamicConv::load(
                        &r,
                        &format!("layers.{i}.{attention}"),
                        quant,
                    )?,
                    mlp_conv: DynamicConv::load(&r, &format!("layers.{i}.{mlp}"), quant)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if layers.len() != cfg.num_hidden_layers {
            return Err(Error::Msg(format!(
                "{} load groups for {} layers",
                layers.len(),
                cfg.num_hidden_layers
            )));
        }
        let r = reader(head);
        let s = |n: &str| format!("candidate_selector.{n}");
        Ok(Self {
            selector: r.proj(&s("hidden_projection.weight"), quant)?,
            predecessor: r.dense(&s("predecessor_codebook"))?,
            successor: r.dense(&s("successor_codebook"))?,
            body: DraftBody::load(&r, cfg, precision)?,
            layers,
            taps: conv_kernel_size,
            group_size: conv_group_size,
            causal,
            embedding_scale: input_embedding_scale,
            output_multiplier,
            softcap: final_logit_softcapping,
            identity: std::sync::OnceLock::new(),
            official: None,
        })
    }

    /// One parallel block forward over `embeds` `[1, T, hidden]` (already in `self.body.dtype` on
    /// ring/device execution), using `DeviceRope` + static-ring `dflash_block_attention` when `ring`
    /// is present and `t <= MAX_DEVICE_STEP_TOKENS`, returning normalized draft rows `[T - 1, hidden]`.
    fn block_ring_core(
        &self,
        ring: &StaticRing,
        embeds: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let body = &self.body;
        let (taps, groups, eps) = (self.taps, self.group_size, body.eps());
        let fp32 = self.fp32_kernels();
        let mut x = embeds.clone();
        if self.embedding_scale != 1.0 {
            x = (x * f64::from(self.embedding_scale))?;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            #[cfg(test)]
            {
                witness::layer(i, false);
                witness::draft_phase("attn");
                witness::draft_operand("input", &x);
            }
            let normed = rms_norm(&x, &layer.body.input_layernorm, eps)?;
            #[cfg(test)]
            witness::draft_operand("norm", &normed);
            let (h, second) = layer.attention_conv.prepare(&normed, taps, groups, fp32)?;
            #[cfg(test)]
            witness::record("attn_pre", &h);
            let attn = layer.body.attend_dflash_ring(
                &body.cfg,
                &h,
                &ring.keys[i],
                &ring.values[i],
                &ring.state,
                (cos, sin),
                self.causal,
            )?;
            let update = layer.attention_conv.finish(&attn, &second, groups)?;
            #[cfg(test)]
            witness::record("attn_post", &update);
            x = (&x + update)?;
            #[cfg(test)]
            {
                witness::draft_phase("mlp");
                witness::draft_operand("input", &x);
            }
            let normed = rms_norm(&x, &layer.body.post_attention_layernorm, eps)?;
            #[cfg(test)]
            witness::draft_operand("norm", &normed);
            let (h, second) = layer.mlp_conv.prepare(&normed, taps, groups, fp32)?;
            #[cfg(test)]
            witness::record("mlp_pre", &h);
            let mlp = layer.body.mlp(&body.cfg, &h)?;
            let update = layer.mlp_conv.finish(&mlp, &second, groups)?;
            #[cfg(test)]
            witness::record("mlp_post", &update);
            x = (&x + update)?;
            #[cfg(test)]
            witness::record("residual", &x);
        }
        Ok(rms_norm(&rows_from(&x, 1, 1)?, &body.norm, eps)?.squeeze(0)?)
    }

    fn block_eager(&self, ctx: &BlockDraftContext, embeds: &Tensor) -> Result<Tensor> {
        let body = &self.body;
        let t = embeds.dim(1)?;
        if let Some(ring) = &ctx.ring {
            ring.stage_state(ring.appended, &body.device)?;
            let (cos, sin) = if t <= MAX_DEVICE_STEP_TOKENS {
                ring.stage_rope(ctx.next, t, &body.device)?;
                let pos = ring.rope_positions(t)?;
                body.device_rope.cos_sin(&pos, body.rope_dtype())?
            } else {
                body.cos_sin(t, ctx.next)?
            };
            let embeds = embeds.to_dtype(body.dtype)?;
            return self.block_ring_core(ring, &embeds, &cos, &sin);
        }
        let (cos, sin) = body.cos_sin(t, ctx.next)?;
        let additive = body.mask(ctx, t, self.causal)?;
        let mask = additive.as_ref().map_or(AttnMask::None, AttnMask::Additive);
        let (taps, groups, eps) = (self.taps, self.group_size, body.eps());
        let fp32 = self.fp32_kernels();
        let mut x = embeds.to_dtype(body.dtype)?;
        if self.embedding_scale != 1.0 {
            x = (x * f64::from(self.embedding_scale))?;
        }
        for (i, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&x, &layer.body.input_layernorm, eps)?;
            let (h, second) = layer.attention_conv.prepare(&normed, taps, groups, fp32)?;
            let attn = layer
                .body
                .attend(&body.cfg, &h, ctx.layer(i), (&cos, &sin), mask)?;
            x = (&x + layer.attention_conv.finish(&attn, &second, groups)?)?;
            let normed = rms_norm(&x, &layer.body.post_attention_layernorm, eps)?;
            let (h, second) = layer.mlp_conv.prepare(&normed, taps, groups, fp32)?;
            let mlp = layer.body.mlp(&body.cfg, &h)?;
            x = (&x + layer.mlp_conv.finish(&mlp, &second, groups)?)?;
        }
        Ok(rms_norm(&rows_from(&x, 1, 1)?, &body.norm, eps)?.squeeze(0)?)
    }

    /// One parallel block forward over `embeds` `[1, T, hidden]` at positions `ctx.next..`: the
    /// final-normalized draft rows (block rows `1..`) `[T - 1, hidden]`. Captures fixed-`T`
    /// steps in a CUDA graph when `ctx` carries a `StaticRing` on CUDA and CUDA graphs are on.
    fn block(&self, ctx: &BlockDraftContext, embeds: &Tensor) -> Result<Tensor> {
        if self.official.is_some() {
            core_llm::glimmer::draft::check_block_input(&self.body.cfg, ctx.next, embeds.dims())
                .map_err(|err| Error::Msg(err.to_string()))?;
        }
        #[cfg(feature = "cuda")]
        if dflash_capture_allowed(self.official.is_some(), ctx.ring.is_some()) {
            return dflash_graphs::block_step(self, ctx, embeds);
        }
        self.block_eager(ctx, embeds)
    }

    /// Device-only candidate-path selector table: returns `(cand [n, K] U32, table [n, K, K] F32)`.
    fn table_device(
        &self,
        rows: &Tensor,
        anchor_ids: &Tensor,
        head: &dyn TargetHead,
    ) -> Result<(Tensor, Tensor)> {
        let raw_logits = head.logits(rows)?;
        let (cand, unary) = if self.output_multiplier != 1.0 || self.softcap.is_some() {
            let mut logits = f32(&raw_logits)?;
            if self.output_multiplier != 1.0 {
                logits = (logits * f64::from(self.output_multiplier))?;
            }
            if let Some(cap) = self.softcap {
                logits = ((logits / f64::from(cap))?.tanh()? * f64::from(cap))?;
            }
            top_k_ascending_device(&logits, self.body.cfg.head_topk)?
        } else {
            top_k_ascending_device(&raw_logits, self.body.cfg.head_topk)?
        };
        let table = self.selector_table(rows, anchor_ids, &cand, &unary)?;
        Ok((cand, table))
    }

    fn selector_table(
        &self,
        rows: &Tensor,
        anchor_ids: &Tensor,
        cand: &Tensor,
        unary: &Tensor,
    ) -> Result<Tensor> {
        let n = rows.dim(0)?;
        let k = cand.dim(1)?;
        let gather = |book: &Tensor, ids: &Tensor| -> Result<Tensor> {
            Ok(f32(&book.index_select(&ids.flatten_all()?, 0)?)?.reshape((n, k, ()))?)
        };
        let hidden = f32(&self.selector.forward(rows)?)?.unsqueeze(1)?;
        let s_ids = senders_device(anchor_ids, cand)?;
        let weighted = gather(&self.predecessor, &s_ids)?.broadcast_mul(&hidden)?;
        let edges = weighted.matmul(&gather(&self.successor, cand)?.transpose(1, 2)?)?;
        let table = edges.broadcast_add(&unary.unsqueeze(1)?)?;
        Ok(table)
    }

    /// The candidate-path selector's table for the draft `rows` `[n, hidden]`.
    fn table(&self, rows: &Tensor, anchor: i32, head: &dyn TargetHead) -> Result<BlockProposal> {
        let anchor_t = Tensor::new(&[anchor as u32], &self.body.device)?;
        let (cand, table) = self.table_device(rows, &anchor_t, head)?;
        let candidates: Vec<Vec<i32>> = cand
            .to_vec2::<u32>()?
            .into_iter()
            .map(|row| row.into_iter().map(|t| t as i32).collect())
            .collect();
        Ok((candidates, table.flatten_all()?.to_vec1::<f32>()?))
    }
}

/// A loaded block draft in the format its checkpoint's `architectures` names (E2, AC2).
pub enum BlockDraft {
    /// Tencent DSpine (`DSpineDraftModel`).
    DSpine(DSpineDraft),
    /// Inco DFlash2 (`DFlash2DraftModel`).
    DFlash2(DFlash2Draft),
}

impl BlockDraft {
    /// Load the draft in `dir` at `precision` on `device` in `dtype` (the target's), in the
    /// format `cfg` was parsed as. The caller checks the config against its target first
    /// ([`BlockDraftConfig::mismatches`]).
    pub fn load(
        dir: &Path,
        cfg: BlockDraftConfig,
        precision: BlockDraftPrecision,
        device: &Device,
        dtype: DType,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        let source = DraftSource::open_on_device(DraftInput::Directory(dir), device)
            .map_err(|e| BlockDraftRefusal::Tensors(format!("read the weights: {e}")))?;
        Self::from_source(&source, cfg, Some(precision), device, dtype)
    }

    /// Build from `source` — quantized at `precision`, or dense for `None` — after checking every
    /// stored tensor ([`BlockDraftConfig::check_tensors`]), group by group.
    pub fn from_source(
        source: &DraftSource,
        cfg: BlockDraftConfig,
        precision: Option<BlockDraftPrecision>,
        device: &Device,
        dtype: DType,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        if cfg.verifier_family == Some(core_llm::BlockDraftFamily::Glimmer) {
            return Err(BlockDraftRefusal::Precision(
                "Glimmer requires the sealed original draft loader".into(),
            ));
        }
        let stored = source.names();
        cfg.check_tensors(|name| source.shape(name), stored.iter().map(String::as_str))?;
        let groups = cfg.load_groups();
        match cfg.format {
            BlockDraftFormat::DSpine => {
                DSpineDraft::load(source, cfg, precision, &groups, device, dtype).map(Self::DSpine)
            }
            BlockDraftFormat::DFlash2 => {
                DFlash2Draft::build(source, cfg, precision, &groups, device, dtype, None)
                    .map(Self::DFlash2)
                    .map_err(|e| BlockDraftRefusal::Tensors(e.to_string()))
            }
        }
    }

    /// Original BF16 or official packed W4A16 assistant. The exact sealed
    /// target/draft pairing must already have passed core metadata admission.
    /// This constructs the resident native draft only; provider and learned
    /// support are qualified independently.
    pub fn load_glimmer(
        verified: &core_llm::glimmer::draft::VerifiedDraft,
        device: &Device,
    ) -> std::result::Result<Self, BlockDraftRefusal> {
        use core_llm::glimmer::draft::DraftTier;
        let refused = |e: core_llm::Error| BlockDraftRefusal::Tensors(e.to_string());
        let tensor_error = |e: Error| BlockDraftRefusal::Tensors(e.to_string());
        let plan = verified.plan();
        if plan.backend() != core_llm::DecodeBackend::CandleCuda || !device.is_cuda() {
            return Err(BlockDraftRefusal::Precision(
                "Glimmer Candle draft requires CUDA".into(),
            ));
        }
        block_draft_kernels_available(device)
            .map_err(|e| BlockDraftRefusal::Precision(e.to_string()))?;
        verified.ensure_unchanged().map_err(refused)?;
        core_llm::check_load_canceled().map_err(refused)?;
        let source = DraftSource::open_on_device(DraftInput::Glimmer(verified), device)
            .map_err(tensor_error)?;
        let DraftSource::Disk(mapped) = &source else {
            return Err(BlockDraftRefusal::Tensors(
                "Glimmer requires the original mapped source".into(),
            ));
        };
        let stored = mapped.tensors();
        let expected = plan.tensors();
        if stored.len() != expected.len()
            || stored.iter().any(|(name, view)| {
                expected.get(name).is_none_or(|(dtype, shape)| {
                    *dtype != format!("{:?}", view.dtype()) || shape.as_slice() != view.shape()
                })
            })
        {
            return Err(BlockDraftRefusal::Tensors(
                "Glimmer CUDA draft reader changed the exact original layout".into(),
            ));
        }
        drop(stored);
        let packed = match plan.tier() {
            DraftTier::Bf16 => None,
            DraftTier::Int4 => Some(GlimmerPacked::Int4(
                core_llm::glimmer::int4::Plan::from_draft(verified).map_err(refused)?,
            )),
            DraftTier::Nvfp4 => {
                #[cfg(not(feature = "cuda"))]
                return Err(BlockDraftRefusal::Precision(
                    "Glimmer NVFP4 requires native CUDA Blackwell".into(),
                ));
                #[cfg(feature = "cuda")]
                {
                    let loader = crate::modelopt::glimmer::Loader::require(device)
                        .map_err(|e| BlockDraftRefusal::Precision(e.to_string()))?;
                    let packed = core_llm::modelopt::glimmer::Plan::from_draft(verified, |name| {
                        let bytes = glimmer_raw_range(mapped, name, 0..4)
                            .map_err(|e| core_llm::Error::Load(e.to_string()))?;
                        bytes
                            .try_into()
                            .map_err(|_| core_llm::Error::Load(format!("wrong scalar size {name}")))
                    })
                    .map_err(refused)?;
                    Some(GlimmerPacked::Nvfp4(packed, loader))
                }
            }
        };
        let mut draft = DFlash2Draft::build(
            &source,
            plan.config().clone(),
            None,
            &plan.load_groups(),
            device,
            DType::BF16,
            packed.as_ref(),
        )
        .map_err(tensor_error)?;
        let mut quantized = usize::from(draft.body.fc.is_quantized());
        for layer in &draft.layers {
            quantized += [
                &layer.body.q_proj,
                &layer.body.k_proj,
                &layer.body.v_proj,
                &layer.body.o_proj,
                &layer.body.gate_proj,
                &layer.body.up_proj,
                &layer.body.down_proj,
            ]
            .iter()
            .filter(|p| p.is_quantized())
            .count();
            if layer.attention_conv.kernel_projection.is_quantized()
                || layer.mlp_conv.kernel_projection.is_quantized()
            {
                return Err(BlockDraftRefusal::Tensors(
                    "Glimmer draft convolution projection must remain BF16".into(),
                ));
            }
        }
        if quantized != plan.packed_matrices().len() || draft.selector.is_quantized() {
            return Err(BlockDraftRefusal::Tensors(
                "incomplete Glimmer draft native projections or converted selector".into(),
            ));
        }
        draft.official = Some(verified.identity().clone());
        verified.ensure_unchanged().map_err(refused)?;
        core_llm::check_load_canceled().map_err(refused)?;
        Ok(Self::DFlash2(draft))
    }

    /// Original source load accounting plus any shared CUDA native workspace.
    /// All official NVFP4 draft dimensions already align to scale atoms.
    pub fn glimmer_load_bytes(plan: &core_llm::glimmer::draft::DraftPlan) -> Option<u64> {
        use core_llm::glimmer::draft::DraftTier;
        if plan.backend() != core_llm::DecodeBackend::CandleCuda {
            return None;
        }
        let workspace = if plan.tier() == DraftTier::Nvfp4 {
            crate::modelopt::glimmer::WORKSPACE_BYTES as u64
        } else {
            0
        };
        plan.load_bytes().checked_add(workspace)
    }

    /// The plan's request storage plus the one kernel projection widened at a time
    /// ([`fp32_kernels`]): its FP32 weight, input and product for the largest block.
    pub fn glimmer_request_bytes(
        plan: &core_llm::glimmer::draft::DraftPlan,
        max_new_tokens: u32,
    ) -> Option<u64> {
        let base = plan.request_bytes(max_new_tokens)?;
        if !fp32_kernels(plan.tier()) {
            return Some(base);
        }
        let rows = u64::from(max_new_tokens.min(plan.config().max_depth())) + 1;
        let widened = plan
            .tensors()
            .iter()
            .filter(|(name, _)| name.ends_with(".kernel_projection.weight"))
            .map(|(_, (_, shape))| {
                let (out, input) = (shape[0] as u64, shape[1] as u64);
                4 * (out * input + rows * (input + out))
            })
            .max()?;
        base.checked_add(widened)
    }

    /// Named refusal for the official draft's unqualified per-shape graph
    /// capture pools. The shared eager static-ring path remains available.
    /// Target graph controls remain independent.
    pub fn glimmer_graph_capture_refusal(&self) -> Option<&'static str> {
        dflash_graph_refusal(self.glimmer_identity().is_some())
    }

    pub fn glimmer_identity(&self) -> Option<&core_llm::glimmer::draft::DraftIdentity> {
        match self {
            Self::DFlash2(draft) => draft.official.as_ref(),
            Self::DSpine(_) => None,
        }
    }

    fn body(&self) -> &DraftBody {
        match self {
            Self::DSpine(d) => &d.body,
            Self::DFlash2(d) => &d.body,
        }
    }

    fn layers(&self) -> Vec<&DraftLayer> {
        match self {
            Self::DSpine(d) => d.layers.iter().collect(),
            Self::DFlash2(d) => d.layers.iter().map(|l| &l.body).collect(),
        }
    }

    /// The parsed config.
    pub fn config(&self) -> &BlockDraftConfig {
        &self.body().cfg
    }

    /// Generic conversion precision. Exact Glimmer storage is identified by `glimmer_identity`.
    pub fn precision(&self) -> Option<BlockDraftPrecision> {
        self.body().precision
    }

    /// Fingerprint for prefix-cache compatibility checks (config, precision, dtype, and weights).
    pub fn identity(&self) -> &BlockDraftIdentity {
        match self {
            Self::DSpine(d) => d.identity.get_or_init(|| {
                let layers: Vec<&DraftLayer> = d.layers.iter().collect();
                compute_block_draft_identity(
                    &d.body,
                    &layers,
                    &[&d.bridge.read_weight, &d.bridge.codebook],
                )
            }),
            Self::DFlash2(d) => d.identity.get_or_init(|| {
                if let Some(identity) = &d.official {
                    return identity_from_body(&d.body, 0, Some(identity.clone()));
                }
                let layers: Vec<&DraftLayer> = d.layers.iter().map(|l| &l.body).collect();
                compute_block_draft_identity(&d.body, &layers, &[&d.predecessor, &d.successor])
            }),
        }
    }

    /// Exact snapshot byte footprint for a context covering `len` positions (clamped to window).
    pub fn snapshot_bytes_for_len(&self, len: usize) -> Option<u64> {
        let body = self.body();
        let cfg = &body.cfg;
        let rows = cfg.context_rows().map_or(len, |w| len.min(w));
        let elem = body.dtype.size_in_bytes() as u64;
        (rows as u64)
            .checked_mul(2)?
            .checked_mul(cfg.num_hidden_layers as u64)?
            .checked_mul(cfg.num_key_value_heads as u64)?
            .checked_mul(cfg.head_dim as u64)?
            .checked_mul(elem)
    }

    /// Copy compact chronological active context rows into a [`BlockDraftPrefixSnapshot`] (never
    /// retaining a full `StaticRing` allocation or CUDA graph handles).
    pub fn snapshot_context(&self, ctx: &BlockDraftContext) -> Result<BlockDraftPrefixSnapshot> {
        let rows = ctx.rows();
        if rows == 0 {
            return Ok(BlockDraftPrefixSnapshot {
                identity: self.identity().clone(),
                keys: Vec::new(),
                values: Vec::new(),
                next: ctx.next,
            });
        }
        let (raw_keys, raw_values): (Vec<Tensor>, Vec<Tensor>) = if let Some(ring) = &ctx.ring {
            let materialized = ring.materialize_ring_tensors();
            let layers = ring.keys.len();
            (
                materialized[..layers].to_vec(),
                materialized[layers..].to_vec(),
            )
        } else {
            (ctx.keys.clone(), ctx.values.clone())
        };
        let mut keys = Vec::with_capacity(raw_keys.len());
        let mut values = Vec::with_capacity(raw_values.len());
        for (k, v) in raw_keys.iter().zip(&raw_values) {
            keys.push(k.force_contiguous()?);
            values.push(v.force_contiguous()?);
        }
        Ok(BlockDraftPrefixSnapshot {
            identity: self.identity().clone(),
            keys,
            values,
            next: ctx.next,
        })
    }

    /// Restore a live [`BlockDraftContext`] from a matching [`BlockDraftPrefixSnapshot`]. On CUDA
    /// DFlash2, materializes cached chronological KV rows cleanly into a fresh `StaticRing` with
    /// default graph state.
    pub fn restore_context(&self, snap: &BlockDraftPrefixSnapshot) -> Result<BlockDraftContext> {
        if snap.identity != *self.identity() {
            return Err(Error::Msg(
                "block draft prefix snapshot identity mismatch".into(),
            ));
        }
        if snap.keys.len() != snap.values.len() {
            return Err(Error::Msg(
                "block draft prefix snapshot has mismatched key/value layer counts".into(),
            ));
        }
        let body = self.body();
        let expected_layers = body.cfg.num_hidden_layers;
        if !snap.keys.is_empty() && snap.keys.len() != expected_layers {
            return Err(Error::Msg(format!(
                "block draft prefix snapshot has {} layers, expected {expected_layers}",
                snap.keys.len()
            )));
        }
        let mut ctx = self.checked_context(snap.next)?;
        if let Some(ring) = ctx.ring.as_mut() {
            let rows = snap.rows();
            let copy_rows = rows.min(ring.cap);
            if copy_rows > 0 {
                let start = rows - copy_rows;
                ring.stage_state(0, &body.device)?;
                for i in 0..expected_layers {
                    let k = snap.keys[i]
                        .narrow(2, start, copy_rows)?
                        .to_dtype(body.dtype)?
                        .to_device(&body.device)?
                        .contiguous()?;
                    let v = snap.values[i]
                        .narrow(2, start, copy_rows)?
                        .to_dtype(body.dtype)?
                        .to_device(&body.device)?
                        .contiguous()?;
                    write_ring_rows_at(&ring.keys[i], &k, &ring.state, 2)?;
                    write_ring_rows_at(&ring.values[i], &v, &ring.state, 2)?;
                }
                ring.appended = copy_rows;
                ring.staged_state.set(None);
                ring.invalidate_snapshot();
            }
            return Ok(ctx);
        }
        if snap.keys.is_empty() {
            return Ok(ctx);
        }
        let keep = body.cfg.context_rows();
        let rows = snap.rows();
        let (start, take) = match keep {
            Some(k) if rows > k => (rows - k, k),
            _ => (0, rows),
        };
        let mut keys = Vec::with_capacity(expected_layers);
        let mut values = Vec::with_capacity(expected_layers);
        for (k, v) in snap.keys.iter().zip(&snap.values) {
            let k = if start > 0 || !k.device().same_device(&body.device) || k.dtype() != body.dtype
            {
                k.narrow(2, start, take)?
                    .to_dtype(body.dtype)?
                    .to_device(&body.device)?
                    .force_contiguous()?
            } else {
                k.clone()
            };
            let v = if start > 0 || !v.device().same_device(&body.device) || v.dtype() != body.dtype
            {
                v.narrow(2, start, take)?
                    .to_dtype(body.dtype)?
                    .to_device(&body.device)?
                    .force_contiguous()?
            } else {
                v.clone()
            };
            keys.push(k);
            values.push(v);
        }
        ctx.keys = keys;
        ctx.values = values;
        Ok(ctx)
    }

    /// Whether every projection (`fc` and each layer's) holds GGML blocks.
    pub fn is_quantized(&self) -> bool {
        self.body().fc.is_quantized() && self.layers().iter().all(|l| l.is_quantized())
    }

    /// Whether a block row sees only the block rows before it: DSpine always, DFlash2 when its
    /// checkpoint says `is_causal` (the one for Qwen4 does. In those for Qwen3.8 every row sees the
    /// whole block, so a shorter block changes every row's output).
    pub fn causal(&self) -> bool {
        !matches!(
            self.config().head,
            BlockDraftHead::DFlash2 { causal: false, .. }
        )
    }

    /// Official Glimmer requires the CUDA static ring even when allocation fails.
    pub(crate) fn checked_context(&self, start: i32) -> Result<BlockDraftContext> {
        if self.glimmer_identity().is_some() {
            let body = self.body();
            return BlockDraftContext::new_ring(&body.cfg, &body.device, body.dtype, start);
        }
        Ok(self.new_context(start))
    }

    /// An empty context at absolute position `start`. DFlash2 on CUDA uses a preallocated static
    /// circular ring (`StaticRing`) so attention masks and context concatenation are eliminated and
    /// `append_context` + fixed-size `block` forwards capture cleanly in CUDA graphs (SW-7353).
    pub fn new_context(&self, start: i32) -> BlockDraftContext {
        if let Self::DFlash2(d) = self {
            if d.body.device.is_cuda()
                && d.body.cfg.context_rows().is_some()
                && block_draft_kernels_available(&d.body.device).is_ok()
            {
                if let Ok(ctx) =
                    BlockDraftContext::new_ring(&d.body.cfg, &d.body.device, d.body.dtype, start)
                {
                    return ctx;
                }
            }
        }
        BlockDraftContext::new(start)
    }

    /// Append target rows `taps` `[1, n, tap_width]` — positions `ctx.next..` — to the context,
    /// then drop rows no later block can see.
    pub fn append_context(&self, ctx: &mut BlockDraftContext, taps: &Tensor) -> Result<()> {
        if self.glimmer_identity().is_some() {
            core_llm::glimmer::draft::check_context_input(self.config(), ctx.next, taps.dims())
                .map_err(|err| Error::Msg(err.to_string()))?;
        }
        let layers = self.layers();
        #[cfg(feature = "cuda")]
        if let Self::DFlash2(d) = self {
            if dflash_capture_allowed(d.official.is_some(), ctx.ring.is_some()) {
                return dflash_graphs::append_step(d, &layers, ctx, taps);
            }
        }
        self.body().append(&layers, ctx, taps)
    }

    /// One proposal for the block `embeds` `[1, T, hidden]` (the target's embedding of
    /// `[anchor, mask × (T - 1)]`), scoring its first `n` draft rows (`1 <= n <= T - 1`; the rest
    /// only condition a non-causal block, and a causal DSpine block scores all `T - 1`): each
    /// scored row's candidates (ascending) and the `[n, K, K]` table. `head` is the target's LM
    /// head ([`TargetHead`]).
    pub fn propose(
        &self,
        ctx: &BlockDraftContext,
        embeds: &Tensor,
        n: usize,
        anchor: i32,
        head: &dyn TargetHead,
    ) -> Result<BlockProposal> {
        let t = embeds.dim(1)?;
        if n == 0 || n >= t {
            return Err(Error::Msg(format!(
                "block draft: {n} rows scored of a {t}-row block"
            )));
        }
        match self {
            Self::DSpine(_) if n != t - 1 => Err(Error::Msg(format!(
                "block draft: a causal draft scores its whole block ({} rows), not {n}",
                t - 1
            ))),
            Self::DSpine(d) => d.table(&d.block(ctx, embeds, anchor)?, anchor, head),
            Self::DFlash2(d) => d.table(&d.block(ctx, embeds)?.narrow(0, 0, n)?, anchor, head),
        }
    }

    /// Device-only greedy linear walk (`[1, n] U32`) with zero host sync bubble: runs `block`,
    /// `top_k_ascending`, `table_device`, and `greedy_chain` end-to-end on the device (SW-7353 AC1).
    pub fn propose_device(
        &self,
        ctx: &BlockDraftContext,
        embeds: &Tensor,
        n: usize,
        anchor_ids: &Tensor,
        anchor: i32,
        head: &dyn TargetHead,
    ) -> Result<Tensor> {
        let t = embeds.dim(1)?;
        if n == 0 || n >= t {
            return Err(Error::Msg(format!(
                "block draft: {n} rows scored of a {t}-row block"
            )));
        }
        let (cand, table) = match self {
            Self::DSpine(_) if n != t - 1 => {
                return Err(Error::Msg(format!(
                    "block draft: a causal draft scores its whole block ({} rows), not {n}",
                    t - 1
                )));
            }
            Self::DSpine(d) => d.table_device(&d.block(ctx, embeds, anchor)?, anchor_ids, head)?,
            Self::DFlash2(d) => {
                d.table_device(&d.block(ctx, embeds)?.narrow(0, 0, n)?, anchor_ids, head)?
            }
        };
        Ok(greedy_chain(&cand, &table)?)
    }

    /// Context-scoped DFlash2 CUDA graph telemetry (`(captured, replayed, refusal)`).
    #[cfg(test)]
    pub fn draft_graph_stats(&self, ctx: &BlockDraftContext) -> (u64, u64, Option<&'static str>) {
        let _ = self;
        #[cfg(feature = "cuda")]
        {
            return ctx.graphs.borrow().stats();
        }
        #[cfg(not(feature = "cuda"))]
        {
            let _ = ctx;
            (0, 0, None)
        }
    }

    #[cfg(test)]
    pub(crate) fn selector_witness(
        &self,
        rows: &Tensor,
        anchor: i32,
        head: &dyn TargetHead,
        forced: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let Self::DFlash2(d) = self else {
            return Err(Error::Msg("expected DFlash2".into()));
        };
        let anchor = Tensor::new(&[anchor as u32], rows.device())?;
        let logits = f32(&head.logits(rows)?)?;
        let unary = logits.gather(forced, 1)?;
        let forced_scores = d.selector_table(rows, &anchor, forced, &unary)?;
        let (ids, actual) = d.table_device(rows, &anchor, head)?;
        let senders = senders_device(&anchor, &ids)?.reshape(ids.shape())?;
        Ok((
            d.selector.forward(rows)?,
            forced_scores,
            ids,
            senders,
            actual,
        ))
    }

    /// Test-only helper exposing projected + normalized DFlash2 context rows (`[1, n, hidden]`).
    #[cfg(test)]
    pub(crate) fn test_project_context(&self, taps: &Tensor) -> Result<Tensor> {
        let body = self.body();
        let taps = taps.to_dtype(body.dtype)?;
        rms_norm(&body.fc.forward(&taps)?, &body.hidden_norm, body.eps())
    }

    /// Test-only helper exposing normalized DFlash2 draft block rows (`[T - 1, hidden]`).
    #[cfg(test)]
    pub(crate) fn test_dflash2_block_rows(
        &self,
        ctx: &BlockDraftContext,
        embeds: &Tensor,
    ) -> Result<Tensor> {
        match self {
            Self::DFlash2(d) => d.block(ctx, embeds),
            Self::DSpine(_) => Err(Error::Msg("expected DFlash2 block draft".into())),
        }
    }
}

#[cfg(feature = "cuda")]
mod dflash_graphs {
    use std::collections::HashMap;

    use candle_core::{Device, Tensor};

    use super::{BlockDraftContext, DFlash2Draft, DraftLayer, Result, StaticRing};
    use crate::decode::graph::{
        cuda::{bit_identical, capture, Abandoned, Graph},
        stream_capture_refusal, REASON_LAUNCH_FAILED, REASON_REPLAY_MISMATCH,
        REASON_SELF_CHECK_FAILED, REASON_STAGING_FAILED,
    };
    use crate::primitives::device_positions::MAX_DEVICE_STEP_TOKENS;

    enum AppendEntry {
        Warmed,
        Graph {
            graph: Graph,
            taps_stage: Tensor,
            replays: u64,
        },
    }

    enum BlockEntry {
        Warmed,
        Graph {
            graph: Graph,
            embeds_stage: Tensor,
            out_stage: Tensor,
            replays: u64,
        },
    }

    #[derive(Default)]
    pub(super) struct DFlash2GraphState {
        append_shapes: HashMap<usize, AppendEntry>,
        block_shapes: HashMap<usize, BlockEntry>,
        refused: Option<&'static str>,
        captured: u64,
        replayed: u64,
    }

    impl std::fmt::Debug for DFlash2GraphState {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("DFlash2GraphState")
                .field("append_shapes", &self.append_shapes.len())
                .field("block_shapes", &self.block_shapes.len())
                .field("refused", &self.refused)
                .field("captured", &self.captured)
                .field("replayed", &self.replayed)
                .finish()
        }
    }

    impl DFlash2GraphState {
        fn clear_with(&mut self, reason: &'static str) {
            self.append_shapes.clear();
            self.block_shapes.clear();
            self.refused = Some(reason);
        }

        #[cfg(test)]
        pub(super) fn stats(&self) -> (u64, u64, Option<&'static str>) {
            (self.captured, self.replayed, self.refused)
        }
    }

    fn read_ring_rows(ring: &StaticRing, start: usize, n: usize) -> Result<Vec<Tensor>> {
        let slot = start % ring.cap;
        let collect = |bufs: &[Tensor]| -> Result<Vec<Tensor>> {
            let mut out = Vec::with_capacity(bufs.len());
            for t in bufs {
                let rows = if slot + n <= ring.cap {
                    t.narrow(2, slot, n)?.contiguous()?
                } else {
                    let first = ring.cap - slot;
                    let a = t.narrow(2, slot, first)?;
                    let b = t.narrow(2, 0, n - first)?;
                    Tensor::cat(&[&a, &b], 2)?.contiguous()?
                };
                out.push(rows);
            }
            Ok(out)
        };
        let mut res = collect(&ring.keys)?;
        res.extend(collect(&ring.values)?);
        Ok(res)
    }

    fn restore_ring_rows(ring: &StaticRing, start: usize, saved: &[Tensor]) -> Result<()> {
        let layers = ring.keys.len();
        ring.stage_state(start, ring.state.device())?;
        for (i, k_dst) in ring.keys.iter().enumerate() {
            super::write_ring_rows_at(k_dst, &saved[i], &ring.state, 2)?;
            super::write_ring_rows_at(&ring.values[i], &saved[layers + i], &ring.state, 2)?;
        }
        Ok(())
    }

    fn clear_ring_rows(ring: &StaticRing, start: usize, template: &[Tensor]) -> Result<()> {
        let zeros: Vec<Tensor> = template
            .iter()
            .map(Tensor::zeros_like)
            .collect::<candle_core::Result<Vec<_>>>()?;
        restore_ring_rows(ring, start, &zeros)
    }

    fn slices_bit_identical(a: &[Tensor], b: &[Tensor]) -> Result<bool> {
        if a.len() != b.len() {
            return Ok(false);
        }
        for (x, y) in a.iter().zip(b) {
            if !bit_identical(x, y)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn drain_cuda_err(dev: &candle_core::CudaDevice) {
        let _ = dev.cuda_stream().context().check_err();
    }

    pub(super) fn append_step(
        dflash: &DFlash2Draft,
        layers: &[&DraftLayer],
        ctx: &mut BlockDraftContext,
        taps: &Tensor,
    ) -> Result<()> {
        let body = &dflash.body;
        let n = taps.dim(1)?;
        let cap = ctx.ring.as_ref().map_or(0, |r| r.cap);
        if n == 0
            || n > MAX_DEVICE_STEP_TOKENS
            || n >= cap
            || stream_capture_refusal(&body.device).is_some()
            || ctx.graphs.borrow().refused.is_some()
        {
            return body.append(layers, ctx, taps);
        }
        let Device::Cuda(dev) = &body.device else {
            return body.append(layers, ctx, taps);
        };
        let dev = dev.clone();
        let mode = {
            let state = ctx.graphs.borrow();
            match state.append_shapes.get(&n) {
                None => 0u8,
                Some(AppendEntry::Warmed) => 1u8,
                Some(AppendEntry::Graph { replays: 0, .. }) => 2u8,
                Some(AppendEntry::Graph { .. }) => 3u8,
            }
        };
        match mode {
            0 => {
                if let Some(ring) = ctx.ring.as_ref() {
                    ring.stage_state(ring.appended, &body.device)?;
                    ring.stage_rope(ctx.next, n, &body.device)?;
                }
                let _htod = dev.enable_cuda_graph_htod_cache();
                body.append(layers, ctx, taps)?;
                ctx.graphs
                    .borrow_mut()
                    .append_shapes
                    .insert(n, AppendEntry::Warmed);
                Ok(())
            }
            1 => {
                let pre_next = ctx.next;
                let pre_appended = ctx.ring.as_ref().expect("ring").appended;
                if let Some(ring) = ctx.ring.as_ref() {
                    ring.stage_state(pre_appended, &body.device)?;
                    ring.stage_rope(pre_next, n, &body.device)?;
                }
                let _htod = dev.enable_cuda_graph_htod_cache();
                body.append(layers, ctx, taps)?;
                let eager_rows = {
                    let ring = ctx.ring.as_ref().expect("ring");
                    read_ring_rows(ring, pre_appended, n)?
                };
                ctx.next = pre_next;
                if let Some(ring) = ctx.ring.as_mut() {
                    ring.appended = pre_appended;
                    ring.invalidate_snapshot();
                    ring.stage_state(pre_appended, &body.device)?;
                    ring.stage_rope(pre_next, n, &body.device)?;
                }
                let taps_stage =
                    Tensor::zeros((1, n, body.cfg.tap_width()), body.dtype, &body.device)?;
                let taps_cast = taps.to_dtype(body.dtype)?.contiguous()?;
                taps_stage.slice_set(&taps_cast, 0, 0)?;
                let recorded = {
                    let ring = ctx.ring.as_ref().expect("ring");
                    capture(&dev, || {
                        let pos = ring.rope_positions(n)?;
                        let (cos, sin) = body.device_rope.cos_sin(&pos, body.rope_dtype())?;
                        body.append_ring_device_ops(layers, ring, &taps_stage, &cos, &sin)
                    })
                };
                drop(_htod);
                let graph = match recorded {
                    Ok((rec, ())) => {
                        let census = rec.census();
                        if let Some(reason) = census.refusal() {
                            drop(rec);
                            drain_cuda_err(&dev);
                            ctx.graphs.borrow_mut().clear_with(reason);
                            return body.append(layers, ctx, taps);
                        }
                        match rec.instantiate() {
                            Ok(g) => g,
                            Err(Abandoned(reason)) => {
                                drain_cuda_err(&dev);
                                ctx.graphs.borrow_mut().clear_with(reason);
                                return body.append(layers, ctx, taps);
                            }
                        }
                    }
                    Err(Abandoned(reason)) => {
                        drain_cuda_err(&dev);
                        ctx.graphs.borrow_mut().clear_with(reason);
                        return body.append(layers, ctx, taps);
                    }
                };
                clear_ring_rows(ctx.ring.as_ref().expect("ring"), pre_appended, &eager_rows)?;
                if graph.launch().is_err() {
                    drop(graph);
                    restore_ring_rows(ctx.ring.as_ref().expect("ring"), pre_appended, &eager_rows)?;
                    let ring = ctx.ring.as_mut().expect("ring");
                    ring.appended = pre_appended + n;
                    ctx.next = pre_next + n as i32;
                    ring.invalidate_snapshot();
                    ctx.graphs.borrow_mut().clear_with(REASON_LAUNCH_FAILED);
                    return Ok(());
                }
                let replayed_rows = {
                    let ring = ctx.ring.as_ref().expect("ring");
                    read_ring_rows(ring, pre_appended, n)?
                };
                match slices_bit_identical(&replayed_rows, &eager_rows) {
                    Ok(true) => {
                        let ring = ctx.ring.as_mut().expect("ring");
                        ring.appended = pre_appended + n;
                        ctx.next = pre_next + n as i32;
                        ring.invalidate_snapshot();
                        let mut gstate = ctx.graphs.borrow_mut();
                        gstate.captured += 1;
                        gstate.append_shapes.insert(
                            n,
                            AppendEntry::Graph {
                                graph,
                                taps_stage,
                                replays: 0,
                            },
                        );
                        Ok(())
                    }
                    Ok(false) => {
                        drop(graph);
                        restore_ring_rows(
                            ctx.ring.as_ref().expect("ring"),
                            pre_appended,
                            &eager_rows,
                        )?;
                        let ring = ctx.ring.as_mut().expect("ring");
                        ring.appended = pre_appended + n;
                        ctx.next = pre_next + n as i32;
                        ring.invalidate_snapshot();
                        ctx.graphs.borrow_mut().clear_with(REASON_REPLAY_MISMATCH);
                        Ok(())
                    }
                    Err(_) => {
                        drop(graph);
                        restore_ring_rows(
                            ctx.ring.as_ref().expect("ring"),
                            pre_appended,
                            &eager_rows,
                        )?;
                        let ring = ctx.ring.as_mut().expect("ring");
                        ring.appended = pre_appended + n;
                        ctx.next = pre_next + n as i32;
                        ring.invalidate_snapshot();
                        ctx.graphs.borrow_mut().clear_with(REASON_SELF_CHECK_FAILED);
                        Ok(())
                    }
                }
            }
            2 => {
                let pre_next = ctx.next;
                let pre_appended = ctx.ring.as_ref().expect("ring").appended;
                body.append(layers, ctx, taps)?;
                let eager_rows = {
                    let ring = ctx.ring.as_ref().expect("ring");
                    read_ring_rows(ring, pre_appended, n)?
                };
                ctx.next = pre_next;
                if let Some(ring) = ctx.ring.as_mut() {
                    ring.appended = pre_appended;
                    ring.invalidate_snapshot();
                    ring.stage_state(pre_appended, &body.device)?;
                    ring.stage_rope(pre_next, n, &body.device)?;
                    clear_ring_rows(ring, pre_appended, &eager_rows)?;
                }
                let ok = {
                    let mut gstate = ctx.graphs.borrow_mut();
                    let Some(AppendEntry::Graph {
                        graph,
                        taps_stage,
                        replays,
                    }) = gstate.append_shapes.get_mut(&n)
                    else {
                        return Ok(());
                    };
                    let staged = taps
                        .to_dtype(body.dtype)
                        .and_then(|c| taps_stage.slice_set(&c.contiguous()?, 0, 0));
                    if staged.is_err() {
                        Err(REASON_STAGING_FAILED)
                    } else if graph.launch().is_err() {
                        Err(REASON_LAUNCH_FAILED)
                    } else {
                        *replays = 1;
                        gstate.replayed += 1;
                        Ok(())
                    }
                };
                if let Err(reason) = ok {
                    restore_ring_rows(ctx.ring.as_ref().expect("ring"), pre_appended, &eager_rows)?;
                    let ring = ctx.ring.as_mut().expect("ring");
                    ring.appended = pre_appended + n;
                    ctx.next = pre_next + n as i32;
                    ring.invalidate_snapshot();
                    ctx.graphs.borrow_mut().clear_with(reason);
                    return Ok(());
                }
                let got = {
                    let ring = ctx.ring.as_ref().expect("ring");
                    read_ring_rows(ring, pre_appended, n)?
                };
                if !slices_bit_identical(&got, &eager_rows).unwrap_or(false) {
                    restore_ring_rows(ctx.ring.as_ref().expect("ring"), pre_appended, &eager_rows)?;
                    ctx.graphs.borrow_mut().clear_with(REASON_REPLAY_MISMATCH);
                }
                let ring = ctx.ring.as_mut().expect("ring");
                ring.appended = pre_appended + n;
                ctx.next = pre_next + n as i32;
                ring.invalidate_snapshot();
                Ok(())
            }
            _ => {
                let pre_next = ctx.next;
                let pre_appended = ctx.ring.as_ref().expect("ring").appended;
                let ring = ctx.ring.as_mut().expect("ring");
                ring.stage_state(pre_appended, &body.device)?;
                ring.stage_rope(pre_next, n, &body.device)?;
                let launch_ok: Option<bool> = {
                    let mut gstate = ctx.graphs.borrow_mut();
                    if let Some(AppendEntry::Graph {
                        graph,
                        taps_stage,
                        replays,
                    }) = gstate.append_shapes.get_mut(&n)
                    {
                        let taps_cast = taps.to_dtype(body.dtype)?.contiguous()?;
                        taps_stage.slice_set(&taps_cast, 0, 0)?;
                        let ok = graph.launch().is_ok();
                        if ok {
                            *replays = replays.wrapping_add(1);
                            gstate.replayed += 1;
                        }
                        Some(ok)
                    } else {
                        None
                    }
                };
                match launch_ok {
                    None => return body.append(layers, ctx, taps),
                    Some(false) => {
                        ctx.graphs.borrow_mut().clear_with(REASON_LAUNCH_FAILED);
                        return body.append(layers, ctx, taps);
                    }
                    Some(true) => {}
                }
                let ring = ctx.ring.as_mut().expect("ring");
                ring.appended = pre_appended + n;
                ctx.next = pre_next + n as i32;
                ring.invalidate_snapshot();
                Ok(())
            }
        }
    }

    pub(super) fn block_step(
        dflash: &DFlash2Draft,
        ctx: &BlockDraftContext,
        embeds: &Tensor,
    ) -> Result<Tensor> {
        let body = &dflash.body;
        let t = embeds.dim(1)?;
        if !(2..=MAX_DEVICE_STEP_TOKENS).contains(&t)
            || ctx.ring.is_none()
            || stream_capture_refusal(&body.device).is_some()
            || ctx.graphs.borrow().refused.is_some()
        {
            return dflash.block_eager(ctx, embeds);
        }
        let Device::Cuda(dev) = &body.device else {
            return dflash.block_eager(ctx, embeds);
        };
        let dev = dev.clone();
        let mode = {
            let state = ctx.graphs.borrow();
            match state.block_shapes.get(&t) {
                None => 0u8,
                Some(BlockEntry::Warmed) => 1u8,
                Some(BlockEntry::Graph { replays: 0, .. }) => 2u8,
                Some(BlockEntry::Graph { .. }) => 3u8,
            }
        };
        match mode {
            0 => {
                if let Some(ring) = ctx.ring.as_ref() {
                    ring.stage_state(ring.appended, &body.device)?;
                    ring.stage_rope(ctx.next, t, &body.device)?;
                }
                let _htod = dev.enable_cuda_graph_htod_cache();
                let out = dflash.block_eager(ctx, embeds)?;
                ctx.graphs
                    .borrow_mut()
                    .block_shapes
                    .insert(t, BlockEntry::Warmed);
                Ok(out)
            }
            1 => {
                let ring = ctx.ring.as_ref().expect("ring");
                ring.stage_state(ring.appended, &body.device)?;
                ring.stage_rope(ctx.next, t, &body.device)?;
                let _htod = dev.enable_cuda_graph_htod_cache();
                let eager_out = dflash.block_eager(ctx, embeds)?;
                let embeds_stage =
                    Tensor::zeros((1, t, body.cfg.hidden_size), body.dtype, &body.device)?;
                let out_stage =
                    Tensor::zeros((t - 1, body.cfg.hidden_size), body.dtype, &body.device)?;
                embeds_stage.slice_set(&embeds.to_dtype(body.dtype)?.contiguous()?, 0, 0)?;
                let recorded = capture(&dev, || {
                    let pos = ring.rope_positions(t)?;
                    let (cos, sin) = body.device_rope.cos_sin(&pos, body.rope_dtype())?;
                    let out = dflash.block_ring_core(ring, &embeds_stage, &cos, &sin)?;
                    out_stage.slice_set(&out.contiguous()?, 0, 0)?;
                    Ok(())
                });
                drop(_htod);
                let graph = match recorded {
                    Ok((rec, ())) => {
                        let census = rec.census();
                        if let Some(reason) = census.refusal() {
                            drop(rec);
                            drain_cuda_err(&dev);
                            ctx.graphs.borrow_mut().clear_with(reason);
                            return Ok(eager_out);
                        }
                        match rec.instantiate() {
                            Ok(g) => g,
                            Err(Abandoned(reason)) => {
                                drain_cuda_err(&dev);
                                ctx.graphs.borrow_mut().clear_with(reason);
                                return Ok(eager_out);
                            }
                        }
                    }
                    Err(Abandoned(reason)) => {
                        drain_cuda_err(&dev);
                        ctx.graphs.borrow_mut().clear_with(reason);
                        return Ok(eager_out);
                    }
                };
                if graph.launch().is_err() {
                    drop(graph);
                    ctx.graphs.borrow_mut().clear_with(REASON_LAUNCH_FAILED);
                    return Ok(eager_out);
                }
                match bit_identical(&out_stage, &eager_out) {
                    Ok(true) => {
                        let mut gstate = ctx.graphs.borrow_mut();
                        gstate.captured += 1;
                        gstate.block_shapes.insert(
                            t,
                            BlockEntry::Graph {
                                graph,
                                embeds_stage,
                                out_stage,
                                replays: 0,
                            },
                        );
                        Ok(eager_out)
                    }
                    Ok(false) => {
                        drop(graph);
                        ctx.graphs.borrow_mut().clear_with(REASON_REPLAY_MISMATCH);
                        Ok(eager_out)
                    }
                    Err(_) => {
                        drop(graph);
                        ctx.graphs.borrow_mut().clear_with(REASON_SELF_CHECK_FAILED);
                        Ok(eager_out)
                    }
                }
            }
            2 => {
                let eager_out = dflash.block_eager(ctx, embeds)?;
                let ring = ctx.ring.as_ref().expect("ring");
                ring.stage_state(ring.appended, &body.device)?;
                ring.stage_rope(ctx.next, t, &body.device)?;
                let ok = {
                    let mut gstate = ctx.graphs.borrow_mut();
                    let Some(BlockEntry::Graph {
                        graph,
                        embeds_stage,
                        out_stage,
                        replays,
                    }) = gstate.block_shapes.get_mut(&t)
                    else {
                        return Ok(eager_out);
                    };
                    let staged = embeds
                        .to_dtype(body.dtype)
                        .and_then(|c| embeds_stage.slice_set(&c.contiguous()?, 0, 0));
                    if staged.is_err() {
                        Err(REASON_STAGING_FAILED)
                    } else if graph.launch().is_err() {
                        Err(REASON_LAUNCH_FAILED)
                    } else if !bit_identical(out_stage, &eager_out).unwrap_or(false) {
                        Err(REASON_REPLAY_MISMATCH)
                    } else {
                        *replays = 1;
                        gstate.replayed += 1;
                        Ok(())
                    }
                };
                if let Err(reason) = ok {
                    ctx.graphs.borrow_mut().clear_with(reason);
                }
                Ok(eager_out)
            }
            _ => {
                let ring = ctx.ring.as_ref().expect("ring");
                ring.stage_state(ring.appended, &body.device)?;
                ring.stage_rope(ctx.next, t, &body.device)?;
                let out = {
                    let mut gstate = ctx.graphs.borrow_mut();
                    let Some(BlockEntry::Graph {
                        graph,
                        embeds_stage,
                        out_stage,
                        replays,
                    }) = gstate.block_shapes.get_mut(&t)
                    else {
                        drop(gstate);
                        return dflash.block_eager(ctx, embeds);
                    };
                    let staged = embeds
                        .to_dtype(body.dtype)
                        .and_then(|c| embeds_stage.slice_set(&c.contiguous()?, 0, 0));
                    if staged.is_err() {
                        Err(REASON_STAGING_FAILED)
                    } else if graph.launch().is_err() {
                        Err(REASON_LAUNCH_FAILED)
                    } else {
                        match out_stage.copy() {
                            Ok(copy) => {
                                *replays = replays.wrapping_add(1);
                                gstate.replayed += 1;
                                Ok(copy)
                            }
                            Err(_) => Err(REASON_STAGING_FAILED),
                        }
                    }
                };
                match out {
                    Ok(copy) => Ok(copy),
                    Err(reason) => {
                        ctx.graphs.borrow_mut().clear_with(reason);
                        dflash.block_eager(ctx, embeds)
                    }
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests;
