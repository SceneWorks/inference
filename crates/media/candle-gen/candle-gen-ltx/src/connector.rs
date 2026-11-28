//! `Embeddings1DConnector` — the LTX-2.3 video text-feature connector. Port of mlx-gen-ltx
//! `connector.rs`. An 8-layer pre-norm transformer over the Gemma feature-extractor output (dim
//! 4096 = 32×128): per-block unit-weight RMSNorm → **gated** attention (q/k RMSNorm + 1-D split
//! RoPE, per-head `2·sigmoid` gate — zero-init identity) → unit-RMSNorm → tanh-GELU MLP (inner
//! 16384), then a final unit-RMSNorm. **128 learnable registers** replace the left-padding slots.
//! Runs bf16; attention computes in f32. Semantic authority: `ltx_core`'s `Embeddings1DConnector`
//! (sc-21663 — mlx_video's connector drops the gate's `2·` and uses exact GELU; both fixed here).
//!
//! **Known bf16-activation deficiency (sc-21663).** This module keeps bf16 activations (with f32
//! attention), while the mlx twin moved to f32 activations throughout: the connector ends in a
//! per-row RMS-norm over rows spanning a >100x norm range, which converts activation rounding
//! into large relative error on low-norm register rows. Measured on the mlx side against the
//! LTX-2.5 video golden's 6e-2 bar: bf16 activations 6.094e-2 (marginally OVER), f32 activations
//! 9.107e-3. Mirroring f32 activations here is not free: candle matmul does not auto-promote
//! dtypes, so the dense 2.3 connector's weights (~4 GB bf16 across both towers) would need f32
//! residence or per-call casts — a VRAM/perf tradeoff that must be measured on CUDA. That
//! measurement decision rides with the first CUDA run of `tests/connector_parity.rs` /
//! `tests/ltx_2_5_te_connector_inputs.rs` (bars there carry provisional derived values and say
//! what to record).

use candle_gen::candle_core::{DType, Device, Result, Tensor};
use candle_gen::candle_nn::{ops::rms_norm, ops::softmax_last_dim, VarBuilder};

use crate::config::ConnectorConfig;
use crate::quant::{qlinear, QLinear};
use crate::rope::{apply_split_rope, precompute_connector_freqs};

const EPS: f32 = 1e-6;

/// Packed-detecting biased Linear (sc-9417): loads the MLX-packed triple when a `{key}.scales` sibling
/// is present, else the dense bf16 weight [+ bias] unchanged. The connector is **dense** in the hosted
/// `SceneWorks/ltx-2.3-mlx` tier (0 `.scales`), so this future-proofs the surface; the dense arm is
/// byte-identical to the legacy read.
fn linear(vb: &VarBuilder, key: &str) -> Result<QLinear> {
    qlinear(vb, key, true)
}

struct ConnectorBlock {
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate: QLinear,
    ff_in: QLinear,
    ff_out: QLinear,
}

pub struct Connector {
    blocks: Vec<ConnectorBlock>,
    registers: Tensor, // [num_registers, dim]
    ones: Tensor,      // unit RMSNorm weight [dim]
    cfg: ConnectorConfig,
    device: Device,
}

impl Connector {
    /// Build from a VarBuilder rooted at the DiT prefix, under `video_embeddings_connector`.
    pub fn new(vb: VarBuilder, cfg: &ConnectorConfig) -> Result<Self> {
        Self::new_with_prefix(vb, cfg, "video_embeddings_connector")
    }

    /// Build under an explicit sub-prefix (`video_embeddings_connector` /
    /// `audio_embeddings_connector`) so the audio text head can reuse the same connector.
    pub fn new_with_prefix(vb: VarBuilder, cfg: &ConnectorConfig, prefix: &str) -> Result<Self> {
        let device = vb.device().clone();
        let cvb = vb.pp(prefix);
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let b = cvb.pp(format!("transformer_1d_blocks.{i}"));
            let a = b.pp("attn1");
            blocks.push(ConnectorBlock {
                to_q: linear(&a, "to_q")?,
                to_k: linear(&a, "to_k")?,
                to_v: linear(&a, "to_v")?,
                to_out: linear(&a, "to_out.0")?,
                q_norm: a.get_unchecked("q_norm.weight")?.to_dtype(DType::BF16)?,
                k_norm: a.get_unchecked("k_norm.weight")?.to_dtype(DType::BF16)?,
                gate: linear(&a, "to_gate_logits")?,
                // sc-18758: `connector_ff_bias:false` leaves these two bias-free (independent of the
                // DiT's own `ff_bias`) — `qlinear`'s `bias` flag already handles the absent tensor.
                ff_in: qlinear(&b.pp("ff.net.0"), "proj", cfg.ff_bias)?,
                ff_out: qlinear(&b.pp("ff.net"), "2", cfg.ff_bias)?,
            });
        }
        let registers = cvb
            .get_unchecked("learnable_registers")?
            .to_dtype(DType::BF16)?;
        let ones = Tensor::ones(cfg.inner_dim(), DType::BF16, &device)?;
        Ok(Self {
            blocks,
            registers,
            ones,
            cfg: cfg.clone(),
            device,
        })
    }

    /// Replace left-padding with learnable registers (batch 1): the trailing `nv` valid tokens move
    /// to the front; registers tile-fill the tail to length `s`.
    fn replace_with_registers(&self, x: &Tensor, nv: usize) -> Result<Tensor> {
        let (_b, s, dim) = x.dims3()?;
        if nv >= s {
            return Ok(x.clone());
        }
        let num_reg = self.registers.dim(0)?;
        let num_tiles = s / num_reg;
        // tile registers to (s, dim) then (1, s, dim).
        let reg_full = Tensor::cat(&vec![&self.registers; num_tiles], 0)?.reshape((1, s, dim))?;
        let valid = x.narrow(1, s - nv, nv)?; // trailing nv real tokens
        let reg_tail = reg_full.narrow(1, nv, s - nv)?;
        Tensor::cat(&[&valid, &reg_tail], 1)
    }

    fn attn(&self, blk: &ConnectorBlock, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let (h, d) = (self.cfg.num_heads, self.cfg.head_dim);
        let q = rms_norm(&blk.to_q.forward(x)?.contiguous()?, &blk.q_norm, EPS)?;
        let k = rms_norm(&blk.to_k.forward(x)?.contiguous()?, &blk.k_norm, EPS)?;
        let v = blk.to_v.forward(x)?;
        let q = q.reshape((b, s, h, d))?.transpose(1, 2)?;
        let k = k.reshape((b, s, h, d))?.transpose(1, 2)?;
        let v = v.reshape((b, s, h, d))?.transpose(1, 2)?;
        let q = apply_split_rope(&q, cos, sin)?;
        let k = apply_split_rope(&k, cos, sin)?;
        // Attention in f32, no mask (full attention over real tokens + registers).
        let qf = q.to_dtype(DType::F32)?.contiguous()?;
        let kf = k.to_dtype(DType::F32)?.contiguous()?;
        let vf = v.to_dtype(DType::F32)?.contiguous()?;
        let scale = 1.0 / (d as f64).sqrt();
        let out = candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
            &qf,
            &kf,
            &vf,
            scale,
            None,
            softmax_last_dim,
            candle_gen::ATTN_SCORES_BUDGET,
        )?; // (b,h,s,d)
        let out = out
            .transpose(1, 2)?
            .reshape((b, s, h * d))?
            .to_dtype(DType::BF16)?;
        // Per-head gate: out *= 2·sigmoid(gate(x)) — zero-init identity, the same convention the
        // DiT's gated attention uses (`transformer.rs`). ltx_core's `PytorchGatedAttention` is the
        // authority; the `2·` was missing because this port mirrored mlx-gen-ltx's connector,
        // itself pinned against mlx_video's connector, which dropped it (sc-21663).
        let gates = (candle_gen::candle_nn::ops::sigmoid(&blk.gate.forward(x)?)? * 2.0)?
            .reshape((b, s, h, 1))?;
        let out = out
            .reshape((b, s, h, d))?
            .broadcast_mul(&gates)?
            .reshape((b, s, h * d))?;
        blk.to_out.forward(&out)
    }

    fn block(
        &self,
        blk: &ConnectorBlock,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let n = rms_norm(&x.contiguous()?, &self.ones, EPS)?;
        let x = (x + self.attn(blk, &n, cos, sin)?)?;
        let n = rms_norm(&x.contiguous()?, &self.ones, EPS)?;
        // tanh-approximate GELU (candle's `gelu()`), matching ltx_core's `GELUApprox` and the DiT
        // FFN; the erf variant came from mlx_video's connector (sc-21663).
        let ff = blk.ff_out.forward(&blk.ff_in.forward(&n)?.gelu()?)?;
        &x + ff
    }

    /// Run the connector. `x` = `[1, seq, 4096]` feature-extractor output (bf16); `nv` = number of
    /// valid (non-padding) tokens. Returns video embeddings `[1, seq, 4096]`.
    pub fn forward(&self, x: &Tensor, nv: usize) -> Result<Tensor> {
        let mut h = self.replace_with_registers(&x.to_dtype(DType::BF16)?, nv)?;
        let seq = h.dim(1)?;
        let (cos, sin) = precompute_connector_freqs(
            seq,
            self.cfg.inner_dim(),
            self.cfg.rope_theta,
            self.cfg.max_pos,
            self.cfg.num_heads,
            &self.device,
        )?;
        for blk in &self.blocks {
            h = self.block(blk, &h, &cos, &sin)?;
        }
        rms_norm(&h.contiguous()?, &self.ones, EPS)
    }
}
