//! `SupraDiT` on Candle — the same faithful port of the frozen upstream `inference.py` model classes
//! as `mlx-gen-supra2::dit`, op for op.
//!
//! Patchify → `x_embed` + learned `pos_embed`; sinusoidal timestep features (host-side, shared with
//! MLX through [`gen_core_checkpoint::supra2::timestep_features`]) → `t_embed` MLP; `ctx_proj` of the Flan-T5
//! context; `depth` × [AdaLN-Zero self-attention, **unmodulated** cross-attention masked by the text
//! attention mask, AdaLN-Zero MLP]; AdaLN final layer; unpatchify. Runs in f32 (the checkpoint's
//! dtype and upstream's CPU/MPS execution dtype). Weight keys are upstream's `state_dict` names
//! verbatim.
//!
//! [`gen_core_checkpoint::supra2::timestep_features`]: gen_core_checkpoint::supra2::timestep_features

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Device, Tensor, D};
use candle_gen::candle_nn::{ops::softmax_last_dim, Linear, Module};
use candle_gen::{CandleError as Error, Result};
use gen_core_checkpoint::supra2::{timestep_features, Supra2Config};

const LN_EPS: f64 = 1e-6;

fn lin(w: &candle_gen::Weights, prefix: &str, shape: [usize; 2]) -> Result<Linear> {
    let layer = w.linear(prefix, true)?;
    let dims = layer.weight_dims()?;
    if dims != (shape[0], shape[1]) || layer.bias().is_none_or(|b| b.dims() != [shape[0]]) {
        return Err(Error::Msg(format!(
            "supra2: `{prefix}` has shape {dims:?}, expected {shape:?}"
        )));
    }
    Ok(layer)
}

/// `norm(x) * (1 + scale[:, None]) + shift[:, None]` — [`norm`]'s composable LayerNorm in `x`'s own
/// dtype, then the modulation — as the shared fused AdaLN over that exact chain (SW-6129): one
/// launch on CUDA, the chain itself elsewhere. `shift` / `scale` are `[B, D]` rows.
fn norm_modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
    let spec = candle_gen::modulate::AdaLnChain::layer(LN_EPS).native();
    Ok(candle_gen::modulate::adaln_chain(
        x,
        &spec,
        &scale.unsqueeze(1)?,
        &shift.unsqueeze(1)?,
    )?)
}

/// `F.layer_norm(x, (D,), eps=1e-6)` without affine parameters (`elementwise_affine=False`).
fn norm(x: &Tensor) -> Result<Tensor> {
    let mean = x.mean_keepdim(D::Minus1)?;
    let centered = x.broadcast_sub(&mean)?;
    let var = centered.sqr()?.mean_keepdim(D::Minus1)?;
    Ok(centered.broadcast_div(&(var + LN_EPS)?.sqrt()?)?)
}

/// `[B, N, H·D]` → `[B, H, N, D]` (contiguous).
fn heads(x: &Tensor, h: usize) -> Result<Tensor> {
    let (b, n, c) = x.dims3()?;
    Ok(x.reshape((b, n, h, c / h))?.transpose(1, 2)?.contiguous()?)
}

/// `[B, H, N, D]` → `[B, N, H·D]`.
fn merge(x: &Tensor) -> Result<Tensor> {
    let (b, h, n, d) = x.dims4()?;
    Ok(x.transpose(1, 2)?.reshape((b, n, h * d))?)
}

/// `F.scaled_dot_product_attention` in f32: `softmax(q kᵀ / √d + mask) v`. `mask` is additive
/// `[B, 1, 1, M]` (`0` = attend, `-inf` = masked), broadcast over heads and queries.
fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
    let d = q.dim(D::Minus1)?;
    let scale = 1.0 / (d as f64).sqrt();
    Ok(
        candle_gen::candle_layers::attention::AttentionOp::attend_bhsd_budgeted(
            q,
            k,
            v,
            scale,
            mask,
            softmax_last_dim,
            candle_gen::ATTN_SCORES_BUDGET,
        )?,
    )
}

struct Block {
    qkv: Linear,
    self_proj: Linear,
    q: Linear,
    kv: Linear,
    cross_proj: Linear,
    mlp0: Linear,
    mlp2: Linear,
    adaln: Linear,
    heads: usize,
}

impl Block {
    fn from_weights(w: &candle_gen::Weights, i: usize, c: &Supra2Config) -> Result<Self> {
        let d = c.d_model;
        let p = |s: &str| format!("blocks.{i}.{s}");
        Ok(Self {
            qkv: lin(w, &p("self_attn.qkv"), [3 * d, d])?,
            self_proj: lin(w, &p("self_attn.proj"), [d, d])?,
            q: lin(w, &p("cross_attn.q"), [d, d])?,
            kv: lin(w, &p("cross_attn.kv"), [2 * d, d])?,
            cross_proj: lin(w, &p("cross_attn.proj"), [d, d])?,
            mlp0: lin(w, &p("mlp.0"), [c.mlp_hidden, d])?,
            mlp2: lin(w, &p("mlp.2"), [d, c.mlp_hidden])?,
            adaln: lin(w, &p("adaln.1"), [6 * d, d])?,
            heads: c.num_heads,
        })
    }

    /// `x`: `[B, N, D]`; `c`: `[B, D]` conditioning; `ctx`: `[B, M, D]` projected context;
    /// `mask`: additive `[B, 1, 1, M]`.
    fn forward(&self, x: &Tensor, c: &Tensor, ctx: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let m = self.adaln.forward(&c.silu()?)?.chunk(6, 1)?;
        let (shift_sa, scale_sa, gate_sa, shift_mlp, scale_mlp, gate_mlp) =
            (&m[0], &m[1], &m[2], &m[3], &m[4], &m[5]);
        let h = self.heads;

        // Self-attention (no mask), AdaLN-Zero gated.
        let y = norm_modulate(x, shift_sa, scale_sa)?;
        let qkv = self.qkv.forward(&y)?;
        let (b, n, c3) = qkv.dims3()?;
        // qkv.view(B, N, 3, H, Dh).permute(2, 0, 3, 1, 4)
        let qkv = qkv
            .reshape((b, n, 3, h, c3 / (3 * h)))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        let attn = merge(&sdpa(&qkv.get(0)?, &qkv.get(1)?, &qkv.get(2)?, None)?)?;
        let x = (x + gate_sa
            .unsqueeze(1)?
            .broadcast_mul(&self.self_proj.forward(&attn)?)?)?;

        // Cross-attention on the text context: plain LayerNorm, no modulation, no gate.
        let q = heads(&self.q.forward(&norm(&x)?)?, h)?;
        let kv = self.kv.forward(ctx)?;
        let (kb, km, kc) = kv.dims3()?;
        let kv = kv
            .reshape((kb, km, 2, h, kc / (2 * h)))?
            .permute((2, 0, 3, 1, 4))?
            .contiguous()?;
        let cross = merge(&sdpa(&q, &kv.get(0)?, &kv.get(1)?, Some(mask))?)?;
        let x = (x + self.cross_proj.forward(&cross)?)?;

        // MLP (GELU tanh approximation), AdaLN-Zero gated.
        let y = norm_modulate(&x, shift_mlp, scale_mlp)?;
        let y = self.mlp2.forward(&self.mlp0.forward(&y)?.gelu()?)?;
        Ok((&x + gate_mlp.unsqueeze(1)?.broadcast_mul(&y)?)?)
    }
}

/// The Supra2 denoiser.
pub struct SupraDit {
    config: Supra2Config,
    device: Device,
    x_embed: Linear,
    pos_embed: Tensor,
    t_mlp0: Linear,
    t_mlp2: Linear,
    ctx_proj: Linear,
    blocks: Vec<Block>,
    final_linear: Linear,
    final_adaln: Linear,
}

impl SupraDit {
    /// Build from upstream-keyed f32 tensors (already on the target device); every key and shape of
    /// [`Supra2Config::expected_tensors`] is required and no other key may be present.
    pub fn from_tensors(w: &HashMap<String, Tensor>, config: &Supra2Config) -> Result<Self> {
        if let Some((name, t)) = w.iter().find(|(_, t)| t.dtype() != DType::F32) {
            return Err(Error::Msg(format!(
                "supra2: denoiser tensor `{name}` is {:?}, expected F32",
                t.dtype()
            )));
        }
        Self::from_weights(&candle_gen::Weights::from_map(w.clone()), config)
    }
    fn from_weights(w: &candle_gen::Weights, config: &Supra2Config) -> Result<Self> {
        let expected = config.expected_tensors();
        let mut unexpected: Vec<&str> = w
            .keys()
            .map(String::as_str)
            .filter(|k| !w.is_checkpoint_companion(k) && !expected.iter().any(|(n, _)| n == k))
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            return Err(Error::Msg(format!(
                "supra2: unexpected denoiser tensors {unexpected:?}"
            )));
        }
        let d = config.d_model;
        let pos_embed = w.require("pos_embed")?;
        if pos_embed.dims() != [1, config.num_tokens(), d] {
            return Err(Error::Msg(format!(
                "supra2: pos_embed shape {:?} does not match the geometry",
                pos_embed.dims()
            )));
        }
        let device = pos_embed.device().clone();
        Ok(Self {
            config: *config,
            device,
            x_embed: lin(w, "x_embed", [d, config.patch_dim()])?,
            pos_embed,
            t_mlp0: lin(w, "t_embed.mlp.0", [d, config.freq_dim])?,
            t_mlp2: lin(w, "t_embed.mlp.2", [d, d])?,
            ctx_proj: lin(w, "ctx_proj", [d, config.ctx_dim])?,
            blocks: (0..config.depth)
                .map(|i| Block::from_weights(w, i, config))
                .collect::<Result<_>>()?,
            final_linear: lin(w, "final.linear", [config.patch_dim(), d])?,
            final_adaln: lin(w, "final.adaln.1", [2 * d, d])?,
        })
    }

    /// Load the converted bundle's `denoiser.safetensors` onto `device`, verifying the inventory.
    pub fn load(path: &std::path::Path, config: &Supra2Config, device: &Device) -> Result<Self> {
        let headers = candle_gen::gen_core::safetensors_path_tensor_headers(path)?;
        let source = candle_gen::gen_core::WeightsSource::File(path.to_path_buf());
        let (_receipt, w) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &crate::weight_plan::denoiser_load_plan(),
            "denoiser",
            &source,
            None,
            None,
            &candle_gen::gen_core::CancelFlag::new(),
            &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
            |_compiled| candle_gen::Weights::from_file(path, device, DType::F32),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |v, receipt| Ok((receipt, v)),
        )?;
        for h in headers {
            let is_encoded = w.source_format_id(&h.name).is_some();
            if !w.is_checkpoint_companion(&h.name)
                && !is_encoded
                && h.dtype != candle_gen::gen_core::weightsmeta::Dtype::F32
            {
                return Err(Error::Msg(format!(
                    "supra2: denoiser tensor `{}` is {:?}, expected F32",
                    h.name, h.dtype
                )));
            }
        }
        Self::from_weights(&w, config)
    }

    pub fn config(&self) -> &Supra2Config {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Host sinusoidal features for a batch of timesteps → `[B, freq_dim]` on the model's device.
    pub fn timestep_features(&self, t: &[f32]) -> Result<Tensor> {
        let f = self.config.freq_dim;
        let host: Vec<f32> = t.iter().flat_map(|&t| timestep_features(t, f)).collect();
        Ok(Tensor::from_vec(host, (t.len(), f), &self.device)?)
    }

    /// Additive cross-attention mask `[B, 1, 1, M]` from a `0/1` text mask (`1` = attend, as
    /// upstream's boolean `scaled_dot_product_attention` mask).
    pub fn additive_mask(
        mask01: &[f32],
        batch: usize,
        len: usize,
        device: &Device,
    ) -> Result<Tensor> {
        if mask01.len() != batch * len {
            return Err(Error::Msg(format!(
                "supra2: mask has {} values, expected {batch}×{len}",
                mask01.len()
            )));
        }
        let data: Vec<f32> = mask01
            .iter()
            .map(|&m| if m != 0.0 { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        Ok(Tensor::from_vec(data, (batch, 1, 1, len), device)?)
    }

    /// Velocity `v(z, t | ctx)`: `z` NCHW `[B, C, S, S]` f32, `t_features` `[B, freq_dim]`,
    /// `ctx` `[B, M, ctx_dim]`, `mask` additive `[B, 1, 1, M]` → `[B, C, S, S]`.
    pub fn forward(
        &self,
        z: &Tensor,
        t_features: &Tensor,
        ctx: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let c = &self.config;
        let (b, ch, hh, ww) = z.dims4()?;
        let p = c.patch;
        let (h, w) = (hh / p, ww / p);
        // z.view(B, C, h, P, w, P).permute(0, 2, 4, 1, 3, 5).reshape(B, h*w, C*P*P)
        let x = z
            .reshape((b, ch, h, p, w, p))?
            .permute((0, 2, 4, 1, 3, 5))?
            .contiguous()?
            .reshape((b, h * w, ch * p * p))?;
        let x = self.x_embed.forward(&x)?.broadcast_add(&self.pos_embed)?;
        let cond = self
            .t_mlp2
            .forward(&self.t_mlp0.forward(t_features)?.silu()?)?;
        let ctx = self.ctx_proj.forward(ctx)?;
        let mut x = x;
        for block in &self.blocks {
            x = block.forward(&x, &cond, &ctx, mask)?;
        }
        let m = self.final_adaln.forward(&cond.silu()?)?.chunk(2, 1)?;
        let x = self
            .final_linear
            .forward(&norm_modulate(&x, &m[0], &m[1])?)?;
        // x.view(B, h, w, C, P, P).permute(0, 3, 1, 4, 2, 5).reshape(B, C, H, W)
        Ok(x.reshape((b, h, w, ch, p, p))?
            .permute((0, 3, 1, 4, 2, 5))?
            .contiguous()?
            .reshape((b, ch, hh, ww))?)
    }
}

/// SW-6129: the Supra2 AdaLN sites are the shared fused AdaLN over the exact former chain.
#[cfg(test)]
mod supra_adaln_route_tests {
    use super::*;

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp + bias
            })
            .collect();
        Tensor::from_vec(v, dims, dev).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The pre-SW-6129 site, verbatim: `modulate(&norm(x)?, shift, scale)` with the
    /// `scale[:, None]` / `shift[:, None]` rows.
    fn former(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Tensor {
        norm(x)
            .unwrap()
            .broadcast_mul(&(scale.unsqueeze(1).unwrap() + 1.0).unwrap())
            .unwrap()
            .broadcast_add(&shift.unsqueeze(1).unwrap())
            .unwrap()
    }

    /// `x` `[2, 256, d]` and `[2, d]` rows chunked out of the `[2, 6·d]` adaLN projection.
    fn operands(d: usize, dt: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let x = values(&[2, 256, d], 1, 3.0, 0.2, dev).to_dtype(dt).unwrap();
        let m = values(&[2, 6 * d], 2, 0.5, 0.0, dev)
            .to_dtype(dt)
            .unwrap()
            .chunk(6, 1)
            .unwrap();
        (x, m[0].clone(), m[1].clone())
    }

    #[test]
    fn supra_adaln_matches_the_former_chain() {
        for d in [384usize, 1152] {
            for dt in [DType::F32, DType::BF16, DType::F16] {
                let (x, shift, scale) = operands(d, dt, &Device::Cpu);
                let got = norm_modulate(&x, &shift, &scale).unwrap();
                assert_eq!(
                    bits(&got),
                    bits(&former(&x, &shift, &scale)),
                    "d={d} {dt:?}"
                );
            }
        }
    }

    /// CUDA: the f32 DiT (and a bf16 stream, the native-bf16 chain) take the fused kernel,
    /// bit-identical to the switch-off reference.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 2;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        let (x32, sh32, sc32) = operands(1152, DType::F32, &dev);
        let (xb, shb, scb) = operands(1152, DType::BF16, &dev);
        let run = || {
            let a = norm_modulate(&x32, &sh32, &sc32).unwrap();
            let b = norm_modulate(&xb, &shb, &scb).unwrap();
            Tensor::cat(&[a, b.to_dtype(DType::F32).unwrap()], 0).unwrap()
        };
        let start = ADALN_PATH.thread_counts();
        let fused = run();
        let on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (CALLS, 0), "{on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let reference = run();
        let off = ADALN_PATH.thread_counts().since(&start);
        ADALN_PATH.set_enabled(Some(true));
        assert_eq!(off.reference_for("disabled"), CALLS, "{off}");
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "supra2 adaln (f32 + native bf16, d 1152): {mismatches} of {} differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0);
    }
}
