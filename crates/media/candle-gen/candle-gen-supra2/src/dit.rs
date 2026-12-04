//! Candle backend binding and weight loader for the shared [`gen_model_supra2::SupraDit`]
//! graph (`SGA Pilot A`, `SW-7023`).
//!
//! Preserves exact CUDA BF16/F32 fused AdaLN routing (`AdaLnChain::layer(1e-6).native()`),
//! `AttentionOp::attend_bhsd_budgeted`, and bit-identical F32 LayerNorm / patchify semantics.

use std::collections::HashMap;

use candle_gen::backend::CandleLayerBackend;
use candle_gen::candle_core::{DType as CandleDType, Device, Tensor};
use candle_gen::candle_layers::adapt::AdaptLinear;
use candle_gen::{CandleError as Error, Result};
use gen_core_checkpoint::supra2::Supra2Config;
use gen_model_supra2::SupraDit as GenericSupraDit;

fn lin(w: &candle_gen::Weights, prefix: &str, shape: [usize; 2]) -> Result<AdaptLinear> {
    let layer = w.linear(prefix, true)?;
    let dims = layer.weight_dims()?;
    if dims != (shape[0], shape[1]) || layer.bias().is_none_or(|b| b.dims() != [shape[0]]) {
        return Err(Error::Msg(format!(
            "supra2: `{prefix}` has shape {dims:?}, expected {shape:?}"
        )));
    }
    Ok(AdaptLinear::from_dense(layer, shape[1], shape[0]))
}

/// The Supra2 denoiser backed by [`CandleLayerBackend`].
pub struct SupraDit(GenericSupraDit<CandleLayerBackend>);

impl SupraDit {
    /// Build from upstream-keyed f32 tensors (already on the target device); every key and shape of
    /// [`Supra2Config::expected_tensors`] is required and no other key may be present.
    pub fn from_tensors(w: &HashMap<String, Tensor>, config: &Supra2Config) -> Result<Self> {
        if let Some((name, t)) = w.iter().find(|(_, t)| t.dtype() != CandleDType::F32) {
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
        let pos_embed = w.require("pos_embed")?;
        let device = pos_embed.device().clone();
        GenericSupraDit::from_linear_loader(
            CandleLayerBackend,
            *config,
            device,
            pos_embed,
            |prefix, shape| lin(w, prefix, shape),
        )
        .map(Self)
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
            |_compiled| candle_gen::Weights::from_file(path, device, CandleDType::F32),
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
        self.0.config()
    }

    pub fn device(&self) -> &Device {
        self.0.device()
    }

    /// Host sinusoidal features for a batch of timesteps → `[B, freq_dim]` on the model's device.
    pub fn timestep_features(&self, t: &[f32]) -> Result<Tensor> {
        self.0.timestep_features(t)
    }

    /// Additive cross-attention mask `[B, 1, 1, M]` from a `0/1` text mask (`1` = attend, as
    /// upstream's boolean `scaled_dot_product_attention` mask).
    pub fn additive_mask(
        mask01: &[f32],
        batch: usize,
        len: usize,
        device: &Device,
    ) -> Result<Tensor> {
        GenericSupraDit::additive_mask(&CandleLayerBackend, mask01, batch, len, device)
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
        self.0.forward(z, t_features, ctx, mask)
    }

    pub(crate) fn inner(&self) -> &GenericSupraDit<CandleLayerBackend> {
        &self.0
    }
}

/// SW-6129: the Supra2 AdaLN sites are the shared fused AdaLN over the exact former chain.
#[cfg(test)]
mod supra_adaln_route_tests {
    use super::*;
    use gen_backend::{LayerBackend, NormDtype};
    use gen_model_supra2::LN_EPS;

    fn norm(x: &Tensor) -> Result<Tensor> {
        CandleLayerBackend.layer_norm_no_affine(x, LN_EPS, NormDtype::Native)
    }

    fn norm_modulate(x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
        CandleLayerBackend.adaln_layer_no_affine(x, shift, scale, LN_EPS, NormDtype::Native)
    }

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
        t.to_dtype(CandleDType::F32)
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
    fn operands(d: usize, dt: CandleDType, dev: &Device) -> (Tensor, Tensor, Tensor) {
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
            for dt in [CandleDType::F32, CandleDType::BF16, CandleDType::F16] {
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
        let (x32, sh32, sc32) = operands(1152, CandleDType::F32, &dev);
        let (xb, shb, scb) = operands(1152, CandleDType::BF16, &dev);
        let run = || {
            let a = norm_modulate(&x32, &sh32, &sc32).unwrap();
            let b = norm_modulate(&xb, &shb, &scb).unwrap();
            Tensor::cat(&[a, b.to_dtype(CandleDType::F32).unwrap()], 0).unwrap()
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
