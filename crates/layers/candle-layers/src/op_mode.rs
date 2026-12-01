//! Thread-scoped [`OpMode`] execution switch for Candle Layer Kit II primitives
//! (`SW-6988` / `ENG-8-3` / `WGT-4`).
//!
//! Mirroring `mlx_layers::op_mode` (`BACK-4`), this module maintains a panic-safe RAII
//! thread-local [`OpMode`] stack defaulting to [`OpMode::Fused`]. When [`OpMode::Composable`] is
//! active — or when an operand is already on Candle's autograd tape (`Tensor::track_op()`) —
//! shared norms, adaLN, MLPs, RoPE, QKV prologues, and [`crate::attention::AttentionOp`] bypass
//! fused no-backward custom ops and execute differentiable composable tensor ops instead.

use std::cell::Cell;
use std::marker::PhantomData;

use candle_core::Tensor;
pub use gen_core::op_mode::OpMode;

thread_local! {
    static OP_MODE: Cell<OpMode> = const { Cell::new(OpMode::Fused) };
}

/// Return this thread's active [`OpMode`] (defaults to [`OpMode::Fused`]).
#[inline]
pub fn current_op_mode() -> OpMode {
    OP_MODE.get()
}

/// Return `true` when this thread's active mode is [`OpMode::Composable`].
#[inline]
pub fn is_composable_mode() -> bool {
    current_op_mode().is_composable()
}

/// Panic-safe RAII guard that sets this thread's [`OpMode`] for its lifetime and restores the
/// previous mode on drop.
#[must_use = "dropping the OpModeGuard restores the prior OpMode"]
pub struct OpModeGuard {
    prev: OpMode,
    mode: OpMode,
    // Thread-local restoration is only valid on the thread that entered the scope.
    _not_send: PhantomData<*const ()>,
}

impl OpModeGuard {
    /// Enter `mode` on the current thread, returning a guard that restores the prior mode on drop.
    #[inline]
    pub fn enter(mode: OpMode) -> Self {
        let prev = OP_MODE.replace(mode);
        Self {
            prev,
            mode,
            _not_send: PhantomData,
        }
    }

    /// The mode activated by this guard.
    #[inline]
    pub fn mode(&self) -> OpMode {
        self.mode
    }

    /// The mode that was active before entering this guard (restored on drop).
    #[inline]
    pub fn previous(&self) -> OpMode {
        self.prev
    }
}

impl Drop for OpModeGuard {
    #[inline]
    fn drop(&mut self) {
        OP_MODE.set(self.prev);
    }
}

/// Execute `f` on the current thread with [`current_op_mode`] set to `mode`, restoring the prior
/// mode even if `f` unwinds.
#[inline]
pub fn with_op_mode<T>(mode: OpMode, f: impl FnOnce() -> T) -> T {
    let _guard = OpModeGuard::enter(mode);
    f()
}

/// Return `true` when an op taking `t` should execute its differentiable composable realization:
/// either [`OpMode::Composable`] is active on this thread or `t` is tracked on Candle's autograd
/// tape (`t.track_op()`).
#[inline]
pub fn should_use_composable(t: &Tensor) -> bool {
    is_composable_mode() || t.track_op()
}

/// Return `true` when [`OpMode::Composable`] is active on this thread or any operand in `ts` is
/// tracked on Candle's autograd tape.
#[inline]
pub fn any_composable(ts: &[&Tensor]) -> bool {
    is_composable_mode() || ts.iter().any(|t| t.track_op())
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{DType, Device, Var};

    #[test]
    fn default_mode_is_fused_and_guard_nests_and_restores_on_panic() {
        assert_eq!(current_op_mode(), OpMode::Fused);
        assert!(!is_composable_mode());

        {
            let outer = OpModeGuard::enter(OpMode::Composable);
            assert_eq!(outer.mode(), OpMode::Composable);
            assert_eq!(outer.previous(), OpMode::Fused);
            assert_eq!(current_op_mode(), OpMode::Composable);
            assert!(is_composable_mode());

            let inner_val = with_op_mode(OpMode::Fused, || {
                assert_eq!(current_op_mode(), OpMode::Fused);
                assert!(!is_composable_mode());
                with_op_mode(OpMode::Composable, || {
                    assert!(is_composable_mode());
                    42usize
                })
            });
            assert_eq!(inner_val, 42);
            assert!(is_composable_mode());

            let panicked = std::panic::catch_unwind(|| {
                let _inner = OpModeGuard::enter(OpMode::Fused);
                assert!(!is_composable_mode());
                panic!("unwind inside OpModeGuard");
            });
            assert!(panicked.is_err());
            assert_eq!(
                current_op_mode(),
                OpMode::Composable,
                "guard must restore outer mode on unwind"
            );
        }

        assert_eq!(current_op_mode(), OpMode::Fused);
        assert!(!is_composable_mode());
    }

    #[test]
    fn op_mode_is_thread_local() {
        assert_eq!(current_op_mode(), OpMode::Fused);
        with_op_mode(OpMode::Composable, || {
            assert!(is_composable_mode());
            let spawned = std::thread::spawn(current_op_mode).join().unwrap();
            assert_eq!(spawned, OpMode::Fused);
            assert!(is_composable_mode());
        });
        assert_eq!(current_op_mode(), OpMode::Fused);
    }

    #[test]
    fn should_use_composable_checks_mode_and_track_op() -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let plain = Tensor::zeros((2, 4), DType::F32, &dev)?;
        let var = Var::zeros((2, 4), DType::F32, &dev)?;

        assert!(!should_use_composable(&plain));
        assert!(should_use_composable(var.as_tensor()));
        assert!(!any_composable(&[&plain, &plain]));
        assert!(any_composable(&[&plain, var.as_tensor()]));

        with_op_mode(OpMode::Composable, || {
            assert!(should_use_composable(&plain));
            assert!(should_use_composable(var.as_tensor()));
            assert!(any_composable(&[&plain]));
            assert!(any_composable(&[]));
        });
        assert!(!should_use_composable(&plain));
        Ok(())
    }

    fn assert_nonzero_finite_grad(
        label: &str,
        out: &Tensor,
        vars: &[&Var],
    ) -> candle_core::Result<()> {
        let grads = out.to_dtype(DType::F32)?.sqr()?.sum_all()?.backward()?;
        for (idx, var) in vars.iter().enumerate() {
            let g = grads
                .get(var)
                .unwrap_or_else(|| panic!("{label}: missing gradient for var {idx}"))
                .to_dtype(DType::F32)?;
            let sum_abs = g.abs()?.sum_all()?.to_scalar::<f32>()?;
            assert!(
                sum_abs.is_finite() && sum_abs > 0.0,
                "{label}: var {idx} grad sum_abs={sum_abs} must be finite and > 0"
            );
        }
        Ok(())
    }

    fn sample_vec(n: usize, seed: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((i + seed) * 19 % 89) as f32 - 44.0) / 32.0)
            .collect()
    }

    #[test]
    fn composable_mode_differentiates_norms_adaln_and_mlps() -> candle_core::Result<()> {
        use crate::adaln::{
            adaln, adaln_chain, adaln_chain_scale_only, adaln_scale_only, gated, layer_adaln,
            modulate, rms_adaln, scale_shift, AdaLn, AdaLnChain,
        };
        use crate::mlp::{apply_activation, geglu, geglu_exact, swiglu, ActivationKind};
        use crate::norm::{
            group_norm, layer_norm, layer_norm_no_affine, rms_norm, rms_norm_cast_before_weight,
            rms_norm_f32, rms_norm_residual, rms_norm_unscaled, rms_norm_with_dtype, NormDtype,
        };

        let dev = Device::Cpu;
        let x = Var::from_tensor(&Tensor::from_vec(sample_vec(16, 1), (1, 2, 8), &dev)?)?;
        let r = Var::from_tensor(&Tensor::from_vec(sample_vec(16, 2), (1, 2, 8), &dev)?)?;
        let w = Var::from_tensor(&Tensor::from_vec(sample_vec(8, 3), (8,), &dev)?)?;
        let b = Var::from_tensor(&Tensor::from_vec(sample_vec(8, 4), (8,), &dev)?)?;
        let scale = Var::from_tensor(&Tensor::from_vec(sample_vec(8, 5), (1, 1, 8), &dev)?)?;
        let shift = Var::from_tensor(&Tensor::from_vec(sample_vec(8, 6), (1, 1, 8), &dev)?)?;

        with_op_mode(OpMode::Composable, || -> candle_core::Result<()> {
            // Norms
            assert_nonzero_finite_grad(
                "rms_norm",
                &rms_norm(x.as_tensor(), w.as_tensor(), 1e-5)?,
                &[&x, &w],
            )?;
            let (h, rn) = rms_norm_residual(x.as_tensor(), r.as_tensor(), w.as_tensor(), 1e-5)?;
            assert_nonzero_finite_grad("rms_norm_residual", &(h + rn)?, &[&x, &r, &w])?;
            assert_nonzero_finite_grad(
                "rms_norm_unscaled",
                &rms_norm_unscaled(x.as_tensor(), 1e-5)?,
                &[&x],
            )?;
            assert_nonzero_finite_grad(
                "rms_norm_f32",
                &rms_norm_f32(x.as_tensor(), w.as_tensor(), 1e-5)?,
                &[&x, &w],
            )?;
            assert_nonzero_finite_grad(
                "rms_norm_cast_before_weight",
                &rms_norm_cast_before_weight(x.as_tensor(), w.as_tensor(), 1e-5)?,
                &[&x, &w],
            )?;
            for policy in [
                NormDtype::Native,
                NormDtype::PromoteToF32,
                NormDtype::F32RoundTrip,
                NormDtype::EagerF32,
            ] {
                assert_nonzero_finite_grad(
                    "rms_norm_with_dtype",
                    &rms_norm_with_dtype(x.as_tensor(), w.as_tensor(), 1e-5, policy)?,
                    &[&x, &w],
                )?;
            }
            assert_nonzero_finite_grad(
                "layer_norm",
                &layer_norm(
                    x.as_tensor(),
                    Some(w.as_tensor()),
                    Some(b.as_tensor()),
                    1e-5,
                )?,
                &[&x, &w, &b],
            )?;
            assert_nonzero_finite_grad(
                "layer_norm_no_affine",
                &layer_norm_no_affine(x.as_tensor(), 1e-5)?,
                &[&x],
            )?;
            let xg = Var::from_tensor(&Tensor::from_vec(sample_vec(32, 7), (1, 4, 2, 4), &dev)?)?;
            let gw = Var::from_tensor(&Tensor::from_vec(sample_vec(4, 8), (4,), &dev)?)?;
            let gb = Var::from_tensor(&Tensor::from_vec(sample_vec(4, 9), (4,), &dev)?)?;
            assert_nonzero_finite_grad(
                "group_norm",
                &group_norm(xg.as_tensor(), gw.as_tensor(), gb.as_tensor(), 2, 1e-5)?,
                &[&xg, &gw, &gb],
            )?;

            // AdaLN
            assert_nonzero_finite_grad(
                "modulate",
                &modulate(x.as_tensor(), scale.as_tensor(), shift.as_tensor())?,
                &[&x, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "scale_shift",
                &scale_shift(x.as_tensor(), scale.as_tensor(), shift.as_tensor())?,
                &[&x, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "gated",
                &gated(x.as_tensor(), scale.as_tensor(), r.as_tensor())?,
                &[&x, &scale, &r],
            )?;
            assert_nonzero_finite_grad(
                "adaln_rms",
                &adaln(
                    x.as_tensor(),
                    &AdaLn::rms(1e-5).with_weight(w.as_tensor()),
                    scale.as_tensor(),
                    shift.as_tensor(),
                )?,
                &[&x, &w, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "adaln_layer",
                &adaln(
                    x.as_tensor(),
                    &AdaLn::layer(1e-5)
                        .with_weight(w.as_tensor())
                        .with_bias(b.as_tensor()),
                    scale.as_tensor(),
                    shift.as_tensor(),
                )?,
                &[&x, &w, &b, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "adaln_scale_only",
                &adaln_scale_only(
                    x.as_tensor(),
                    &AdaLn::rms(1e-5).with_weight(w.as_tensor()),
                    scale.as_tensor(),
                )?,
                &[&x, &w, &scale],
            )?;
            assert_nonzero_finite_grad(
                "rms_adaln",
                &rms_adaln(
                    x.as_tensor(),
                    Some(w.as_tensor()),
                    1e-5,
                    scale.as_tensor(),
                    shift.as_tensor(),
                )?,
                &[&x, &w, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "layer_adaln",
                &layer_adaln(
                    x.as_tensor(),
                    Some(w.as_tensor()),
                    Some(b.as_tensor()),
                    1e-5,
                    scale.as_tensor(),
                    shift.as_tensor(),
                )?,
                &[&x, &w, &b, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "adaln_chain",
                &adaln_chain(
                    x.as_tensor(),
                    &AdaLnChain::layer(1e-5),
                    scale.as_tensor(),
                    shift.as_tensor(),
                )?,
                &[&x, &scale, &shift],
            )?;
            assert_nonzero_finite_grad(
                "adaln_chain_scale_only",
                &adaln_chain_scale_only(
                    x.as_tensor(),
                    &AdaLnChain::rms(1e-5).with_weight(w.as_tensor()),
                    scale.as_tensor(),
                )?,
                &[&x, &w, &scale],
            )?;

            // MLPs & activations (pure stateless math ops)
            for kind in [
                ActivationKind::Silu,
                ActivationKind::GeluTanh,
                ActivationKind::GeluExact,
                ActivationKind::GeluQuick,
            ] {
                assert_nonzero_finite_grad(
                    "apply_activation",
                    &apply_activation(x.as_tensor(), kind)?,
                    &[&x],
                )?;
            }
            assert_nonzero_finite_grad(
                "swiglu",
                &swiglu(x.as_tensor(), r.as_tensor())?,
                &[&x, &r],
            )?;
            assert_nonzero_finite_grad("geglu", &geglu(x.as_tensor(), r.as_tensor())?, &[&x, &r])?;
            assert_nonzero_finite_grad(
                "geglu_exact",
                &geglu_exact(x.as_tensor(), r.as_tensor())?,
                &[&x, &r],
            )?;
            Ok(())
        })
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn composable_mode_differentiates_learned_adaln_and_adapt_linear() -> candle_core::Result<()> {
        use crate::adaln::{AdaLayerNormContinuous, AdaLayerNormSingle, AdaLayerNormZero};
        use crate::adapt::AdaptLinear;

        let dev = Device::Cpu;
        let x = Var::from_tensor(&Tensor::from_vec(sample_vec(16, 1), (1, 2, 8), &dev)?)?;
        let emb = Var::from_tensor(&Tensor::from_vec(sample_vec(8, 10), (1, 8), &dev)?)?;

        with_op_mode(OpMode::Composable, || -> candle_core::Result<()> {
            let w_six = Tensor::from_vec(sample_vec(48 * 8, 11), (48, 8), &dev)?;
            let zero_mod = AdaLayerNormZero::new(
                AdaptLinear::from_dense(candle_nn::Linear::new(w_six, None), 8, 48),
                1e-5,
            );
            let (m_out, g_msa, s_mlp, sc_mlp, g_mlp) =
                zero_mod.forward_six(x.as_tensor(), emb.as_tensor())?;
            let combined = m_out
                .broadcast_add(&g_msa.unsqueeze(1)?)?
                .broadcast_add(&s_mlp.unsqueeze(1)?)?
                .broadcast_add(&sc_mlp.unsqueeze(1)?)?
                .broadcast_add(&g_mlp.unsqueeze(1)?)?;
            assert_nonzero_finite_grad("AdaLayerNormZero", &combined, &[&x, &emb])?;

            let w_two = Tensor::from_vec(sample_vec(16 * 8, 12), (16, 8), &dev)?;
            let cont = AdaLayerNormContinuous::new(
                AdaptLinear::from_dense(candle_nn::Linear::new(w_two.clone(), None), 8, 16),
                1e-5,
            );
            assert_nonzero_finite_grad(
                "AdaLayerNormContinuous",
                &cont.forward(x.as_tensor(), emb.as_tensor())?,
                &[&x, &emb],
            )?;
            let single = AdaLayerNormSingle::new(
                AdaptLinear::from_dense(candle_nn::Linear::new(w_two, None), 8, 16),
                2,
            );
            assert_nonzero_finite_grad(
                "AdaLayerNormSingle",
                &single.forward(emb.as_tensor())?,
                &[&emb],
            )?;

            // AdaptLinear with trainable LoRA + LoKr leaves
            let base_w = Tensor::from_vec(sample_vec(8 * 8, 13), (8, 8), &dev)?;
            let mut lin = AdaptLinear::from_dense(candle_nn::Linear::new(base_w, None), 8, 8);
            let lora_down =
                Var::from_tensor(&Tensor::from_vec(sample_vec(2 * 8, 14), (2, 8), &dev)?)?;
            let lora_up =
                Var::from_tensor(&Tensor::from_vec(sample_vec(8 * 2, 15), (8, 2), &dev)?)?;
            lin.push_trainable_lora(
                lora_down.as_tensor().clone(),
                lora_up.as_tensor().clone(),
                1.0,
            );
            let lokr_w1 =
                Var::from_tensor(&Tensor::from_vec(sample_vec(2 * 2, 16), (2, 2), &dev)?)?;
            let lokr_w2 =
                Var::from_tensor(&Tensor::from_vec(sample_vec(4 * 4, 17), (4, 4), &dev)?)?;
            lin.push_trainable_lokr(
                lokr_w1.as_tensor().clone(),
                lokr_w2.as_tensor().clone(),
                1.0,
            );
            assert_nonzero_finite_grad(
                "AdaptLinear_trainable_lora_lokr",
                &lin.forward(x.as_tensor())?,
                &[&x, &lora_down, &lora_up, &lokr_w1, &lokr_w2],
            )?;
            Ok(())
        })?;
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED op_mode::tests::composable_mode_differentiates_learned_adaln_and_adapt_linear"
        );
        Ok(())
    }

    #[test]
    fn composable_mode_differentiates_rope_qkv_and_attention() -> candle_core::Result<()> {
        use crate::attention::{
            AttentionOp, AttentionPlan, AttnInputs, AttnKernelPreference, AttnMask, AttnPolicy,
        };
        use crate::qkv::{
            self, AttnPrepSpec, QkNormSpec, QkvSource, RopeSpec as QkvRopeSpec, RopeTables,
        };
        use crate::rope::{
            apply_interleaved_rope, apply_rope, apply_rope_in_place, rms_norm_rope,
            rms_norm_rope_in_place, rms_norm_rope_llm, RopeDtype, RopeLayout, RopePairing,
            RopeSpec, RopeStyle, RotationAxes, TextRope,
        };
        use candle_nn::ops::softmax_last_dim;

        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 3usize, 8usize);
        let q = Var::from_tensor(&Tensor::from_vec(
            sample_vec(b * h * s * d, 20),
            (b, h, s, d),
            &dev,
        )?)?;
        let k = Var::from_tensor(&Tensor::from_vec(
            sample_vec(b * h * s * d, 21),
            (b, h, s, d),
            &dev,
        )?)?;
        let v = Var::from_tensor(&Tensor::from_vec(
            sample_vec(b * h * s * d, 22),
            (b, h, s, d),
            &dev,
        )?)?;
        let w = Var::from_tensor(&Tensor::from_vec(sample_vec(d, 23), (d,), &dev)?)?;
        let angles = Tensor::from_vec(sample_vec(s * (d / 2), 24), (s, d / 2), &dev)?;
        let cos = angles.cos()?;
        let sin = angles.sin()?;

        with_op_mode(OpMode::Composable, || -> candle_core::Result<()> {
            // RoPE (both interleaved and split-half, both layouts, plus in-place and fused rms+rope)
            assert_nonzero_finite_grad(
                "apply_interleaved_rope",
                &apply_interleaved_rope(q.as_tensor(), &cos, &sin)?,
                &[&q],
            )?;
            for pairing in [RopePairing::Interleaved, RopePairing::SplitHalf] {
                let spec = RopeSpec::new(pairing, RopeLayout::Bhsd);
                assert_nonzero_finite_grad(
                    "apply_rope",
                    &apply_rope(q.as_tensor(), &cos, &sin, &spec)?,
                    &[&q],
                )?;
                assert_nonzero_finite_grad(
                    "apply_rope_in_place",
                    &apply_rope_in_place(q.as_tensor(), &cos, &sin, &spec)?,
                    &[&q],
                )?;
                assert_nonzero_finite_grad(
                    "rms_norm_rope",
                    &rms_norm_rope(q.as_tensor(), w.as_tensor(), 1e-5, &cos, &sin, &spec)?,
                    &[&q, &w],
                )?;
                assert_nonzero_finite_grad(
                    "rms_norm_rope_in_place",
                    &rms_norm_rope_in_place(q.as_tensor(), w.as_tensor(), 1e-5, &cos, &sin, &spec)?,
                    &[&q, &w],
                )?;
            }

            let text_rope = TextRope::new(d, 10_000.0, s, &dev)?;
            let (rq, rk) = text_rope.apply_at(q.as_tensor(), k.as_tensor(), 0)?;
            assert_nonzero_finite_grad("TextRope::apply_at", &(rq + rk)?, &[&q, &k])?;

            let q_bshd = Var::from_tensor(&q.as_tensor().transpose(1, 2)?.contiguous()?)?;
            let cos_full = Tensor::cat(&[&cos, &cos], 1)?.unsqueeze(0)?;
            let sin_full = Tensor::cat(&[&sin, &sin], 1)?.unsqueeze(0)?;
            assert_nonzero_finite_grad(
                "rms_norm_rope_llm",
                &rms_norm_rope_llm(
                    q_bshd.as_tensor(),
                    w.as_tensor(),
                    1e-5,
                    &cos_full,
                    &sin_full,
                    false,
                )?,
                &[&q_bshd, &w],
            )?;

            // QKV prepare
            let q_flat = Var::from_tensor(&Tensor::from_vec(
                sample_vec(b * s * h * d, 30),
                (b, s, h * d),
                &dev,
            )?)?;
            let k_flat = Var::from_tensor(&Tensor::from_vec(
                sample_vec(b * s * h * d, 31),
                (b, s, h * d),
                &dev,
            )?)?;
            let v_flat = Var::from_tensor(&Tensor::from_vec(
                sample_vec(b * s * h * d, 32),
                (b, s, h * d),
                &dev,
            )?)?;
            let prep_spec = AttnPrepSpec::new(h, d)
                .with_qk_norm(QkNormSpec::per_head(w.as_tensor(), w.as_tensor(), 1e-5))
                .with_rope(QkvRopeSpec {
                    style: RopeStyle::AdjacentPair,
                    q: Some(RopeTables::new(&cos, &sin)),
                    k: Some(RopeTables::new(&cos, &sin)),
                    rot_dims: None,
                    dtype: RopeDtype::RestoreInput,
                })
                .with_rotation_axes(RotationAxes::TokenMajor);
            let heads = qkv::prepare(
                QkvSource::Separate {
                    q: q_flat.as_tensor(),
                    k: k_flat.as_tensor(),
                    v: v_flat.as_tensor(),
                },
                &prep_spec,
            )?;
            assert_nonzero_finite_grad(
                "qkv::prepare",
                &(heads.q + heads.k + heads.v)?,
                &[&q_flat, &k_flat, &v_flat, &w],
            )?;

            // AttentionOp (even when the caller passes non-differentiable softmax_last_dim!)
            let scale = (d as f64).powf(-0.5);
            let plan = AttentionPlan::UNBOUNDED;
            let out_bhsd = AttentionOp::attend_bhsd(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                scale,
                None,
                softmax_last_dim,
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_nonzero_finite_grad("attend_bhsd", &out_bhsd, &[&q, &k, &v])?;

            let out_budgeted = AttentionOp::attend_bhsd_budgeted(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                scale,
                None,
                softmax_last_dim,
                usize::MAX,
            )?;
            assert_nonzero_finite_grad("attend_bhsd_budgeted", &out_budgeted, &[&q, &k, &v])?;

            let out_mat = AttentionOp::attend_bhsd_materialized(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                scale,
                None,
                softmax_last_dim,
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_nonzero_finite_grad("attend_bhsd_materialized", &out_mat, &[&q, &k, &v])?;

            let q3 = Var::from_tensor(&q.as_tensor().reshape((b * h, s, d))?)?;
            let k3 = Var::from_tensor(&k.as_tensor().reshape((b * h, s, d))?)?;
            let v3 = Var::from_tensor(&v.as_tensor().reshape((b * h, s, d))?)?;
            let out_flat = AttentionOp::attend_flat(
                q3.as_tensor(),
                k3.as_tensor(),
                v3.as_tensor(),
                scale,
                softmax_last_dim,
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_nonzero_finite_grad("attend_flat", &out_flat, &[&q3, &k3, &v3])?;

            for pref in [
                AttnKernelPreference::Auto,
                AttnKernelPreference::AutoF32Scores,
                AttnKernelPreference::Materialized,
                AttnKernelPreference::EagerPreciseF32,
                AttnKernelPreference::Differentiable,
                AttnKernelPreference::MaterializedF32Scores,
                AttnKernelPreference::Bf16RoundedEager,
            ] {
                let out = AttentionOp::attend(
                    AttnInputs::new(q.as_tensor(), k.as_tensor(), v.as_tensor()),
                    AttnPolicy::default().with_kernel(pref),
                )
                .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
                assert_nonzero_finite_grad("attend", &out, &[&q, &k, &v])?;
            }

            let out_causal = AttentionOp::attend(
                AttnInputs::new(q.as_tensor(), k.as_tensor(), v.as_tensor())
                    .with_mask(AttnMask::Causal),
                AttnPolicy::default(),
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_nonzero_finite_grad("attend_causal", &out_causal, &[&q, &k, &v])?;

            let out_metal_fallback = AttentionOp::attend_bhsd_metal_sdpa(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                None,
                false,
                scale as f32,
                1.0,
            )?;
            assert_nonzero_finite_grad(
                "attend_bhsd_metal_sdpa_composable",
                &out_metal_fallback,
                &[&q, &k, &v],
            )?;
            Ok(())
        })
    }

    #[test]
    fn composable_mode_preserves_custom_differentiable_softmax_and_falls_back_on_nondiff(
    ) -> candle_core::Result<()> {
        use crate::attention::{AttentionOp, AttentionPlan};
        use candle_core::D;
        use candle_nn::ops::{softmax, softmax_last_dim};

        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 3usize, 8usize);
        let q = Var::from_tensor(&Tensor::from_vec(
            sample_vec(b * h * s * d, 40),
            (b, h, s, d),
            &dev,
        )?)?;
        let k = Var::from_tensor(&Tensor::from_vec(
            sample_vec(b * h * s * d, 41),
            (b, h, s, d),
            &dev,
        )?)?;
        let v = Var::from_tensor(&Tensor::from_vec(
            sample_vec(b * h * s * d, 42),
            (b, h, s, d),
            &dev,
        )?)?;
        let q3 = Var::from_tensor(&q.as_tensor().reshape((b * h, s, d))?)?;
        let k3 = Var::from_tensor(&k.as_tensor().reshape((b * h, s, d))?)?;
        let v3 = Var::from_tensor(&v.as_tensor().reshape((b * h, s, d))?)?;
        let scale = (d as f64).powf(-0.5);
        let plan = AttentionPlan::UNBOUNDED;

        with_op_mode(OpMode::Composable, || -> candle_core::Result<()> {
            // (a) Non-differentiable `softmax_last_dim` still falls back to `composable_softmax`
            // and preserves gradients for both BHSD and flat SDPA.
            let out_bhsd_nondiff = AttentionOp::attend_bhsd_materialized(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                scale,
                None,
                softmax_last_dim,
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_nonzero_finite_grad("bhsd_nondiff_fallback", &out_bhsd_nondiff, &[&q, &k, &v])?;

            let out_flat_nondiff = AttentionOp::attend_flat_materialized(
                q3.as_tensor(),
                k3.as_tensor(),
                v3.as_tensor(),
                scale,
                softmax_last_dim,
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_nonzero_finite_grad(
                "flat_nondiff_fallback",
                &out_flat_nondiff,
                &[&q3, &k3, &v3],
            )?;

            // (b) Custom differentiable softmax closure is invoked verbatim and its exact output
            // (distinct temperature) is returned without falling back to `composable_softmax`.
            let bhsd_calls = Cell::new(0usize);
            let out_bhsd_custom = AttentionOp::attend_bhsd_materialized(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                scale,
                None,
                |scores| {
                    bhsd_calls.set(bhsd_calls.get() + 1);
                    softmax(&(scores * 0.5)?, D::Minus1)
                },
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_eq!(bhsd_calls.get(), 1, "custom BHSD softmax must run verbatim");
            assert_nonzero_finite_grad("bhsd_custom_softmax", &out_bhsd_custom, &[&q, &k, &v])?;
            let bhsd_expected = AttentionOp::attend_bhsd_materialized(
                q.as_tensor(),
                k.as_tensor(),
                v.as_tensor(),
                scale * 0.5,
                None,
                |scores| softmax(scores, D::Minus1),
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            let bhsd_diff_expected = (&out_bhsd_custom - &bhsd_expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let bhsd_diff_plain = (&out_bhsd_custom - &out_bhsd_nondiff)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                bhsd_diff_expected < 1e-6,
                "custom BHSD softmax output diverged: {bhsd_diff_expected}"
            );
            assert!(
                bhsd_diff_plain > 1e-4,
                "custom BHSD softmax should differ from unscaled fallback: {bhsd_diff_plain}"
            );

            let flat_calls = Cell::new(0usize);
            let out_flat_custom = AttentionOp::attend_flat_materialized(
                q3.as_tensor(),
                k3.as_tensor(),
                v3.as_tensor(),
                scale,
                |scores| {
                    flat_calls.set(flat_calls.get() + 1);
                    softmax(&(scores * 0.5)?, D::Minus1)
                },
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            assert_eq!(flat_calls.get(), 1, "custom flat softmax must run verbatim");
            assert_nonzero_finite_grad("flat_custom_softmax", &out_flat_custom, &[&q3, &k3, &v3])?;
            let flat_expected = AttentionOp::attend_flat_materialized(
                q3.as_tensor(),
                k3.as_tensor(),
                v3.as_tensor(),
                scale * 0.5,
                |scores| softmax(scores, D::Minus1),
                plan,
            )
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            let flat_diff_expected = (&out_flat_custom - &flat_expected)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            let flat_diff_plain = (&out_flat_custom - &out_flat_nondiff)?
                .abs()?
                .max_all()?
                .to_scalar::<f32>()?;
            assert!(
                flat_diff_expected < 1e-6,
                "custom flat softmax output diverged: {flat_diff_expected}"
            );
            assert!(
                flat_diff_plain > 1e-4,
                "custom flat softmax should differ from unscaled fallback: {flat_diff_plain}"
            );
            Ok(())
        })
    }
}
