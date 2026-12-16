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
use gen_model_supra2::{
    run_block_parts_with_sdpa_nag, SupraBlockParts, SupraDit as GenericSupraDit, SupraDitParts,
    SupraNagText,
};

/// The NAG negative text of a Supra2 render: the Flan-T5 context of the NAG negative prompt
/// `[1, M, ctx_dim]`, its additive key mask `[1, 1, 1, M]`, and the resolved controls. Bound on
/// every block's text cross-attention by [`SupraDit::forward_nag`].
#[derive(Clone, Debug)]
pub struct Supra2Nag {
    context: Tensor,
    mask: Tensor,
    config: candle_gen::gen_core::NagConfig,
}

impl Supra2Nag {
    pub fn new(context: Tensor, mask: Tensor, config: candle_gen::gen_core::NagConfig) -> Self {
        Self {
            context,
            mask,
            config,
        }
    }

    pub fn config(&self) -> &candle_gen::gen_core::NagConfig {
        &self.config
    }

    /// The shared graph's view, with the request-scoped attention budget in the plan.
    fn text(&self) -> SupraNagText<'_, Tensor> {
        let budget = REQUEST_ATTN_SCORES_BUDGET
            .get()
            .unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
        SupraNagText {
            context: &self.context,
            mask: &self.mask,
            config: &self.config,
            plan: candle_gen::gen_core::attention_budget::AttentionPlan::budgeted(
                candle_gen::attention::attention_budget_from_usize(budget),
            ),
        }
    }
}

thread_local! {
    static REQUEST_ATTN_SCORES_BUDGET: std::cell::Cell<Option<usize>> =
        const { std::cell::Cell::new(None) };
}

/// Scope an explicit attention score-element budget for Candle Supra2 DiT self- and cross-attention.
pub fn with_attention_budget<T>(budget: Option<usize>, f: impl FnOnce() -> T) -> T {
    struct Guard(Option<usize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            REQUEST_ATTN_SCORES_BUDGET.set(self.0);
        }
    }
    let clamped = budget.map(|b| b.min(candle_gen::ATTN_SCORES_BUDGET));
    let previous = REQUEST_ATTN_SCORES_BUDGET.replace(clamped);
    let _guard = Guard(previous);
    f()
}

fn budgeted_or_default_sdpa(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
) -> Result<Tensor> {
    let d = q.dim(3)?;
    let scale = (d as f64).powf(-0.5);
    let budget = REQUEST_ATTN_SCORES_BUDGET
        .get()
        .unwrap_or(candle_gen::ATTN_SCORES_BUDGET);
    Ok(candle_gen::sdpa_budgeted_bhsd(
        q,
        k,
        v,
        scale,
        mask,
        candle_gen::candle_nn::ops::softmax_last_dim,
        budget,
    )?)
}

fn load_block_from_vb(
    vb: &candle_gen::candle_nn::VarBuilder<'static>,
    i: usize,
    config: &Supra2Config,
) -> Result<SupraBlockParts<AdaptLinear>> {
    let d = config.d_model;
    let load_lin = |name: &str, shape: [usize; 2]| -> Result<AdaptLinear> {
        let w = vb.get((shape[0], shape[1]), &format!("{name}.weight"))?;
        let b = vb.get(shape[0], &format!("{name}.bias"))?;
        let layer = candle_gen::candle_nn::Linear::new(w, Some(b));
        Ok(AdaptLinear::from_dense(layer, shape[1], shape[0]))
    };
    let p = |s: &str| format!("blocks.{i}.{s}");
    Ok(SupraBlockParts {
        qkv: load_lin(&p("self_attn.qkv"), [3 * d, d])?,
        self_proj: load_lin(&p("self_attn.proj"), [d, d])?,
        q: load_lin(&p("cross_attn.q"), [d, d])?,
        kv: load_lin(&p("cross_attn.kv"), [2 * d, d])?,
        cross_proj: load_lin(&p("cross_attn.proj"), [d, d])?,
        mlp0: load_lin(&p("mlp.0"), [config.mlp_hidden, d])?,
        mlp2: load_lin(&p("mlp.2"), [d, config.mlp_hidden])?,
        adaln: load_lin(&p("adaln.1"), [6 * d, d])?,
    })
}

struct StreamedSupraBlocks {
    stack: candle_gen::block_stack::CandleBlockStack,
    path: std::path::PathBuf,
    config: Supra2Config,
    device: Device,
    window_size: usize,
}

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
pub struct SupraDit {
    inner: GenericSupraDit<CandleLayerBackend>,
    streamed: Option<StreamedSupraBlocks>,
}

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
        let inner = GenericSupraDit::from_linear_loader(
            CandleLayerBackend,
            *config,
            device,
            pos_embed,
            |prefix, shape| lin(w, prefix, shape),
        )?;
        Ok(Self {
            inner,
            streamed: None,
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

    /// Streamed counterpart of [`Self::load`]: loads only the stem and final head resident on
    /// `device` and streams all `blocks.{i}.*` transformer blocks through `CandleBlockStack`.
    pub fn load_streamed(
        path: &std::path::Path,
        config: &Supra2Config,
        device: &Device,
        window_size: usize,
    ) -> Result<Self> {
        let headers = candle_gen::gen_core::safetensors_path_tensor_headers(path)?;
        let expected = config.expected_tensors();
        let mut unexpected: Vec<String> = headers
            .iter()
            .filter(|h| !expected.iter().any(|(n, _)| n == &h.name))
            .map(|h| h.name.clone())
            .collect();
        if !unexpected.is_empty() {
            unexpected.sort_unstable();
            return Err(Error::Msg(format!(
                "supra2: unexpected denoiser tensors {unexpected:?}"
            )));
        }
        for h in &headers {
            if h.dtype != candle_gen::gen_core::weightsmeta::Dtype::F32 {
                return Err(Error::Msg(format!(
                    "supra2: denoiser tensor `{}` is {:?}, expected F32",
                    h.name, h.dtype
                )));
            }
        }
        let source = candle_gen::gen_core::WeightsSource::File(path.to_path_buf());
        let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle(
            &crate::weight_plan::denoiser_load_plan(),
            "denoiser",
            &source,
            None,
            None,
            &candle_gen::gen_core::CancelFlag::new(),
            &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
            |_compiled| {
                candle_gen::mmap_var_builder(&[path.to_path_buf()], CandleDType::F32, device)
            },
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |_compiled, v| Ok(v),
            |v, receipt| Ok((receipt, v)),
        )?;
        let d = config.d_model;
        let load_lin = |name: &str, shape: [usize; 2]| -> Result<AdaptLinear> {
            let w = vb.get((shape[0], shape[1]), &format!("{name}.weight"))?;
            let b = vb.get(shape[0], &format!("{name}.bias"))?;
            let layer = candle_gen::candle_nn::Linear::new(w, Some(b));
            Ok(AdaptLinear::from_dense(layer, shape[1], shape[0]))
        };
        let pos_embed = vb.get((1, config.num_tokens(), d), "pos_embed")?;
        let parts = SupraDitParts {
            config: *config,
            device: device.clone(),
            x_embed: load_lin("x_embed", [d, config.patch_dim()])?,
            pos_embed,
            t_mlp0: load_lin("t_embed.mlp.0", [d, config.freq_dim])?,
            t_mlp2: load_lin("t_embed.mlp.2", [d, d])?,
            ctx_proj: load_lin("ctx_proj", [d, config.ctx_dim])?,
            blocks: Vec::new(),
            final_linear: load_lin("final.linear", [config.patch_dim(), d])?,
            final_adaln: load_lin("final.adaln.1", [2 * d, d])?,
        };
        let inner = GenericSupraDit::from_parts_streamed(CandleLayerBackend, parts)?;
        let layout = candle_gen::block_stack::BlockStackLayout::single_group(
            "supra2_dit",
            candle_gen::block_stack::BlockGroupLayout::new(
                "blocks",
                "blocks.",
                candle_gen::block_stack::BlockGroupKind::SingleStream,
                config.depth,
            )
            .with_streamable(true),
        );
        let stack = candle_gen::block_stack::CandleBlockStack::new(layout)?;
        Ok(Self {
            inner,
            streamed: Some(StreamedSupraBlocks {
                stack,
                path: path.to_path_buf(),
                config: *config,
                device: device.clone(),
                window_size: window_size.max(1),
            }),
        })
    }

    pub fn config(&self) -> &Supra2Config {
        self.inner.config()
    }

    pub fn device(&self) -> &Device {
        self.inner.device()
    }

    /// Host sinusoidal features for a batch of timesteps → `[B, freq_dim]` on the model's device.
    pub fn timestep_features(&self, t: &[f32]) -> Result<Tensor> {
        self.inner.timestep_features(t)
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
        self.forward_nag(z, t_features, ctx, mask, None)
    }

    /// [`Self::forward`] with the NAG negative text bound on every block's text cross-attention.
    pub fn forward_nag(
        &self,
        z: &Tensor,
        t_features: &Tensor,
        ctx: &Tensor,
        mask: &Tensor,
        nag: Option<&Supra2Nag>,
    ) -> Result<Tensor> {
        let nag = nag.map(Supra2Nag::text);
        if let Some(streamed) = &self.streamed {
            let cancel = candle_gen::gen_core::CancelFlag::new();
            let config = candle_gen::block_stack::BlockStackConfig::windowed(streamed.window_size);
            return __model_proof_output!(self.inner.forward_with_blocks_nag(
                z,
                t_features,
                ctx,
                mask,
                nag,
                |x, cond, ctx, mask, nag| {
                    let (out, _diag) = candle_gen::block_stack::run_streamed(
                        &streamed.stack,
                        &streamed.device,
                        0,
                        &config,
                        &cancel,
                        x,
                        &mut candle_gen::block_stack::NoopBlockHooks,
                        || {
                            candle_gen::mmap_var_builder(
                                std::slice::from_ref(&streamed.path),
                                CandleDType::F32,
                                &streamed.device,
                            )
                        },
                        |vb, idx| load_block_from_vb(vb, idx, &streamed.config),
                        |block, cur_x, _kv, _ctx| {
                            run_block_parts_with_sdpa_nag(
                                &CandleLayerBackend,
                                block,
                                streamed.config.num_heads,
                                &cur_x,
                                cond,
                                ctx,
                                mask,
                                nag,
                                &mut budgeted_or_default_sdpa,
                            )
                        },
                    )?;
                    Ok(out)
                }
            ));
        }
        if REQUEST_ATTN_SCORES_BUDGET.get().is_some() {
            __model_proof_output!(self.inner.forward_with_sdpa_nag(
                z,
                t_features,
                ctx,
                mask,
                nag,
                budgeted_or_default_sdpa
            ))
        } else {
            __model_proof_output!(self.inner.forward_nag(z, t_features, ctx, mask, nag))
        }
    }

    #[allow(dead_code)]
    pub(crate) fn inner(&self) -> &GenericSupraDit<CandleLayerBackend> {
        &self.inner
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_streamed_dit_and_chunked_attention_parity() {
        let dev = Device::Cpu;
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-supra2/tests/fixtures/tiny_dit_parity.safetensors");
        let all = candle_gen::candle_core::safetensors::load(&fixture, &dev).unwrap();
        let mut weights = std::collections::HashMap::new();
        for (k, v) in &all {
            if let Some(name) = k.strip_prefix("w.") {
                weights.insert(name.to_string(), v.clone());
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("supra2_tiny_dit.safetensors");
        candle_gen::candle_core::safetensors::save(&weights, &path).unwrap();

        let cfg = Supra2Config {
            latent_channels: 4,
            latent_size: 16,
            patch: 2,
            d_model: 32,
            depth: 2,
            num_heads: 2,
            mlp_hidden: 128,
            ctx_dim: 24,
            ctx_len: 8,
            freq_dim: 256,
        };
        let resident = SupraDit::load(&path, &cfg, &dev).unwrap();
        let streamed = SupraDit::load_streamed(&path, &cfg, &dev, 1).unwrap();

        let z = &all["in.z"];
        let t = &all["in.t"];
        let ctx = &all["in.ctx"];
        let mask01 = all["in.mask"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mask = SupraDit::additive_mask(&mask01, 2, cfg.ctx_len, &dev).unwrap();
        let t_vals = t.to_vec1::<f32>().unwrap();
        let t_feat = resident.timestep_features(&t_vals).unwrap();

        let want = resident.forward(z, &t_feat, ctx, &mask).unwrap();
        let got =
            with_attention_budget(Some(32), || streamed.forward(z, &t_feat, ctx, &mask)).unwrap();
        let max_diff = (&want - &got)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "supra2 resident vs streamed+chunked max_diff={max_diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED dit::tests::resident_vs_optimized_streamed_dit_and_chunked_attention_parity");
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// NAG on the committed miniature Supra2 DiT: one block against a two-branch oracle driven
    /// through the same block math (self-attention, AdaLN and MLP untouched; the negative context's
    /// padded key never matters), NAG off is the ordinary block, and on the trunk a negative caption
    /// equal to the positive one is the unguided velocity while the streamed, budget-chunked forward
    /// guides exactly like the resident one.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_guides_only_the_text_cross_attention() {
        use gen_backend::LayerBackend;
        let dev = Device::Cpu;
        let fixture = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../mlx-gen/mlx-gen-supra2/tests/fixtures/tiny_dit_parity.safetensors");
        let all = candle_gen::candle_core::safetensors::load(&fixture, &dev).unwrap();
        let mut weights = std::collections::HashMap::new();
        for (k, v) in &all {
            if let Some(name) = k.strip_prefix("w.") {
                weights.insert(name.to_string(), v.clone());
            }
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("supra2_tiny_dit.safetensors");
        candle_gen::candle_core::safetensors::save(&weights, &path).unwrap();
        let cfg = Supra2Config {
            latent_channels: 4,
            latent_size: 16,
            patch: 2,
            d_model: 32,
            depth: 2,
            num_heads: 2,
            mlp_hidden: 128,
            ctx_dim: 24,
            ctx_len: 8,
            freq_dim: 256,
        };
        // alpha = 1 with a tau that never clips: guided = (1 + phi) * positive - phi * negative.
        let config = candle_gen::gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            phi: 0.5,
            tau: 20.0,
            alpha: 1.0,
        };
        let plan = candle_gen::gen_core::attention_budget::AttentionPlan::UNBOUNDED;

        // One block, against the two-branch oracle.
        let vb = candle_gen::mmap_var_builder(std::slice::from_ref(&path), CandleDType::F32, &dev)
            .unwrap();
        let parts = load_block_from_vb(&vb, 0, &cfg).unwrap();
        let b = CandleLayerBackend;
        let d = cfg.d_model;
        let tokens = cfg.num_tokens();
        let x = Tensor::randn(0f32, 0.5, (2, tokens, d), &dev).unwrap();
        let c = Tensor::randn(0f32, 0.5, (2, d), &dev).unwrap();
        let ctx = Tensor::randn(0f32, 0.5, (2, cfg.ctx_len, d), &dev).unwrap();
        let mask01 = all["in.mask"]
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let mask = SupraDit::additive_mask(&mask01, 2, cfg.ctx_len, &dev).unwrap();
        let negative = Tensor::randn(0f32, 0.5, (2, 5, d), &dev).unwrap();
        let negative_mask =
            SupraDit::additive_mask(&[1.0, 1.0, 0.0, 1.0, 1.0].repeat(2), 2, 5, &dev).unwrap();
        let heads = cfg.num_heads;
        let block_nag = |context: &Tensor| {
            run_block_parts_with_sdpa_nag(
                &b,
                &parts,
                heads,
                &x,
                &c,
                &ctx,
                &mask,
                Some(gen_model_supra2::SupraBlockNag {
                    context,
                    mask: &negative_mask,
                    config: &config,
                    plan,
                }),
                &mut budgeted_or_default_sdpa,
            )
        };
        let guided = __model_proof_output!(block_nag(&negative)).unwrap();
        let [kn, vn] = b
            .split_kv(&b.apply_linear(&parts.kv, &negative).unwrap(), heads)
            .unwrap();
        let oracle = gen_model_supra2::run_block_parts_with_sdpa(
            &b,
            &parts,
            heads,
            &x,
            &c,
            &ctx,
            &mask,
            &mut |q, k, v, m| match m {
                None => budgeted_or_default_sdpa(q, k, v, None),
                Some(m) => {
                    let positive = budgeted_or_default_sdpa(q, k, v, Some(m))?;
                    let negative = budgeted_or_default_sdpa(q, &kn, &vn, Some(&negative_mask))?;
                    Ok(((positive * 1.5)? - (negative * 0.5)?)?)
                }
            },
        )
        .unwrap();
        assert!(max_abs_diff(&guided, &oracle) < 1e-4, "two-branch oracle");
        let unguided = gen_model_supra2::run_block_parts_with_sdpa(
            &b,
            &parts,
            heads,
            &x,
            &c,
            &ctx,
            &mask,
            &mut budgeted_or_default_sdpa,
        )
        .unwrap();
        assert!(
            max_abs_diff(&guided, &unguided) > 1e-3,
            "NAG moves the block"
        );
        let off = run_block_parts_with_sdpa_nag(
            &b,
            &parts,
            heads,
            &x,
            &c,
            &ctx,
            &mask,
            None,
            &mut budgeted_or_default_sdpa,
        )
        .unwrap();
        assert_eq!(max_abs_diff(&off, &unguided), 0.0, "NAG off");
        let mut padded = negative.to_vec3::<f32>().unwrap();
        for row in &mut padded {
            for value in &mut row[2] {
                *value += 25.0;
            }
        }
        let padded = Tensor::new(padded, &dev).unwrap();
        assert!(
            max_abs_diff(&block_nag(&padded).unwrap(), &guided) < 1e-5,
            "padded negative key"
        );

        // The trunk.
        let resident = SupraDit::load(&path, &cfg, &dev).unwrap();
        let streamed = SupraDit::load_streamed(&path, &cfg, &dev, 1).unwrap();
        let z = &all["in.z"];
        let t_vals = all["in.t"].to_vec1::<f32>().unwrap();
        let t_feat = resident.timestep_features(&t_vals).unwrap();
        let raw_ctx = &all["in.ctx"];
        let unguided = resident.forward(z, &t_feat, raw_ctx, &mask).unwrap();
        assert_eq!(
            max_abs_diff(
                &resident
                    .forward_nag(z, &t_feat, raw_ctx, &mask, None)
                    .unwrap(),
                &unguided
            ),
            0.0
        );
        let negative_ctx = Tensor::randn(0f32, 0.5, (1, 6, cfg.ctx_dim), &dev).unwrap();
        let negative_ctx_mask =
            SupraDit::additive_mask(&[1.0, 1.0, 1.0, 1.0, 0.0, 0.0], 1, 6, &dev).unwrap();
        let nag = Supra2Nag::new(negative_ctx, negative_ctx_mask, config.clone());
        let on =
            __model_proof_output!(resident.forward_nag(z, &t_feat, raw_ctx, &mask, Some(&nag)))
                .unwrap();
        assert!(max_abs_diff(&on, &unguided) > 1e-4, "NAG moves the trunk");
        let streamed_on = with_attention_budget(Some(32), || {
            streamed.forward_nag(z, &t_feat, raw_ctx, &mask, Some(&nag))
        })
        .unwrap();
        assert!(
            max_abs_diff(&streamed_on, &on) < 1e-5,
            "streamed + budget-chunked NAG"
        );
        let neutral = Supra2Nag::new(
            raw_ctx.narrow(0, 0, 1).unwrap(),
            SupraDit::additive_mask(&mask01[..cfg.ctx_len], 1, cfg.ctx_len, &dev).unwrap(),
            config,
        );
        let neutral_on = resident
            .forward_nag(z, &t_feat, raw_ctx, &mask, Some(&neutral))
            .unwrap();
        assert!(
            max_abs_diff(
                &neutral_on.narrow(0, 0, 1).unwrap(),
                &unguided.narrow(0, 0, 1).unwrap()
            ) < 1e-4,
            "neutral negative"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED dit::tests::nag_guides_only_the_text_cross_attention"
        );
    }
}
