//! Backend-generic `Supra2-IMG` denoiser (`SupraDit`) and uniform-Euler flow sampling graph
//! (`SGA Pilot A`, `SW-7023`).
//!
//! Pure over [`gen_backend::LayerBackend`], with zero MLX or Candle dependencies. Backend crates
//! (`mlx-gen-supra2`, `candle-gen-supra2`) bind their native Layer Kit II primitives and weight
//! loaders and re-export the resulting `SupraDit` and `sampling` surfaces.

pub mod dit;
pub mod sampling;

pub use dit::{
    run_block_parts_with_sdpa, run_block_parts_with_sdpa_nag, SupraBlockNag, SupraBlockParts,
    SupraDit, SupraDitParts, SupraNagText, LN_EPS,
};
pub use sampling::{
    broadcast, denoise, denoise_with_forward, predict_velocity_with_dit, velocity, ContextBatch,
    Supra2DriverMeta, Supra2EulerDriver, Supra2VelocityForward,
};

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use gen_backend::{
        ActivationKind, ConvLayout, DType, ExecPolicy, LayerBackend, NormDtype, OpMode, PatchOrder,
        RopeDtype, RopeStyle, RotationAxes, TensorBackend,
    };
    use gen_core::driver::{
        DriverHistoryPolicy, DriverRunState, FamilyDriver, SliceInput, SliceTransition, StepHooks,
    };
    use gen_core::exec_policy::{
        CancelPoint, ExecCapabilities, FuseRegion, MemoryScope, NoopExecPolicy, StreamScope,
    };
    use gen_core::runtime::CancelFlag;
    use gen_core::{BoundaryState, Error, Result};
    use gen_core_checkpoint::supra2::Supra2Config;

    use super::*;

    /// Weights-free metadata-only tensor descriptor used to validate shape/validation/schedule
    /// contracts in normal CI without running learned compute.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MetaTensor {
        dims: Vec<usize>,
        dtype: DType,
    }

    #[derive(Clone, Debug)]
    struct MetaLinear {
        prefix: String,
        out_dim: usize,
        in_dim: usize,
    }

    #[derive(Clone, Debug, Default)]
    struct MetaExec(NoopExecPolicy);

    impl ExecPolicy for MetaExec {
        type Tensor = MetaTensor;
        type Error = Error;

        fn capabilities(&self) -> ExecCapabilities {
            self.0.capabilities()
        }

        fn materialize(&self, _tensor: &MetaTensor) -> Result<()> {
            Ok(())
        }

        fn materialize_all<'a>(
            &self,
            tensors: impl IntoIterator<Item = &'a MetaTensor>,
        ) -> Result<()> {
            let _ = tensors.into_iter().count();
            Ok(())
        }

        fn materialize_pending_loads<'a>(
            &self,
            tensors: impl IntoIterator<Item = &'a MetaTensor>,
        ) -> Result<()> {
            let _ = tensors.into_iter().count();
            Ok(())
        }

        fn async_eval<'a>(&self, tensors: impl IntoIterator<Item = &'a MetaTensor>) -> Result<()> {
            let _ = tensors.into_iter().count();
            Ok(())
        }

        fn synchronize(&self) -> Result<()> {
            self.0.synchronize()
        }

        fn fuse<T>(&self, region: FuseRegion, body: impl FnOnce() -> Result<T>) -> Result<T> {
            self.0.fuse(region, body)
        }

        fn memory_scope<T>(
            &self,
            scope: MemoryScope,
            body: impl FnOnce() -> Result<T>,
        ) -> Result<T> {
            self.0.memory_scope(scope, body)
        }

        fn cancel_point(&self, cancel: &CancelFlag, point: CancelPoint) -> Result<()> {
            self.0.cancel_point(cancel, point)
        }

        fn stream_scope<T>(
            &self,
            scope: StreamScope,
            body: impl FnOnce() -> Result<T>,
        ) -> Result<T> {
            self.0.stream_scope(scope, body)
        }
    }

    #[derive(Clone, Debug, Default)]
    struct MetaBackend;

    impl TensorBackend for MetaBackend {
        type Tensor = MetaTensor;
        type Device = ();
        type Error = Error;
        type Exec = MetaExec;

        fn tensor_from_f32(
            &self,
            data: &[f32],
            shape: &[usize],
            _device: &(),
        ) -> Result<MetaTensor> {
            let expected: usize = shape.iter().product();
            if data.len() != expected {
                return Err(Error::Msg("slice len mismatch".into()));
            }
            Ok(MetaTensor {
                dims: shape.to_vec(),
                dtype: DType::F32,
            })
        }

        fn zeros(&self, shape: &[usize], dtype: DType, _device: &()) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: shape.to_vec(),
                dtype,
            })
        }

        fn ones(&self, shape: &[usize], dtype: DType, _device: &()) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: shape.to_vec(),
                dtype,
            })
        }

        fn dims(&self, t: &MetaTensor) -> Result<Vec<usize>> {
            Ok(t.dims.clone())
        }

        fn dtype(&self, t: &MetaTensor) -> Result<DType> {
            Ok(t.dtype)
        }

        fn device(&self, _t: &MetaTensor) -> Result<()> {
            Ok(())
        }

        fn to_dtype(&self, t: &MetaTensor, dtype: DType) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: t.dims.clone(),
                dtype,
            })
        }

        fn reshape(&self, t: &MetaTensor, shape: &[usize]) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: shape.to_vec(),
                dtype: t.dtype,
            })
        }

        fn transpose(&self, t: &MetaTensor, dim0: usize, dim1: usize) -> Result<MetaTensor> {
            let mut dims = t.dims.clone();
            dims.swap(dim0, dim1);
            Ok(MetaTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn permute(&self, t: &MetaTensor, dims: &[usize]) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: dims.iter().map(|&i| t.dims[i]).collect(),
                dtype: t.dtype,
            })
        }

        fn unsqueeze(&self, t: &MetaTensor, dim: usize) -> Result<MetaTensor> {
            let mut dims = t.dims.clone();
            dims.insert(dim, 1);
            Ok(MetaTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn squeeze(&self, t: &MetaTensor, dim: usize) -> Result<MetaTensor> {
            let mut dims = t.dims.clone();
            dims.remove(dim);
            Ok(MetaTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn contiguous(&self, t: &MetaTensor) -> Result<MetaTensor> {
            Ok(t.clone())
        }

        fn broadcast_to(&self, t: &MetaTensor, shape: &[usize]) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: shape.to_vec(),
                dtype: t.dtype,
            })
        }

        fn repeat(&self, t: &MetaTensor, repeats: &[usize]) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: t.dims.iter().zip(repeats).map(|(a, b)| a * b).collect(),
                dtype: t.dtype,
            })
        }

        fn narrow(
            &self,
            t: &MetaTensor,
            dim: usize,
            _start: usize,
            len: usize,
        ) -> Result<MetaTensor> {
            let mut dims = t.dims.clone();
            dims[dim] = len;
            Ok(MetaTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn cat(&self, tensors: &[&MetaTensor], dim: usize) -> Result<MetaTensor> {
            let mut dims = tensors[0].dims.clone();
            dims[dim] = tensors.iter().map(|t| t.dims[dim]).sum();
            Ok(MetaTensor {
                dims,
                dtype: tensors[0].dtype,
            })
        }

        fn chunk(&self, t: &MetaTensor, chunks: usize, dim: usize) -> Result<Vec<MetaTensor>> {
            let mut dims = t.dims.clone();
            dims[dim] /= chunks;
            Ok(vec![
                MetaTensor {
                    dims,
                    dtype: t.dtype,
                };
                chunks
            ])
        }

        fn add(&self, lhs: &MetaTensor, _rhs: &MetaTensor) -> Result<MetaTensor> {
            Ok(lhs.clone())
        }

        fn sub(&self, lhs: &MetaTensor, _rhs: &MetaTensor) -> Result<MetaTensor> {
            Ok(lhs.clone())
        }

        fn mul(&self, lhs: &MetaTensor, _rhs: &MetaTensor) -> Result<MetaTensor> {
            Ok(lhs.clone())
        }

        fn div(&self, lhs: &MetaTensor, _rhs: &MetaTensor) -> Result<MetaTensor> {
            Ok(lhs.clone())
        }

        fn add_f32(&self, lhs: &MetaTensor, _rhs: f32) -> Result<MetaTensor> {
            Ok(lhs.clone())
        }

        fn mul_f32(&self, lhs: &MetaTensor, _rhs: f32) -> Result<MetaTensor> {
            Ok(lhs.clone())
        }

        fn matmul(&self, lhs: &MetaTensor, rhs: &MetaTensor) -> Result<MetaTensor> {
            let mut dims = lhs.dims[..lhs.dims.len() - 1].to_vec();
            dims.push(*rhs.dims.last().unwrap());
            Ok(MetaTensor {
                dims,
                dtype: lhs.dtype,
            })
        }

        fn silu(&self, x: &MetaTensor) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn activate(&self, x: &MetaTensor, _kind: ActivationKind) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn exec(&self, _device: &()) -> MetaExec {
            MetaExec::default()
        }

        fn current_op_mode(&self) -> OpMode {
            OpMode::Fused
        }

        fn with_op_mode<R>(&self, _mode: OpMode, f: impl FnOnce() -> R) -> R {
            f()
        }
    }

    impl LayerBackend for MetaBackend {
        type Linear = MetaLinear;

        fn apply_linear(&self, layer: &MetaLinear, x: &MetaTensor) -> Result<MetaTensor> {
            assert_eq!(*x.dims.last().unwrap(), layer.in_dim, "{}", layer.prefix);
            let mut dims = x.dims.clone();
            *dims.last_mut().unwrap() = layer.out_dim;
            Ok(MetaTensor {
                dims,
                dtype: x.dtype,
            })
        }

        fn layer_norm(
            &self,
            x: &MetaTensor,
            _weight: Option<&MetaTensor>,
            _bias: Option<&MetaTensor>,
            _eps: f64,
            norm_dtype: NormDtype,
        ) -> Result<MetaTensor> {
            let dtype = match norm_dtype {
                NormDtype::PromoteToF32 | NormDtype::EagerF32 => DType::F32,
                NormDtype::Native | NormDtype::F32RoundTrip => x.dtype,
            };
            Ok(MetaTensor {
                dims: x.dims.clone(),
                dtype,
            })
        }

        fn rms_norm(
            &self,
            x: &MetaTensor,
            _weight: Option<&MetaTensor>,
            _eps: f64,
            norm_dtype: NormDtype,
        ) -> Result<MetaTensor> {
            let dtype = match norm_dtype {
                NormDtype::PromoteToF32 | NormDtype::EagerF32 => DType::F32,
                NormDtype::Native | NormDtype::F32RoundTrip => x.dtype,
            };
            Ok(MetaTensor {
                dims: x.dims.clone(),
                dtype,
            })
        }

        fn adaln_layer_no_affine(
            &self,
            x: &MetaTensor,
            _shift: &MetaTensor,
            _scale: &MetaTensor,
            _eps: f64,
            norm_dtype: NormDtype,
        ) -> Result<MetaTensor> {
            let dtype = match norm_dtype {
                NormDtype::PromoteToF32 | NormDtype::EagerF32 => DType::F32,
                NormDtype::Native | NormDtype::F32RoundTrip => x.dtype,
            };
            Ok(MetaTensor {
                dims: x.dims.clone(),
                dtype,
            })
        }

        fn adaln_rms_no_affine(
            &self,
            x: &MetaTensor,
            _shift: &MetaTensor,
            _scale: &MetaTensor,
            _eps: f64,
            _norm_dtype: NormDtype,
        ) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn modulate_affine(
            &self,
            x: &MetaTensor,
            _shift: &MetaTensor,
            _scale: &MetaTensor,
            _one_matches_scale: bool,
        ) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn gated_residual(
            &self,
            residual: &MetaTensor,
            _gate: &MetaTensor,
            _y: &MetaTensor,
        ) -> Result<MetaTensor> {
            Ok(residual.clone())
        }

        fn split_heads(&self, x: &MetaTensor, heads: usize) -> Result<MetaTensor> {
            let (b, n, c) = (x.dims[0], x.dims[1], x.dims[2]);
            Ok(MetaTensor {
                dims: vec![b, heads, n, c / heads],
                dtype: x.dtype,
            })
        }

        fn merge_heads(&self, x: &MetaTensor) -> Result<MetaTensor> {
            let (b, h, n, d) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
            Ok(MetaTensor {
                dims: vec![b, n, h * d],
                dtype: x.dtype,
            })
        }

        fn split_qkv(&self, qkv: &MetaTensor, heads: usize) -> Result<[MetaTensor; 3]> {
            let (b, n, c3) = (qkv.dims[0], qkv.dims[1], qkv.dims[2]);
            let part = MetaTensor {
                dims: vec![b, heads, n, c3 / (3 * heads)],
                dtype: qkv.dtype,
            };
            Ok([part.clone(), part.clone(), part])
        }

        fn split_kv(&self, kv: &MetaTensor, heads: usize) -> Result<[MetaTensor; 2]> {
            let (b, m, c2) = (kv.dims[0], kv.dims[1], kv.dims[2]);
            let part = MetaTensor {
                dims: vec![b, heads, m, c2 / (2 * heads)],
                dtype: kv.dtype,
            };
            Ok([part.clone(), part])
        }

        fn sdpa_bhsd(
            &self,
            q: &MetaTensor,
            _k: &MetaTensor,
            v: &MetaTensor,
            _scale: Option<f64>,
            _additive_mask: Option<&MetaTensor>,
        ) -> Result<MetaTensor> {
            ATTENTION_CALLS.with(|calls| calls.borrow_mut().push(AttentionCall::Plain));
            Ok(MetaTensor {
                dims: vec![q.dims[0], q.dims[1], q.dims[2], v.dims[3]],
                dtype: q.dtype,
            })
        }

        fn sdpa_bhsd_nag(
            &self,
            q: &MetaTensor,
            k: &MetaTensor,
            v: &MetaTensor,
            _scale: Option<f64>,
            additive_mask: Option<&MetaTensor>,
            nag: gen_backend::AttnNag<'_>,
            plan: gen_backend::AttentionPlan<'_>,
        ) -> Result<MetaTensor> {
            ATTENTION_CALLS.with(|calls| {
                calls.borrow_mut().push(AttentionCall::Nag {
                    q: q.dims.clone(),
                    k: k.dims.clone(),
                    mask: additive_mask.map(|mask| mask.dims.clone()),
                    target_rows: nag.layout.target_rows(),
                    key_rows: nag.layout.key_rows(),
                    budget: plan.budget,
                })
            });
            Ok(MetaTensor {
                dims: vec![q.dims[0], q.dims[1], q.dims[2], v.dims[3]],
                dtype: q.dtype,
            })
        }

        fn patchify_2d(
            &self,
            x: &MetaTensor,
            patch_size: usize,
            _order: PatchOrder,
        ) -> Result<MetaTensor> {
            let (b, c, h, w) = (x.dims[0], x.dims[1], x.dims[2], x.dims[3]);
            Ok(MetaTensor {
                dims: vec![
                    b,
                    (h / patch_size) * (w / patch_size),
                    c * patch_size * patch_size,
                ],
                dtype: x.dtype,
            })
        }

        fn unpatchify_2d(
            &self,
            tokens: &MetaTensor,
            h_patches: usize,
            w_patches: usize,
            patch_size: usize,
            channels: usize,
            _order: PatchOrder,
        ) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: vec![
                    tokens.dims[0],
                    channels,
                    h_patches * patch_size,
                    w_patches * patch_size,
                ],
                dtype: tokens.dtype,
            })
        }

        fn conv2d(
            &self,
            x: &MetaTensor,
            _weight: &MetaTensor,
            _bias: Option<&MetaTensor>,
            _stride: usize,
            _padding: usize,
            _layout: ConvLayout,
        ) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn apply_rope(
            &self,
            x: &MetaTensor,
            _cos: &MetaTensor,
            _sin: &MetaTensor,
            _style: RopeStyle,
            _axes: RotationAxes,
            _rot_dims: Option<usize>,
            _dtype: RopeDtype,
        ) -> Result<MetaTensor> {
            Ok(x.clone())
        }
    }

    /// Attention calls of the metadata backend, in order.
    #[derive(Clone, Debug, PartialEq)]
    enum AttentionCall {
        Plain,
        Nag {
            q: Vec<usize>,
            k: Vec<usize>,
            mask: Option<Vec<usize>>,
            target_rows: usize,
            key_rows: usize,
            budget: gen_core::attention_budget::AttentionBudget,
        },
    }

    thread_local! {
        static ATTENTION_CALLS: std::cell::RefCell<Vec<AttentionCall>> =
            const { std::cell::RefCell::new(Vec::new()) };
    }

    fn take_attention_calls() -> Vec<AttentionCall> {
        ATTENTION_CALLS.with(|calls| std::mem::take(&mut *calls.borrow_mut()))
    }

    fn meta(dims: &[usize]) -> MetaTensor {
        MetaTensor {
            dims: dims.to_vec(),
            dtype: DType::F32,
        }
    }

    fn meta_dit(cfg: Supra2Config) -> SupraDit<MetaBackend> {
        let pos = meta(&[1, cfg.num_tokens(), cfg.d_model]);
        SupraDit::from_linear_loader(MetaBackend, cfg, (), pos, |p, s| {
            Ok(MetaLinear {
                prefix: p.to_string(),
                out_dim: s[0],
                in_dim: s[1],
            })
        })
        .unwrap()
    }

    /// With NAG bound, every block's text cross-attention (and only it) goes through the shared
    /// NAG op, packing the positive then the negative context on the key axis with the latent rows
    /// as the guided queries, the key mask covering both, and the plan's budget; one negative
    /// context serves the batch. Without NAG the call sequence is the ordinary one.
    #[test]
    fn nag_binds_only_the_text_cross_attention_of_every_block() {
        let cfg = tiny_config();
        let dit = meta_dit(cfg);
        let (batch, s) = (3, cfg.latent_size);
        let z = meta(&[batch, cfg.latent_channels, s, s]);
        let t = meta(&[batch, cfg.freq_dim]);
        let ctx = meta(&[batch, cfg.ctx_len, cfg.ctx_dim]);
        let mask = meta(&[batch, 1, 1, cfg.ctx_len]);

        take_attention_calls();
        let off = dit.forward(&z, &t, &ctx, &mask).unwrap();
        assert_eq!(off.dims, z.dims);
        assert_eq!(
            take_attention_calls(),
            vec![AttentionCall::Plain; 2 * cfg.depth],
            "NAG off: self + cross attention per block"
        );

        let negative_rows = 4;
        let negative = meta(&[1, negative_rows, cfg.ctx_dim]);
        let negative_mask = meta(&[1, 1, 1, negative_rows]);
        let config = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let budget = gen_core::attention_budget::AttentionBudget::from_score_elements(4096, false);
        let nag = dit::SupraNagText {
            context: &negative,
            mask: &negative_mask,
            config: &config,
            plan: gen_backend::AttentionPlan::budgeted(budget),
        };
        let on = dit.forward_nag(&z, &t, &ctx, &mask, Some(nag)).unwrap();
        assert_eq!(on.dims, z.dims);
        let head_dim = cfg.d_model / cfg.num_heads;
        let tokens = cfg.num_tokens();
        let guided = AttentionCall::Nag {
            q: vec![batch, cfg.num_heads, tokens, head_dim],
            k: vec![batch, cfg.num_heads, cfg.ctx_len + negative_rows, head_dim],
            mask: Some(vec![batch, 1, 1, cfg.ctx_len + negative_rows]),
            target_rows: tokens,
            key_rows: cfg.ctx_len + negative_rows,
            budget,
        };
        assert_eq!(
            take_attention_calls(),
            [AttentionCall::Plain, guided]
                .into_iter()
                .cycle()
                .take(2 * cfg.depth)
                .collect::<Vec<_>>(),
            "NAG on: plain self-attention, guided cross-attention per block"
        );

        // The callback-driven forward keeps its self-attention callback.
        let mut callback_calls = 0usize;
        dit.forward_with_sdpa_nag(&z, &t, &ctx, &mask, Some(nag), |q, _k, v, _m| {
            callback_calls += 1;
            Ok(meta(&[q.dims[0], q.dims[1], q.dims[2], v.dims[3]]))
        })
        .unwrap();
        assert_eq!(
            callback_calls, cfg.depth,
            "only self-attention uses the callback"
        );
        assert_eq!(
            take_attention_calls().len(),
            cfg.depth,
            "one guided cross-attention per block"
        );

        // A negative context that is neither one row nor the batch is refused.
        let wrong = meta(&[2, negative_rows, cfg.ctx_dim]);
        let wrong_mask = meta(&[2, 1, 1, negative_rows]);
        let err = dit
            .forward_nag(
                &z,
                &t,
                &ctx,
                &mask,
                Some(dit::SupraNagText {
                    context: &wrong,
                    mask: &wrong_mask,
                    ..nag
                }),
            )
            .unwrap_err();
        assert!(err.to_string().contains("negative context rows"));
    }

    fn tiny_config() -> Supra2Config {
        Supra2Config {
            latent_size: 4,
            latent_channels: 4,
            patch: 2,
            d_model: 16,
            depth: 2,
            num_heads: 2,
            mlp_hidden: 32,
            ctx_dim: 8,
            ctx_len: 5,
            freq_dim: 12,
        }
    }

    #[test]
    fn from_linear_loader_binds_exact_expected_inventory_and_rejects_bad_pos_embed() {
        let cfg = tiny_config();
        let bad_pos = MetaTensor {
            dims: vec![1, cfg.num_tokens() + 1, cfg.d_model],
            dtype: DType::F32,
        };
        let err = match SupraDit::from_linear_loader(MetaBackend, cfg, (), bad_pos, |p, s| {
            Ok(MetaLinear {
                prefix: p.to_string(),
                out_dim: s[0],
                in_dim: s[1],
            })
        }) {
            Ok(_) => panic!("expected pos_embed mismatch"),
            Err(e) => e,
        };
        assert!(err.to_string().contains("pos_embed"));

        let good_pos = MetaTensor {
            dims: vec![1, cfg.num_tokens(), cfg.d_model],
            dtype: DType::F32,
        };
        let mut loaded = BTreeMap::new();
        let dit = SupraDit::from_linear_loader(MetaBackend, cfg, (), good_pos, |p, s| {
            loaded.insert(p.to_string(), s);
            Ok(MetaLinear {
                prefix: p.to_string(),
                out_dim: s[0],
                in_dim: s[1],
            })
        })
        .unwrap();
        assert_eq!(dit.config().depth, 2);
        // 6 top-level linears + 2 * 8 block linears = 22 linear prefixes (22*2 + pos_embed = 45 tensors).
        assert_eq!(loaded.len(), 22);
        assert_eq!(loaded.len() * 2 + 1, cfg.expected_tensors().len());
        for (key, shape) in cfg.expected_tensors() {
            if let Some(prefix) = key.strip_suffix(".weight") {
                assert_eq!(
                    loaded.get(prefix).map(|s| s.as_slice()),
                    Some(shape.as_slice()),
                    "mismatch on {key}"
                );
            }
        }
    }

    #[test]
    fn additive_mask_validates_length_and_shape() {
        let mask =
            SupraDit::additive_mask(&MetaBackend, &[1.0, 0.0, 1.0, 1.0, 0.0, 0.0], 2, 3, &())
                .unwrap();
        assert_eq!(mask.dims, vec![2, 1, 1, 3]);
        let err = SupraDit::additive_mask(&MetaBackend, &[1.0, 0.0], 2, 3, &()).unwrap_err();
        assert!(err.to_string().contains("expected 2×3"));
    }

    struct MockDummyForward;
    impl Supra2VelocityForward<MetaTensor> for MockDummyForward {
        type Error = Error;
        fn predict_velocity(
            &self,
            z: &MetaTensor,
            _t: f32,
            _step_index: usize,
        ) -> Result<(MetaTensor, Option<MetaTensor>)> {
            Ok((z.clone(), None))
        }
    }

    const META: Supra2DriverMeta = Supra2DriverMeta {
        driver_id: "meta_supra2_euler",
        renoise_from_clean: "refused renoise",
        geometry_change: "refused geometry",
        read_only_boundary_estimate: "refused readonly",
    };

    #[test]
    fn euler_driver_validates_steps_span_and_schedule_without_learned_compute() {
        assert!(matches!(
            Supra2EulerDriver::new(MetaBackend, META, 0, 1.0, MockDummyForward),
            Err(Error::Unsupported(_))
        ));
        let driver = Supra2EulerDriver::new(MetaBackend, META, 4, 1.0, MockDummyForward).unwrap();
        assert_eq!(driver.num_steps(), 4);
        assert_eq!(driver.timesteps(), &[0.0, 0.25, 0.5, 0.75]);
        assert_eq!(driver.dt(), 0.25);

        let support = driver.support();
        assert_eq!(support.driver_id, "meta_supra2_euler");
        assert!(!support.uses_global_rng);
        assert!(!support.renoise_from_clean);

        let cancel = CancelFlag::new();
        let mut state = DriverRunState::new();
        let mut cb = |_| {};
        let mut hooks = StepHooks::new(&mut cb);
        let z = MetaTensor {
            dims: vec![1, 4, 4, 4],
            dtype: DType::F32,
        };
        let overflow = driver.run_slice(
            SliceInput {
                pass: 0,
                phase: 0,
                span: 0..5,
                total_steps: 4,
                state: BoundaryState::XSigma(z),
                transition: SliceTransition::Start,
                history: DriverHistoryPolicy::Reset,
                geometry: None,
                seed: 0,
                cancel: &cancel,
                request_boundary_estimate: false,
            },
            &mut state,
            &mut hooks,
        );
        assert!(matches!(overflow, Err(Error::Unsupported(_))));
    }
}
