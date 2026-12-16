//! # gen-model-flux3
//!
//! Backend-generic **FLUX 3 `[klein]`** DiT and Euler flow-map / CFG sampling graphs (`SGA Pilot B`,
//! `SW-7024`), written once over [`gen_backend::LayerBackend`] + [`Flux3Backend`] and shared by
//! `mlx-gen-flux3` and `candle-gen-flux3`.
//!
//! Neither MLX nor Candle tensor crates are dependencies here; each backend preserves its exact
//! kernel selections, quantized projection formats, dtype promotions, `OpMode::Composable`
//! autograd hooks, and `ExecPolicy` materialization boundaries through [`Flux3Backend`].

pub mod dit;
pub mod pipeline;
pub mod training;

use gen_backend::{DType, LayerBackend};
use gen_core_flux3::DitConfig;

pub use dit::{
    check_ref_time_pair, single_stream_nag_layout, BlockParts, Flux3BlockId, Flux3Dit,
    Flux3DitParts, Flux3Nag, MlpParts, PreparedTrainingForward, SampleTokens, REF_TIME_KEYS,
};
pub use pipeline::{
    flux3_driver_support, image_ids, Flux3BaseDriver, Flux3FlowMapDriver, Flux3FlowMapForward,
    ReferenceTokens, TextTokens,
};
pub use training::{
    flow_match_pair, flow_matching_loss, flow_matching_loss_and_grads,
    flow_matching_loss_and_grads_checkpointed, flow_matching_loss_checkpointed,
    flow_matching_loss_from_prediction, Flux3TrainBackend, Flux3TrainModel,
};

/// FLUX.3-specific kernel/storage extension trait over [`LayerBackend`].
///
/// Captures quantized/LoRA linear dispatch (`Flux3Linear`), optional frozen training QKV packs
/// (`ProjectionPack`), backend-owned training caches (`State`), rank-2 `layernorm_modulation`,
/// `rmsnorm_rope`, packed per-sample SDPA (+ PAG), and CFG combination semantics without erasing
/// backend-native execution paths.
pub trait Flux3Backend: LayerBackend {
    /// FLUX.3 projection handle (dense, native/affine/GGML/FP8R/NVFP4 quantized, + LoRA).
    type Flux3Linear;
    /// Precomputed RoPE cos/sin table (`(Array, Array)` on MLX, `Rope` on Candle).
    type RopeTable;
    /// Optional coalesced frozen QKV pack for training (`()` on MLX, `FrozenProjectionPack` on Candle).
    type ProjectionPack;
    /// Backend-owned per-DiT state (`()` on MLX, training caches + device freqs on Candle).
    type State;

    /// Apply projection `layer` to `x`.
    fn apply_flux3_linear(
        &self,
        layer: &Self::Flux3Linear,
        x: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Compute `(q, k, v)` from block projections, optionally reusing `pack` when prepared.
    fn apply_qkv_projections(
        &self,
        pack: Option<&Self::ProjectionPack>,
        q_proj: &Self::Flux3Linear,
        k_proj: &Self::Flux3Linear,
        v_proj: &Self::Flux3Linear,
        x: &Self::Tensor,
    ) -> Result<[Self::Tensor; 3], Self::Error> {
        let _ = pack;
        Ok([
            self.apply_flux3_linear(q_proj, x)?,
            self.apply_flux3_linear(k_proj, x)?,
            self.apply_flux3_linear(v_proj, x)?,
        ])
    }

    /// Expected incoming width of `SampleTokens::text` for the current op mode / training cache.
    fn expected_text_in_channels(&self, _state: &Self::State, cfg: &DitConfig) -> usize {
        cfg.text_in_channels
    }

    /// Project text stream tokens `x` (or consume pre-projected training cache when active).
    fn project_text_tokens(
        &self,
        _state: &Self::State,
        txt_in: &Self::Flux3Linear,
        x: &Self::Tensor,
        _device: &Self::Device,
    ) -> Result<Self::Tensor, Self::Error> {
        self.apply_flux3_linear(txt_in, x)
    }

    /// Ensure `t` resides on `device` (no-op on unified-memory MLX; device transfer on Candle).
    fn ensure_on_device(
        &self,
        t: &Self::Tensor,
        _device: &Self::Device,
    ) -> Result<Self::Tensor, Self::Error> {
        Ok(t.clone())
    }

    /// Sinusoidal timestep embedding `emb(t, 256, 10000)` in `compute` dtype with `1000 * t`
    /// formed in `compute` before the F32 sinusoid.
    fn timestep_embedding(
        &self,
        state: &Self::State,
        t: f32,
        compute: DType,
        device: &Self::Device,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Rank-2 LayerNorm (`eps = 1e-6`) + `one_matches_scale = true` modulation.
    fn layernorm_modulation(
        &self,
        x: &Self::Tensor,
        scale: &Self::Tensor,
        shift: &Self::Tensor,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Build or look up RoPE cos/sin table for `ids`.
    fn build_rope_table(
        &self,
        state: &Self::State,
        ids: &[[f32; 4]],
        axes_dim: &[usize],
        theta: f64,
        device: &Self::Device,
    ) -> Result<Self::RopeTable, Self::Error>;

    /// Per-head F32 RMSNorm + adjacent-pair RoPE (`eps = 1e-6`), honoring `OpMode::Composable`.
    fn rmsnorm_rope(
        &self,
        x: &Self::Tensor,
        scale: &Self::Tensor,
        rope: &Self::RopeTable,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Packed per-sample SDPA (and optional PAG on leading image tokens, or NAG with one
    /// [`gen_core::nag::NagLayout`] per sample bound), honoring `OpMode::Composable`. PAG and NAG
    /// are never both set.
    #[allow(clippy::too_many_arguments)]
    fn packed_attention(
        &self,
        q: &Self::Tensor,
        k: &Self::Tensor,
        v: &Self::Tensor,
        bounds: &[(usize, usize)],
        compute: DType,
        pag_image_placements: Option<&[(usize, usize)]>,
        nag: Option<(&[gen_core::nag::NagLayout], &gen_core::NagConfig)>,
    ) -> Result<Self::Tensor, Self::Error>;

    /// Expand one `[1, hidden]` modulation row over `len` tokens.
    fn expand_modulation_row(
        &self,
        row: &Self::Tensor,
        len: usize,
        hidden: usize,
    ) -> Result<Self::Tensor, Self::Error> {
        self.broadcast_to(row, &[len, hidden])
    }

    /// Execute one transformer block with backend-native activation checkpointing when supported
    /// (MLX `mlx_rs::transforms::checkpoint`), threading its hidden state, modulation, RoPE table,
    /// and any trainable adapter factors across the checkpoint boundary so intermediate
    /// activations are recomputed during backward.
    ///
    /// `run` is `'static` so functional-autodiff runtimes (MLX) can safely retain the closure for
    /// VJP recomputation after this call returns.
    ///
    /// Backends that drive checkpointing externally via segmented VJP (Candle
    /// `checkpointed_backward`) rely on [`Flux3Dit::prepare_training_forward`] and the per-block
    /// forward helpers instead; the default invokes `run` directly.
    #[allow(clippy::too_many_arguments)]
    fn checkpoint_block<F>(
        &self,
        linears: [&Self::Flux3Linear; 6],
        query_norm: &Self::Tensor,
        key_norm: &Self::Tensor,
        x: &Self::Tensor,
        rope: &Self::RopeTable,
        shift: &Self::Tensor,
        scale: &Self::Tensor,
        gate: &Self::Tensor,
        run: F,
    ) -> Result<Self::Tensor, Self::Error>
    where
        F: Fn(
                &Self,
                [&Self::Flux3Linear; 6],
                &Self::Tensor,
                &Self::Tensor,
                &Self::Tensor,
                &Self::RopeTable,
                &Self::Tensor,
                &Self::Tensor,
                &Self::Tensor,
            ) -> Result<Self::Tensor, Self::Error>
            + 'static,
    {
        run(
            self, linears, query_norm, key_norm, x, rope, shift, scale, gate,
        )
    }

    /// Combine CFG unconditional & conditional predictions preserving backend intermediate dtype rules.
    fn flux3_cfg_combine(
        &self,
        cond: &Self::Tensor,
        uncond: &Self::Tensor,
        guidance: f32,
        compute: DType,
    ) -> Result<Self::Tensor, Self::Error> {
        let cond_f32 = if self.dtype(cond)? == DType::F32 {
            cond.clone()
        } else {
            self.to_dtype(cond, DType::F32)?
        };
        let uncond_f32 = if self.dtype(uncond)? == DType::F32 {
            uncond.clone()
        } else {
            self.to_dtype(uncond, DType::F32)?
        };
        let diff = self.to_dtype(&self.sub(&cond_f32, &uncond_f32)?, compute)?;
        let diff_f32 = if compute == DType::F32 {
            diff
        } else {
            self.to_dtype(&diff, DType::F32)?
        };
        let scaled = self.to_dtype(&self.mul_f32(&diff_f32, guidance)?, compute)?;
        let scaled_f32 = if compute == DType::F32 {
            scaled
        } else {
            self.to_dtype(&scaled, DType::F32)?
        };
        self.to_dtype(&self.add(&uncond_f32, &scaled_f32)?, compute)
    }

    /// Stream early per-mode blocks (`mode`: `0=image`, `1=image_cond`, `2=text`) via backend
    /// block-stack residency (`CandleBlockStack` / `MlxBlockStack`). Returns `Ok(None)` when the
    /// DiT holds resident blocks.
    fn run_streamed_early_blocks(
        &self,
        _state: &Self::State,
        _mode: usize,
        _x: Self::Tensor,
        _run_block: impl FnMut(
            usize,
            &BlockParts<Self::Flux3Linear, Self::Tensor>,
            Self::Tensor,
        ) -> Result<Self::Tensor, Self::Error>,
    ) -> Result<Option<Self::Tensor>, Self::Error> {
        Ok(None)
    }

    /// Stream shared single-stream blocks via backend block-stack residency. Returns `Ok(None)`
    /// when the DiT holds resident blocks.
    fn run_streamed_single_blocks(
        &self,
        _state: &Self::State,
        _x: Self::Tensor,
        _run_block: impl FnMut(
            usize,
            &BlockParts<Self::Flux3Linear, Self::Tensor>,
            Self::Tensor,
        ) -> Result<Self::Tensor, Self::Error>,
    ) -> Result<Option<Self::Tensor>, Self::Error> {
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicUsize;
    use std::sync::Arc;

    use gen_backend::{
        promote_dtype, ActivationKind, AutodiffBackend, ConvLayout, DType, ExecPolicy,
        LayerBackend, NormDtype, OpMode, ParameterSet, PatchOrder, RopeDtype, RopeStyle,
        RotationAxes, TensorBackend, TrainableParam,
    };
    use gen_core::driver::conformance::{verify_driver_conformance, ConformanceCase};
    use gen_core::driver::{DriverRunState, FamilyDriver, SliceInput, StepHooks};
    use gen_core::exec_policy::{
        CancelPoint, ExecCapabilities, FuseRegion, MemoryScope, NoopExecPolicy, StreamScope,
    };
    use gen_core::{BoundaryState, CancelFlag, Error, PagConfig, Progress, Result};
    use gen_core_flux3::{DitConfig, TIMESTEP_EMBED_DIM};

    use super::*;

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct MetaTensor {
        dims: Vec<usize>,
        dtype: DType,
    }

    #[derive(Clone, Debug, Default)]
    struct MetaExec {
        inner: NoopExecPolicy,
        materializes: Arc<AtomicUsize>,
    }

    impl ExecPolicy for MetaExec {
        type Tensor = MetaTensor;
        type Error = Error;

        fn capabilities(&self) -> ExecCapabilities {
            self.inner.capabilities()
        }

        fn materialize(&self, _tensor: &MetaTensor) -> Result<()> {
            self.materializes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }

        fn materialize_all<'a>(
            &self,
            tensors: impl IntoIterator<Item = &'a MetaTensor>,
        ) -> Result<()> {
            let count = tensors.into_iter().count();
            self.materializes
                .fetch_add(count, std::sync::atomic::Ordering::Relaxed);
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
            Ok(())
        }

        fn fuse<T>(&self, region: FuseRegion, body: impl FnOnce() -> Result<T>) -> Result<T> {
            self.inner.fuse(region, body)
        }

        fn memory_scope<T>(
            &self,
            scope: MemoryScope,
            body: impl FnOnce() -> Result<T>,
        ) -> Result<T> {
            self.inner.memory_scope(scope, body)
        }

        fn cancel_point(&self, cancel: &CancelFlag, point: CancelPoint) -> Result<()> {
            self.inner.cancel_point(cancel, point)
        }

        fn stream_scope<T>(
            &self,
            scope: StreamScope,
            body: impl FnOnce() -> Result<T>,
        ) -> Result<T> {
            self.inner.stream_scope(scope, body)
        }
    }

    type PagCallLog = Arc<RefCell<Vec<(usize, Option<Vec<(usize, usize)>>)>>>;
    type BoundsLog = Arc<RefCell<Vec<Vec<(usize, usize)>>>>;
    type OpModeLog = Arc<RefCell<Vec<OpMode>>>;
    type NagCallLog = Arc<RefCell<Vec<Option<Vec<gen_core::nag::NagLayout>>>>>;

    #[derive(Clone, Default)]
    struct MetaBackend {
        mode: Cell<OpMode>,
        pag_calls: PagCallLog,
        nag_calls: NagCallLog,
        attn_bounds: BoundsLog,
        attn_modes: OpModeLog,
        materializes: Arc<AtomicUsize>,
        checkpoint_calls: Arc<AtomicUsize>,
    }

    #[derive(Clone, Copy, Debug)]
    struct MetaLinear {
        out_features: usize,
        in_features: usize,
        dtype: DType,
    }

    #[derive(Default)]
    struct MetaState {
        text_prepared: bool,
    }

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

        fn broadcast_to(&self, _t: &MetaTensor, shape: &[usize]) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: shape.to_vec(),
                dtype: _t.dtype,
            })
        }

        fn repeat(&self, t: &MetaTensor, repeats: &[usize]) -> Result<MetaTensor> {
            let dims = t.dims.iter().zip(repeats).map(|(a, b)| a * b).collect();
            Ok(MetaTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn narrow(
            &self,
            t: &MetaTensor,
            dim: usize,
            start: usize,
            len: usize,
        ) -> Result<MetaTensor> {
            if start + len > t.dims[dim] {
                return Err(Error::Msg(format!(
                    "narrow out of bounds: dim {dim} size {} vs {}..{}",
                    t.dims[dim],
                    start,
                    start + len
                )));
            }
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
            if !dims[dim].is_multiple_of(chunks) {
                return Err(Error::Msg("uneven chunk".into()));
            }
            dims[dim] /= chunks;
            Ok(vec![
                MetaTensor {
                    dims,
                    dtype: t.dtype,
                };
                chunks
            ])
        }

        fn add(&self, lhs: &MetaTensor, rhs: &MetaTensor) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: lhs.dims.clone(),
                dtype: promote_dtype(lhs.dtype, rhs.dtype),
            })
        }

        fn sub(&self, lhs: &MetaTensor, rhs: &MetaTensor) -> Result<MetaTensor> {
            self.add(lhs, rhs)
        }

        fn mul(&self, lhs: &MetaTensor, rhs: &MetaTensor) -> Result<MetaTensor> {
            self.add(lhs, rhs)
        }

        fn div(&self, lhs: &MetaTensor, rhs: &MetaTensor) -> Result<MetaTensor> {
            self.add(lhs, rhs)
        }

        fn add_f32(&self, lhs: &MetaTensor, _rhs: f32) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: lhs.dims.clone(),
                dtype: promote_dtype(lhs.dtype, DType::F32),
            })
        }

        fn mul_f32(&self, lhs: &MetaTensor, rhs: f32) -> Result<MetaTensor> {
            self.add_f32(lhs, rhs)
        }

        fn matmul(&self, lhs: &MetaTensor, rhs: &MetaTensor) -> Result<MetaTensor> {
            let mut dims = lhs.dims[..lhs.dims.len() - 1].to_vec();
            dims.push(*rhs.dims.last().unwrap());
            Ok(MetaTensor {
                dims,
                dtype: promote_dtype(lhs.dtype, rhs.dtype),
            })
        }

        fn silu(&self, x: &MetaTensor) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn activate(&self, x: &MetaTensor, _kind: ActivationKind) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn exec(&self, _device: &()) -> MetaExec {
            MetaExec {
                inner: NoopExecPolicy,
                materializes: self.materializes.clone(),
            }
        }

        fn current_op_mode(&self) -> OpMode {
            self.mode.get()
        }

        fn with_op_mode<R>(&self, mode: OpMode, f: impl FnOnce() -> R) -> R {
            struct Guard<'a>(&'a Cell<OpMode>, OpMode);
            impl Drop for Guard<'_> {
                fn drop(&mut self) {
                    self.0.set(self.1);
                }
            }
            let _guard = Guard(&self.mode, self.mode.replace(mode));
            f()
        }
    }

    impl LayerBackend for MetaBackend {
        type Linear = MetaLinear;

        fn apply_linear(&self, layer: &MetaLinear, x: &MetaTensor) -> Result<MetaTensor> {
            assert_eq!(*x.dims.last().unwrap(), layer.in_features);
            let mut dims = x.dims.clone();
            *dims.last_mut().unwrap() = layer.out_features;
            Ok(MetaTensor {
                dims,
                dtype: layer.dtype,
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
            Ok(MetaTensor {
                dims: x.dims.clone(),
                dtype: if matches!(norm_dtype, NormDtype::PromoteToF32 | NormDtype::EagerF32) {
                    DType::F32
                } else {
                    x.dtype
                },
            })
        }

        fn rms_norm(
            &self,
            x: &MetaTensor,
            _weight: Option<&MetaTensor>,
            _eps: f64,
            _norm_dtype: NormDtype,
        ) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn adaln_layer_no_affine(
            &self,
            x: &MetaTensor,
            _shift: &MetaTensor,
            _scale: &MetaTensor,
            _eps: f64,
            norm_dtype: NormDtype,
        ) -> Result<MetaTensor> {
            self.layer_norm(x, None, None, 1e-6, norm_dtype)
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
            let [b, n, c] = [x.dims[0], x.dims[1], x.dims[2]];
            Ok(MetaTensor {
                dims: vec![b, heads, n, c / heads],
                dtype: x.dtype,
            })
        }

        fn merge_heads(&self, x: &MetaTensor) -> Result<MetaTensor> {
            let [b, h, n, d] = [x.dims[0], x.dims[1], x.dims[2], x.dims[3]];
            Ok(MetaTensor {
                dims: vec![b, n, h * d],
                dtype: x.dtype,
            })
        }

        fn split_qkv(&self, qkv: &MetaTensor, heads: usize) -> Result<[MetaTensor; 3]> {
            let [b, n, c3] = [qkv.dims[0], qkv.dims[1], qkv.dims[2]];
            let t = MetaTensor {
                dims: vec![b, heads, n, c3 / (3 * heads)],
                dtype: qkv.dtype,
            };
            Ok([t.clone(), t.clone(), t])
        }

        fn split_kv(&self, kv: &MetaTensor, heads: usize) -> Result<[MetaTensor; 2]> {
            let [b, m, c2] = [kv.dims[0], kv.dims[1], kv.dims[2]];
            let t = MetaTensor {
                dims: vec![b, heads, m, c2 / (2 * heads)],
                dtype: kv.dtype,
            };
            Ok([t.clone(), t])
        }

        fn sdpa_bhsd(
            &self,
            q: &MetaTensor,
            _k: &MetaTensor,
            _v: &MetaTensor,
            _scale: Option<f64>,
            _additive_mask: Option<&MetaTensor>,
        ) -> Result<MetaTensor> {
            Ok(q.clone())
        }

        fn patchify_2d(
            &self,
            x: &MetaTensor,
            patch_size: usize,
            _order: PatchOrder,
        ) -> Result<MetaTensor> {
            let [b, c, h, w] = [x.dims[0], x.dims[1], x.dims[2], x.dims[3]];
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

    impl Flux3Backend for MetaBackend {
        type Flux3Linear = MetaLinear;
        type RopeTable = (MetaTensor, MetaTensor);
        type ProjectionPack = ();
        type State = MetaState;

        fn apply_flux3_linear(&self, layer: &MetaLinear, x: &MetaTensor) -> Result<MetaTensor> {
            self.apply_linear(layer, x)
        }

        fn expected_text_in_channels(&self, state: &MetaState, cfg: &DitConfig) -> usize {
            if self.current_op_mode() == OpMode::Composable && state.text_prepared {
                cfg.hidden
            } else {
                cfg.text_in_channels
            }
        }

        fn project_text_tokens(
            &self,
            state: &MetaState,
            txt_in: &MetaLinear,
            x: &MetaTensor,
            _device: &(),
        ) -> Result<MetaTensor> {
            if self.current_op_mode() == OpMode::Composable && state.text_prepared {
                Ok(x.clone())
            } else {
                self.apply_linear(txt_in, x)
            }
        }

        fn timestep_embedding(
            &self,
            _state: &MetaState,
            _t: f32,
            compute: DType,
            _device: &(),
        ) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: vec![1, TIMESTEP_EMBED_DIM],
                dtype: compute,
            })
        }

        fn layernorm_modulation(
            &self,
            x: &MetaTensor,
            scale: &MetaTensor,
            shift: &MetaTensor,
        ) -> Result<MetaTensor> {
            self.adaln_layer_no_affine(x, shift, scale, 1e-6, NormDtype::PromoteToF32)
        }

        fn build_rope_table(
            &self,
            _state: &MetaState,
            ids: &[[f32; 4]],
            axes_dim: &[usize],
            _theta: f64,
            _device: &(),
        ) -> Result<(MetaTensor, MetaTensor)> {
            let pairs: usize = axes_dim.iter().sum::<usize>() / 2;
            let table = MetaTensor {
                dims: vec![ids.len(), pairs],
                dtype: DType::F32,
            };
            Ok((table.clone(), table))
        }

        fn rmsnorm_rope(
            &self,
            x: &MetaTensor,
            scale: &MetaTensor,
            rope: &(MetaTensor, MetaTensor),
        ) -> Result<MetaTensor> {
            assert_eq!(rope.0.dims[0], x.dims[2]);
            assert_eq!(scale.dims[0], x.dims[3]);
            Ok(x.clone())
        }

        fn packed_attention(
            &self,
            q: &MetaTensor,
            _k: &MetaTensor,
            _v: &MetaTensor,
            bounds: &[(usize, usize)],
            compute: DType,
            pag_image_placements: Option<&[(usize, usize)]>,
            nag: Option<(&[gen_core::nag::NagLayout], &gen_core::NagConfig)>,
        ) -> Result<MetaTensor> {
            let [_b, h, n, d] = [q.dims[0], q.dims[1], q.dims[2], q.dims[3]];
            self.nag_calls
                .borrow_mut()
                .push(nag.map(|(layouts, _)| layouts.to_vec()));
            self.attn_bounds.borrow_mut().push(bounds.to_vec());
            self.attn_modes.borrow_mut().push(self.mode.get());
            self.pag_calls
                .borrow_mut()
                .push((n, pag_image_placements.map(|p| p.to_vec())));
            Ok(MetaTensor {
                dims: vec![n, h * d],
                dtype: compute,
            })
        }

        fn checkpoint_block<F>(
            &self,
            linears: [&MetaLinear; 6],
            query_norm: &MetaTensor,
            key_norm: &MetaTensor,
            x: &MetaTensor,
            rope: &(MetaTensor, MetaTensor),
            shift: &MetaTensor,
            scale: &MetaTensor,
            gate: &MetaTensor,
            run: F,
        ) -> Result<MetaTensor>
        where
            F: Fn(
                    &Self,
                    [&MetaLinear; 6],
                    &MetaTensor,
                    &MetaTensor,
                    &MetaTensor,
                    &(MetaTensor, MetaTensor),
                    &MetaTensor,
                    &MetaTensor,
                    &MetaTensor,
                ) -> Result<MetaTensor>
                + 'static,
        {
            self.checkpoint_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            run(
                self, linears, query_norm, key_norm, x, rope, shift, scale, gate,
            )
        }
    }

    impl AutodiffBackend for MetaBackend {
        type GradStore = BTreeMap<String, MetaTensor>;

        fn compute_loss_and_grads<M: ParameterSet<Self>, F>(
            &self,
            model: &mut M,
            mut loss_fn: F,
        ) -> Result<(f32, Self::GradStore)>
        where
            F: FnMut(&Self, &M) -> Result<MetaTensor>,
        {
            let orig = model.named_params();
            if orig.is_empty() {
                return Err(Error::Unsupported(
                    "meta autodiff: ParameterSet returned no trainable parameters".into(),
                ));
            }
            let loss = self.with_op_mode(OpMode::Composable, || {
                let updated: Vec<(&str, MetaTensor)> = orig
                    .iter()
                    .map(|p| (p.name.as_str(), p.tensor.clone()))
                    .collect();
                model.update_params(&updated)?;
                let loss = loss_fn(self, model)?;
                if loss.dims != [1] || loss.dtype != DType::F32 {
                    return Err(Error::Msg(format!(
                        "meta autodiff: expected scalar F32 loss [1], got {:?} {:?}",
                        loss.dims, loss.dtype
                    )));
                }
                let orig_refs: Vec<(&str, MetaTensor)> = orig
                    .iter()
                    .map(|p| (p.name.as_str(), p.tensor.clone()))
                    .collect();
                model.update_params(&orig_refs)?;
                Ok(1.0f32)
            })?;
            let grads = orig
                .into_iter()
                .map(|p| (p.name, p.tensor))
                .collect::<BTreeMap<_, _>>();
            Ok((loss, grads))
        }

        fn grad_of(
            &self,
            grads: &Self::GradStore,
            name: &str,
            _tensor: &MetaTensor,
        ) -> Result<Option<MetaTensor>> {
            Ok(grads.get(name).cloned())
        }

        fn checkpointed<F>(&self, body: F) -> Result<MetaTensor>
        where
            F: FnOnce() -> Result<MetaTensor>,
        {
            self.with_op_mode(OpMode::Composable, body)
        }
    }

    impl Flux3TrainBackend for MetaBackend {
        fn sqr(&self, x: &MetaTensor) -> Result<MetaTensor> {
            Ok(x.clone())
        }

        fn mean_all(&self, x: &MetaTensor) -> Result<MetaTensor> {
            Ok(MetaTensor {
                dims: vec![1],
                dtype: x.dtype,
            })
        }
    }

    fn tiny_cfg(flow_map: bool) -> DitConfig {
        DitConfig {
            flow_map,
            hidden: 128,
            heads: 4,
            depth: 2,
            depth_single: 2,
            mlp_ratio: 2.0,
            image_in_channels: 16,
            image_cond_in_channels: 16,
            text_in_channels: 64,
            axes_dim: vec![4, 12, 12, 4],
            theta: 2000.0,
            image_rope_scale: 0.5,
            out_modes: vec!["image".into(), "image_cond".into(), "txt".into()],
            vec_in_dim: None,
        }
    }

    fn meta_dit(backend: MetaBackend, cfg: &DitConfig, compute: DType) -> Flux3Dit<MetaBackend> {
        let h = cfg.hidden;
        let mlp_h = cfg.mlp_hidden();
        let hd = cfg.head_dim();
        let lin = |out_features, in_features| MetaLinear {
            out_features,
            in_features,
            dtype: compute,
        };
        let block = || BlockParts {
            q_proj: lin(h, h),
            k_proj: lin(h, h),
            v_proj: lin(h, h),
            mlp_in: lin(2 * mlp_h, h),
            attn_out: lin(h, h),
            mlp_out: lin(h, mlp_h),
            query_norm: MetaTensor {
                dims: vec![hd],
                dtype: DType::F32,
            },
            key_norm: MetaTensor {
                dims: vec![hd],
                dtype: DType::F32,
            },
        };
        let mlp = || MlpParts {
            in_layer: lin(h, TIMESTEP_EMBED_DIM),
            out_layer: lin(h, h),
        };
        Flux3Dit::from_parts(
            backend,
            Flux3DitParts {
                cfg: cfg.clone(),
                compute,
                device: (),
                state: MetaState::default(),
                emb_in_image: lin(h, cfg.image_in_channels),
                emb_in_image_cond: lin(h, cfg.image_cond_in_channels),
                txt_in: lin(h, cfg.text_in_channels),
                time_in: mlp(),
                ref_time_in: cfg.flow_map.then(mlp),
                early_mod: [lin(3 * h, h), lin(3 * h, h), lin(3 * h, h)],
                single_mod: [lin(3 * h, h), lin(3 * h, h), lin(3 * h, h)],
                image_blocks: (0..cfg.depth).map(|_| block()).collect(),
                image_cond_blocks: (0..cfg.depth).map(|_| block()).collect(),
                txt_blocks: (0..cfg.depth).map(|_| block()).collect(),
                single_blocks: (0..cfg.depth_single).map(|_| block()).collect(),
                final_linear: lin(cfg.image_in_channels, h),
                final_adaln: lin(2 * h, h),
            },
        )
        .unwrap()
    }

    #[test]
    fn check_ref_time_pair_enforces_both_or_neither_and_route_agreement() {
        let distilled = tiny_cfg(true);
        let base = tiny_cfg(false);
        for half in REF_TIME_KEYS {
            for cfg in [&distilled, &base] {
                let err = check_ref_time_pair(cfg, |k| k == half).unwrap_err();
                let msg = err.to_string();
                assert!(msg.contains("half a `ref_time_in` pair"), "{msg}");
                assert!(msg.contains("half") && msg.contains("ref_time_in"), "{msg}");
                assert!(!msg.contains("emb_in"), "{msg}");
            }
        }
        let err = check_ref_time_pair(&base, |k| REF_TIME_KEYS.contains(&k)).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("flow_map = false") && msg.contains("carry") && msg.contains("carries"),
            "{msg}"
        );

        let err = check_ref_time_pair(&distilled, |_| false).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("flow_map = true") && msg.contains("lack") && msg.contains("lacks"),
            "{msg}"
        );

        assert!(check_ref_time_pair(&distilled, |k| REF_TIME_KEYS.contains(&k)).unwrap());
        assert!(!check_ref_time_pair(&base, |_| false).unwrap());
    }

    #[test]
    fn flux3_dit_forward_pag_and_composable_contracts_work_weights_free() {
        let cfg = tiny_cfg(true);
        let backend = MetaBackend::default();
        let mut dit = meta_dit(backend.clone(), &cfg, DType::BF16);

        let img0 = MetaTensor {
            dims: vec![6, 16],
            dtype: DType::F32,
        };
        let img1 = MetaTensor {
            dims: vec![4, 16],
            dtype: DType::F32,
        };
        let ref0 = MetaTensor {
            dims: vec![3, 16],
            dtype: DType::BF16,
        };
        let txt0 = MetaTensor {
            dims: vec![5, 64],
            dtype: DType::BF16,
        };
        let txt1 = MetaTensor {
            dims: vec![5, 64],
            dtype: DType::BF16,
        };
        let ids6 = vec![[0.0; 4]; 6];
        let ids4 = vec![[0.0; 4]; 4];
        let ids3 = vec![[0.0; 4]; 3];
        let ids5 = vec![[0.0; 4]; 5];

        let samples = [
            SampleTokens {
                text: &txt0,
                text_ids: &ids5,
                image: &img0,
                image_ids: &ids6,
                image_cond: Some((&ref0, &ids3)),
                timestep: 1.0,
                target_timestep: Some(0.5),
            },
            SampleTokens {
                text: &txt1,
                text_ids: &ids5,
                image: &img1,
                image_ids: &ids4,
                image_cond: None,
                timestep: 0.75,
                target_timestep: Some(0.25),
            },
        ];

        // Layer 1 is early image_blocks[1], layer 2 (depth=2) is single_blocks[0].
        let out = dit.forward_pag(&samples, Some(&[1, 2])).unwrap();
        assert_eq!(out.dims, vec![10, 16]);
        assert_eq!(out.dtype, DType::BF16);

        // Verify exact PAG call placements:
        // Stream 0 image has 2 blocks -> call 0 unperturbed, call 1 perturbed with [(0, 6), (6, 10)]
        // Stream 1 image_cond has 2 blocks -> unperturbed
        // Stream 2 text has 2 blocks -> unperturbed
        // Single stream has 2 blocks -> call 6 perturbed with [(0, 6), (14, 18)], call 7 unperturbed
        let pag_log = backend.pag_calls.borrow();
        assert_eq!(pag_log.len(), 8);
        assert_eq!(pag_log[0], (10, None));
        assert_eq!(pag_log[1], (10, Some(vec![(0, 6), (6, 10)])));
        assert_eq!(pag_log[2], (3, None));
        assert_eq!(pag_log[6], (23, Some(vec![(0, 6), (14, 18)])));
        assert_eq!(pag_log[7], (23, None));

        // Verify OpMode::Composable prepared-text contract uses single DiT graph cleanly.
        dit.backend_state_mut().text_prepared = true;
        let prep_txt = MetaTensor {
            dims: vec![5, cfg.hidden],
            dtype: DType::BF16,
        };
        let base_cfg = tiny_cfg(false);
        let mut base_dit = meta_dit(MetaBackend::default(), &base_cfg, DType::BF16);
        base_dit.backend_state_mut().text_prepared = true;
        let comp_sample = SampleTokens {
            text: &prep_txt,
            text_ids: &ids5,
            image: &img0,
            image_ids: &ids6,
            image_cond: None,
            timestep: 0.5,
            target_timestep: None,
        };
        assert!(base_dit.forward(&[comp_sample]).is_err());
        let comp_out = base_dit
            .backend()
            .with_op_mode(OpMode::Composable, || {
                base_dit.forward(&[SampleTokens {
                    text: &prep_txt,
                    text_ids: &ids5,
                    image: &img0,
                    image_ids: &ids6,
                    image_cond: None,
                    timestep: 0.5,
                    target_timestep: None,
                }])
            })
            .unwrap();
        assert_eq!(comp_out.dims, vec![6, 16]);
    }

    #[test]
    fn flux3_nag_guides_only_single_stream_image_rows_with_one_layout_per_sample() {
        use gen_core::nag::{NagLayout, NagSpan};
        let cfg = tiny_cfg(true);
        let backend = MetaBackend::default();
        let dit = meta_dit(backend.clone(), &cfg, DType::BF16);
        let tensor = |rows: usize, width: usize| MetaTensor {
            dims: vec![rows, width],
            dtype: DType::BF16,
        };
        let (img0, img1, ref0) = (tensor(6, 16), tensor(4, 16), tensor(3, 16));
        let (txt0, txt1, neg0, neg1) = (tensor(5, 64), tensor(5, 64), tensor(2, 64), tensor(3, 64));
        let ids = |n: usize| vec![[0.0f32; 4]; n];
        let (ids6, ids4, ids3, ids5, ids2) = (ids(6), ids(4), ids(3), ids(5), ids(2));
        let samples = [
            SampleTokens {
                text: &txt0,
                text_ids: &ids5,
                image: &img0,
                image_ids: &ids6,
                image_cond: Some((&ref0, &ids3)),
                timestep: 1.0,
                target_timestep: Some(0.5),
            },
            SampleTokens {
                text: &txt1,
                text_ids: &ids5,
                image: &img1,
                image_ids: &ids4,
                image_cond: None,
                timestep: 0.75,
                target_timestep: Some(0.25),
            },
        ];
        let negatives = [
            TextTokens {
                tokens: &neg0,
                ids: &ids2,
            },
            TextTokens {
                tokens: &neg1,
                ids: &ids3,
            },
        ];
        let config = gen_core::NagConfig {
            negative_prompt: "blurry".into(),
            ..Default::default()
        };
        let nag = Flux3Nag {
            negatives: &negatives,
            config: &config,
        };
        let out = dit.forward_guided(&samples, None, Some(nag)).unwrap();
        // Only the image rows leave the DiT.
        assert_eq!(out.dims, vec![10, 16]);

        // Early per-mode blocks are never guided; the negative captions are extra text prompts,
        // one bound per prompt: [pos0, pos1, neg0, neg1].
        let bounds = backend.attn_bounds.borrow();
        let nag_log = backend.nag_calls.borrow();
        assert_eq!(nag_log.len(), 8);
        for call in 0..6 {
            assert!(nag_log[call].is_none(), "early call {call}");
        }
        assert_eq!(bounds[4], vec![(0, 5), (5, 10), (10, 12), (12, 15)]);
        // Single stream: per sample [image, image_cond, text, negative text] in one bound.
        assert_eq!(bounds[6], vec![(0, 16), (16, 28)]);
        let want = vec![
            NagLayout::joint([
                NagSpan::target(6),
                NagSpan::shared(3),
                NagSpan::positive(5),
                NagSpan::negative(2),
            ])
            .unwrap(),
            NagLayout::joint([
                NagSpan::target(4),
                NagSpan::positive(5),
                NagSpan::negative(3),
            ])
            .unwrap(),
        ];
        for call in 6..8 {
            assert_eq!(nag_log[call].as_ref(), Some(&want), "single call {call}");
        }
        assert_eq!(want[0].target_rows(), 6);
        assert_eq!(
            single_stream_nag_layout(6, 3, 5, 2)
                .unwrap()
                .branch_shapes(),
            [(14, 14), (8, 11)]
        );

        // NAG off leaves the forward unchanged: no layouts anywhere.
        drop(nag_log);
        drop(bounds);
        backend.nag_calls.borrow_mut().clear();
        dit.forward_guided(&samples, None, None).unwrap();
        assert!(backend.nag_calls.borrow().iter().all(Option::is_none));
        // NAG refuses active PAG and a missing negative caption.
        assert!(dit.forward_guided(&samples, Some(&[2]), Some(nag)).is_err());
        let short = Flux3Nag {
            negatives: &negatives[..1],
            config: &config,
        };
        assert!(dit.forward_guided(&samples, None, Some(short)).is_err());
    }

    struct MetaFlowForward;

    impl Flux3FlowMapForward<MetaTensor> for MetaFlowForward {
        type Error = Error;

        fn forward_pag(
            &self,
            x: &MetaTensor,
            _timestep: f32,
            target_timestep: Option<f32>,
            _pag_layers: Option<&[u32]>,
        ) -> Result<MetaTensor> {
            assert!(target_timestep.is_some());
            Ok(MetaTensor {
                dims: x.dims.clone(),
                dtype: DType::BF16,
            })
        }
    }

    #[test]
    fn flux3_flow_map_driver_conformance_and_pag_work_weights_free() {
        let schedule = gen_core_flux3::flow_map_schedule(4, gen_core_flux3::DEFAULT_ALPHA).unwrap();
        let sched_clone = schedule.clone();
        let backend = MetaBackend::default();
        let report = verify_driver_conformance(ConformanceCase {
            total_steps: 4,
            split_at: 2,
            seed: 11,
            base_geometry: (64, 64),
            alt_geometry: (128, 128),
            make_driver: move || {
                Box::new(
                    Flux3FlowMapDriver::new(
                        backend.clone(),
                        "flux3_flow_map_meta",
                        &sched_clone,
                        DType::BF16,
                        None,
                        MetaFlowForward,
                    )
                    .unwrap(),
                )
            },
            make_initial: || MetaTensor {
                dims: vec![4, 16],
                dtype: DType::F32,
            },
            latents_equal: |a, b| a == b,
        })
        .unwrap();
        assert!(report.verified_inert_split);
        assert!(report.verified_cancellation);

        // Verify PAG step emits extra trajectory evaluations + materializations and progresses 1..=4.
        let pag = gen_core_flux3::flux3_pag_capability(true)
            .resolve(Some(&PagConfig {
                scale: 1.5,
                ..Default::default()
            }))
            .unwrap();
        let pag_backend = MetaBackend::default();
        let driver = Flux3FlowMapDriver::new(
            pag_backend.clone(),
            "flux3_flow_map_meta_pag",
            &schedule,
            DType::BF16,
            Some(pag),
            MetaFlowForward,
        )
        .unwrap();
        let mut state = DriverRunState::new();
        let mut ticks = Vec::new();
        let mut on_progress = |p: Progress| ticks.push(p);
        let mut hooks = StepHooks::new(&mut on_progress);
        let cancel = CancelFlag::default();
        let out = driver
            .run_slice(
                SliceInput::full_trajectory(
                    MetaTensor {
                        dims: vec![4, 16],
                        dtype: DType::F32,
                    },
                    4,
                    7,
                    &cancel,
                ),
                &mut state,
                &mut hooks,
            )
            .unwrap();
        let BoundaryState::XSigma(out) = out else {
            panic!("expected XSigma");
        };
        assert_eq!(out.dtype, DType::F32);
        assert_eq!(ticks.len(), 4);
        assert!(
            pag_backend
                .materializes
                .load(std::sync::atomic::Ordering::Relaxed)
                >= 4
        );
    }

    #[test]
    fn denoise_base_refuses_flow_map_and_negative_or_nan_guidance() {
        let flow = meta_dit(MetaBackend::default(), &tiny_cfg(true), DType::BF16);
        let base = meta_dit(MetaBackend::default(), &tiny_cfg(false), DType::BF16);
        let cancel = CancelFlag::default();
        let txt = MetaTensor {
            dims: vec![2, 64],
            dtype: DType::BF16,
        };
        let z = MetaTensor {
            dims: vec![4, 16],
            dtype: DType::F32,
        };
        let ids2 = [[0.0; 4]; 2];
        let ids4 = [[0.0; 4]; 4];
        let sched = [1.0, 0.5, 0.0];

        assert!(pipeline::denoise_base_with_references_pag(
            &flow,
            "base",
            TextTokens {
                tokens: &txt,
                ids: &ids2
            },
            None,
            &z,
            &ids4,
            &sched,
            3.5,
            None,
            None,
            &cancel,
            |_| {},
        )
        .is_err());

        for bad in [-0.1_f32, f32::NAN, f32::INFINITY] {
            assert!(pipeline::denoise_base_with_references_pag(
                &base,
                "base",
                TextTokens {
                    tokens: &txt,
                    ids: &ids2
                },
                Some(TextTokens {
                    tokens: &txt,
                    ids: &ids2
                }),
                &z,
                &ids4,
                &sched,
                bad,
                None,
                None,
                &cancel,
                |_| {},
            )
            .is_err());
        }

        // Negative conditioning omitted while guidance != 1.0 + PAG -> typed refusal.
        assert!(pipeline::denoise_base_with_references_pag(
            &base,
            "base",
            TextTokens {
                tokens: &txt,
                ids: &ids2
            },
            None,
            &z,
            &ids4,
            &sched,
            3.5,
            None,
            None,
            &cancel,
            |_| {},
        )
        .is_err());
    }

    struct MetaTrainModel {
        dit: Flux3Dit<MetaBackend>,
        updates_seen: Vec<Vec<String>>,
    }

    impl ParameterSet<MetaBackend> for MetaTrainModel {
        fn named_params(&self) -> Vec<TrainableParam<MetaTensor>> {
            vec![
                TrainableParam {
                    name: "content_mode_blocks.image.0.q_proj.lora_A.weight".into(),
                    tensor: MetaTensor {
                        dims: vec![4, 128],
                        dtype: DType::F32,
                    },
                },
                TrainableParam {
                    name: "content_mode_blocks.image.0.q_proj.lora_B.weight".into(),
                    tensor: MetaTensor {
                        dims: vec![128, 4],
                        dtype: DType::F32,
                    },
                },
            ]
        }

        fn update_params(&mut self, updates: &[(&str, MetaTensor)]) -> Result<()> {
            self.updates_seen
                .push(updates.iter().map(|(k, _)| (*k).to_string()).collect());
            Ok(())
        }
    }

    impl Flux3TrainModel<MetaBackend> for MetaTrainModel {
        fn dit(&self) -> &Flux3Dit<MetaBackend> {
            &self.dit
        }
    }

    #[test]
    fn training_forward_and_loss_contract_uses_composable_mode_and_refuses_invalid_inputs() {
        let backend = MetaBackend::default();
        let base_cfg = tiny_cfg(false);
        let dit = meta_dit(backend.clone(), &base_cfg, DType::BF16);
        let flow_dit = meta_dit(backend.clone(), &tiny_cfg(true), DType::BF16);

        let clean = MetaTensor {
            dims: vec![6, 16],
            dtype: DType::F32,
        };
        let noise = MetaTensor {
            dims: vec![6, 16],
            dtype: DType::F32,
        };
        let bad_shape = MetaTensor {
            dims: vec![4, 16],
            dtype: DType::F32,
        };
        assert!(training::flow_match_pair(&backend, &clean, &bad_shape, 0.5).is_err());
        assert!(training::flow_match_pair(&backend, &clean, &noise, f32::NAN).is_err());
        let (x_t, target) = training::flow_match_pair(&backend, &clean, &noise, 0.5).unwrap();
        assert_eq!(x_t.dims, vec![6, 16]);
        assert_eq!(target.dims, vec![6, 16]);

        let txt = MetaTensor {
            dims: vec![3, 64],
            dtype: DType::BF16,
        };
        let ids_txt = vec![[0.0; 4]; 3];
        let ids_img = vec![[0.0; 4]; 6];
        let sample = [SampleTokens {
            text: &txt,
            text_ids: &ids_txt,
            image: &x_t,
            image_ids: &ids_img,
            image_cond: None,
            timestep: 0.5,
            target_timestep: None,
        }];

        // Inference `forward` stays Fused; `forward_training` enters `OpMode::Composable` and restores.
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
        let _pred = dit.forward(&sample).unwrap();
        let attn_count_after_infer = backend.attn_modes.borrow().len();
        assert!(backend
            .attn_modes
            .borrow()
            .iter()
            .all(|&m| m == OpMode::Fused));

        let _pred_train = dit.forward_training(&sample).unwrap();
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
        let modes = backend.attn_modes.borrow();
        assert!(modes.len() > attn_count_after_infer);
        assert!(modes[attn_count_after_infer..]
            .iter()
            .all(|&m| m == OpMode::Composable));
        drop(modes);

        // Flow-map checkpoints cannot be trained.
        assert!(flow_dit.forward_training(&sample).is_err());
        assert_eq!(backend.current_op_mode(), OpMode::Fused);

        // Loss contract checks.
        for bad_weight in [-0.5_f32, f32::NAN, f32::INFINITY] {
            assert!(training::flow_matching_loss(&dit, &sample, &target, bad_weight).is_err());
        }
        assert!(training::flow_matching_loss(&dit, &sample, &bad_shape, 1.0).is_err());
        let loss_tensor = training::flow_matching_loss(&dit, &sample, &target, 1.0).unwrap();
        assert_eq!(loss_tensor.dims, vec![1]);
        assert_eq!(loss_tensor.dtype, DType::F32);

        // Full generic loss_and_grads seam passes ParameterSet updates and retrieves grads.
        let mut model = MetaTrainModel {
            dit,
            updates_seen: Vec::new(),
        };
        assert!(training::flow_matching_loss_and_grads(
            &backend, &mut model, &sample, &target, -1.0
        )
        .is_err());
        let (scalar_loss, grads) =
            training::flow_matching_loss_and_grads(&backend, &mut model, &sample, &target, 1.0)
                .unwrap();
        assert_eq!(scalar_loss, 1.0);
        // Forward substitution + post-step restore both visited update_params.
        assert_eq!(model.updates_seen.len(), 2);
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
        let a_grad = backend
            .grad_of(
                &grads,
                "content_mode_blocks.image.0.q_proj.lora_A.weight",
                &clean,
            )
            .unwrap()
            .expect("lora_A grad present");
        assert_eq!(a_grad.dims, vec![4, 128]);
    }

    #[test]
    fn checkpointed_training_forward_visits_every_active_block_and_matches_uncheckpointed_shapes() {
        let backend = MetaBackend::default();
        let base_cfg = tiny_cfg(false);
        let dit = meta_dit(backend.clone(), &base_cfg, DType::BF16);
        let flow_dit = meta_dit(backend.clone(), &tiny_cfg(true), DType::BF16);

        let img = MetaTensor {
            dims: vec![6, 16],
            dtype: DType::F32,
        };
        let cond = MetaTensor {
            dims: vec![6, 16],
            dtype: DType::F32,
        };
        let txt = MetaTensor {
            dims: vec![3, 64],
            dtype: DType::BF16,
        };
        let target = MetaTensor {
            dims: vec![6, 16],
            dtype: DType::F32,
        };
        let ids_img = vec![[0.0; 4]; 6];
        let ids_cond = vec![[0.0, 0.0, 0.0, -1.0]; 6];
        let ids_txt = vec![[0.0; 4]; 3];

        // Captioned (2 active modes: image + text).
        let captioned = [SampleTokens {
            text: &txt,
            text_ids: &ids_txt,
            image: &img,
            image_ids: &ids_img,
            image_cond: None,
            timestep: 0.5,
            target_timestep: None,
        }];
        let plain = dit.forward_training(&captioned).unwrap();
        assert_eq!(
            backend
                .checkpoint_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            0
        );
        let ckpt = dit.forward_training_checkpointed(&captioned).unwrap();
        assert_eq!(ckpt, plain);
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
        assert_eq!(
            backend
                .checkpoint_calls
                .load(std::sync::atomic::Ordering::Relaxed),
            2 * base_cfg.depth + base_cfg.depth_single
        );

        // PairedEdit (3 active modes: image + image_cond + text).
        let edit = [SampleTokens {
            text: &txt,
            text_ids: &ids_txt,
            image: &img,
            image_ids: &ids_img,
            image_cond: Some((&cond, &ids_cond)),
            timestep: 0.5,
            target_timestep: None,
        }];
        let before_edit = backend
            .checkpoint_calls
            .load(std::sync::atomic::Ordering::Relaxed);
        let plain_edit = dit.forward_training(&edit).unwrap();
        let ckpt_edit = dit.forward_training_checkpointed(&edit).unwrap();
        assert_eq!(ckpt_edit, plain_edit);
        assert_eq!(
            backend
                .checkpoint_calls
                .load(std::sync::atomic::Ordering::Relaxed)
                - before_edit,
            3 * base_cfg.depth + base_cfg.depth_single
        );

        // PreparedTrainingForward step-by-step seam (Candle's segmented VJP driver).
        let staged = backend
            .with_op_mode(OpMode::Composable, || {
                let prepared = dit.prepare_training_forward(&edit)?;
                assert_eq!(prepared.active_modes(), &[0, 1, 2]);
                assert_eq!(prepared.total_image_tokens(), 6);
                let mut streams = prepared.initial_streams().to_vec();
                for (slot, &mode) in prepared.active_modes().iter().enumerate() {
                    for b_idx in 0..base_cfg.depth {
                        streams[slot] =
                            dit.forward_early_block(&prepared, mode, b_idx, &streams[slot])?;
                    }
                }
                let mut h = prepared.merge_streams(dit.backend(), &streams)?;
                for b_idx in 0..base_cfg.depth_single {
                    h = dit.forward_single_block(&prepared, b_idx, &h)?;
                }
                dit.forward_final_layer(&prepared, &h)
            })
            .unwrap();
        assert_eq!(staged, plain_edit);

        // Checkpointed loss_and_grads seam restores OpMode::Fused and rejects flow-map.
        let mut model = MetaTrainModel {
            dit,
            updates_seen: Vec::new(),
        };
        let (loss_val, _) = training::flow_matching_loss_and_grads_checkpointed(
            &backend, &mut model, &edit, &target, 1.0,
        )
        .unwrap();
        assert_eq!(loss_val, 1.0);
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
        assert!(flow_dit.forward_training_checkpointed(&captioned).is_err());
        assert!(flow_dit.prepare_training_forward(&captioned).is_err());
    }
}
