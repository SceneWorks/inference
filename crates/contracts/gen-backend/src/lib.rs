//! # gen-backend
//!
//! Zero-tensor-dependency layer-level backend trait contract (`SGA DEC-1c`, `BACK-4`, `BACK-5`)
//! bridging [`gen_core`] contracts and backend-generic model crates (e.g., `gen-model-supra2`).
//!
//! Model graphs written against [`TensorBackend`] and [`LayerBackend`] run once across MLX and
//! Candle while preserving each backend's exact kernels, precision rules, execution policy, and
//! [`OpMode`] semantics (`Fused` for inference, `Composable` for autodiff training).

pub mod dtype;
pub mod layers;
pub mod tensor;
pub mod train;

pub use dtype::{promote_dtype, DType};
pub use gen_core::attention_budget::AttentionPlan;
pub use gen_core::exec_policy::{ExecPolicy, FuseRegion};
pub use gen_core::layer_kit::{
    ActivationKind, ConvLayout, NormDtype, PatchOrder, QkNormPlacement, QkvPart, RopeDtype,
    RopeStyle, RotationAxes, SinusoidSpec,
};
pub use gen_core::nag::AttnNag;
pub use gen_core::op_mode::OpMode;
pub use layers::LayerBackend;
pub use tensor::TensorBackend;
pub use train::{AutodiffBackend, ParameterSet, TrainableParam};

/// Delegate [`TensorBackend`] for a local newtype wrapping an existing [`TensorBackend`].
///
/// Used alongside [`delegate_layer_backend!`] when a family crate defines a local extension trait
/// (orphan rule) over `MlxLayerBackend` / `CandleLayerBackend`.
#[macro_export]
macro_rules! delegate_tensor_backend {
    ($outer:ty => $inner:ty) => {
        $crate::delegate_tensor_backend!($outer => $inner, 0);
    };
    ($outer:ty => $inner:ty, $field:tt) => {
        impl $crate::TensorBackend for $outer {
            type Tensor = <$inner as $crate::TensorBackend>::Tensor;
            type Device = <$inner as $crate::TensorBackend>::Device;
            type Error = <$inner as $crate::TensorBackend>::Error;
            type Exec = <$inner as $crate::TensorBackend>::Exec;

            #[inline]
            fn tensor_from_f32(
                &self,
                data: &[f32],
                shape: &[usize],
                device: &Self::Device,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::tensor_from_f32(&self.$field, data, shape, device)
            }

            #[inline]
            fn zeros(
                &self,
                shape: &[usize],
                dtype: $crate::DType,
                device: &Self::Device,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::zeros(&self.$field, shape, dtype, device)
            }

            #[inline]
            fn ones(
                &self,
                shape: &[usize],
                dtype: $crate::DType,
                device: &Self::Device,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::ones(&self.$field, shape, dtype, device)
            }

            #[inline]
            fn dims(
                &self,
                t: &Self::Tensor,
            ) -> ::core::result::Result<::std::vec::Vec<usize>, Self::Error> {
                <$inner as $crate::TensorBackend>::dims(&self.$field, t)
            }

            #[inline]
            fn rank(&self, t: &Self::Tensor) -> ::core::result::Result<usize, Self::Error> {
                <$inner as $crate::TensorBackend>::rank(&self.$field, t)
            }

            #[inline]
            fn dtype(
                &self,
                t: &Self::Tensor,
            ) -> ::core::result::Result<$crate::DType, Self::Error> {
                <$inner as $crate::TensorBackend>::dtype(&self.$field, t)
            }

            #[inline]
            fn device(
                &self,
                t: &Self::Tensor,
            ) -> ::core::result::Result<Self::Device, Self::Error> {
                <$inner as $crate::TensorBackend>::device(&self.$field, t)
            }

            #[inline]
            fn to_dtype(
                &self,
                t: &Self::Tensor,
                dtype: $crate::DType,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::to_dtype(&self.$field, t, dtype)
            }

            #[inline]
            fn reshape(
                &self,
                t: &Self::Tensor,
                shape: &[usize],
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::reshape(&self.$field, t, shape)
            }

            #[inline]
            fn transpose(
                &self,
                t: &Self::Tensor,
                dim0: usize,
                dim1: usize,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::transpose(&self.$field, t, dim0, dim1)
            }

            #[inline]
            fn permute(
                &self,
                t: &Self::Tensor,
                dims: &[usize],
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::permute(&self.$field, t, dims)
            }

            #[inline]
            fn unsqueeze(
                &self,
                t: &Self::Tensor,
                dim: usize,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::unsqueeze(&self.$field, t, dim)
            }

            #[inline]
            fn squeeze(
                &self,
                t: &Self::Tensor,
                dim: usize,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::squeeze(&self.$field, t, dim)
            }

            #[inline]
            fn contiguous(
                &self,
                t: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::contiguous(&self.$field, t)
            }

            #[inline]
            fn broadcast_to(
                &self,
                t: &Self::Tensor,
                shape: &[usize],
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::broadcast_to(&self.$field, t, shape)
            }

            #[inline]
            fn repeat(
                &self,
                t: &Self::Tensor,
                repeats: &[usize],
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::repeat(&self.$field, t, repeats)
            }

            #[inline]
            fn narrow(
                &self,
                t: &Self::Tensor,
                dim: usize,
                start: usize,
                len: usize,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::narrow(&self.$field, t, dim, start, len)
            }

            #[inline]
            fn cat(
                &self,
                tensors: &[&Self::Tensor],
                dim: usize,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::cat(&self.$field, tensors, dim)
            }

            #[inline]
            fn chunk(
                &self,
                t: &Self::Tensor,
                chunks: usize,
                dim: usize,
            ) -> ::core::result::Result<::std::vec::Vec<Self::Tensor>, Self::Error> {
                <$inner as $crate::TensorBackend>::chunk(&self.$field, t, chunks, dim)
            }

            #[inline]
            fn split_two(
                &self,
                t: &Self::Tensor,
                dim: usize,
            ) -> ::core::result::Result<[Self::Tensor; 2], Self::Error> {
                <$inner as $crate::TensorBackend>::split_two(&self.$field, t, dim)
            }

            #[inline]
            fn add(
                &self,
                lhs: &Self::Tensor,
                rhs: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::add(&self.$field, lhs, rhs)
            }

            #[inline]
            fn sub(
                &self,
                lhs: &Self::Tensor,
                rhs: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::sub(&self.$field, lhs, rhs)
            }

            #[inline]
            fn mul(
                &self,
                lhs: &Self::Tensor,
                rhs: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::mul(&self.$field, lhs, rhs)
            }

            #[inline]
            fn div(
                &self,
                lhs: &Self::Tensor,
                rhs: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::div(&self.$field, lhs, rhs)
            }

            #[inline]
            fn add_f32(
                &self,
                lhs: &Self::Tensor,
                rhs: f32,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::add_f32(&self.$field, lhs, rhs)
            }

            #[inline]
            fn mul_f32(
                &self,
                lhs: &Self::Tensor,
                rhs: f32,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::mul_f32(&self.$field, lhs, rhs)
            }

            #[inline]
            fn matmul(
                &self,
                lhs: &Self::Tensor,
                rhs: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::matmul(&self.$field, lhs, rhs)
            }

            #[inline]
            fn silu(&self, x: &Self::Tensor) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::silu(&self.$field, x)
            }

            #[inline]
            fn activate(
                &self,
                x: &Self::Tensor,
                kind: $crate::ActivationKind,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::activate(&self.$field, x, kind)
            }

            #[inline]
            fn cfg_combine(
                &self,
                cond: &Self::Tensor,
                uncond: &Self::Tensor,
                guidance: f32,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::TensorBackend>::cfg_combine(&self.$field, cond, uncond, guidance)
            }

            #[inline]
            fn exec(&self, device: &Self::Device) -> Self::Exec {
                <$inner as $crate::TensorBackend>::exec(&self.$field, device)
            }

            #[inline]
            fn current_op_mode(&self) -> $crate::OpMode {
                <$inner as $crate::TensorBackend>::current_op_mode(&self.$field)
            }

            #[inline]
            fn with_op_mode<R>(&self, mode: $crate::OpMode, f: impl FnOnce() -> R) -> R {
                <$inner as $crate::TensorBackend>::with_op_mode(&self.$field, mode, f)
            }
        }
    };
}

/// Delegate both [`TensorBackend`] and [`LayerBackend`] for a local newtype wrapping an existing
/// [`LayerBackend`].
#[macro_export]
macro_rules! delegate_layer_backend {
    ($outer:ty => $inner:ty) => {
        $crate::delegate_layer_backend!($outer => $inner, 0);
    };
    ($outer:ty => $inner:ty, $field:tt) => {
        $crate::delegate_tensor_backend!($outer => $inner, $field);

        impl $crate::LayerBackend for $outer {
            type Linear = <$inner as $crate::LayerBackend>::Linear;

            #[inline]
            fn apply_linear(
                &self,
                layer: &Self::Linear,
                x: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::apply_linear(&self.$field, layer, x)
            }

            #[inline]
            fn layer_norm(
                &self,
                x: &Self::Tensor,
                weight: Option<&Self::Tensor>,
                bias: Option<&Self::Tensor>,
                eps: f64,
                norm_dtype: $crate::NormDtype,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::layer_norm(&self.$field, x, weight, bias, eps, norm_dtype)
            }

            #[inline]
            fn layer_norm_no_affine(
                &self,
                x: &Self::Tensor,
                eps: f64,
                norm_dtype: $crate::NormDtype,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::layer_norm_no_affine(&self.$field, x, eps, norm_dtype)
            }

            #[inline]
            fn rms_norm(
                &self,
                x: &Self::Tensor,
                weight: Option<&Self::Tensor>,
                eps: f64,
                norm_dtype: $crate::NormDtype,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::rms_norm(&self.$field, x, weight, eps, norm_dtype)
            }

            #[inline]
            fn modulation_project(
                &self,
                proj: &Self::Linear,
                emb: &Self::Tensor,
                chunks: usize,
            ) -> ::core::result::Result<::std::vec::Vec<Self::Tensor>, Self::Error> {
                <$inner as $crate::LayerBackend>::modulation_project(&self.$field, proj, emb, chunks)
            }

            #[inline]
            fn adaln_layer_no_affine(
                &self,
                x: &Self::Tensor,
                shift: &Self::Tensor,
                scale: &Self::Tensor,
                eps: f64,
                norm_dtype: $crate::NormDtype,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::adaln_layer_no_affine(
                    &self.$field,
                    x,
                    shift,
                    scale,
                    eps,
                    norm_dtype,
                )
            }

            #[inline]
            fn adaln_rms_no_affine(
                &self,
                x: &Self::Tensor,
                shift: &Self::Tensor,
                scale: &Self::Tensor,
                eps: f64,
                norm_dtype: $crate::NormDtype,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::adaln_rms_no_affine(
                    &self.$field,
                    x,
                    shift,
                    scale,
                    eps,
                    norm_dtype,
                )
            }

            #[inline]
            fn modulate_affine(
                &self,
                x: &Self::Tensor,
                shift: &Self::Tensor,
                scale: &Self::Tensor,
                one_matches_scale: bool,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::modulate_affine(
                    &self.$field,
                    x,
                    shift,
                    scale,
                    one_matches_scale,
                )
            }

            #[inline]
            fn gated_residual(
                &self,
                residual: &Self::Tensor,
                gate: &Self::Tensor,
                y: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::gated_residual(&self.$field, residual, gate, y)
            }

            #[inline]
            fn split_heads(
                &self,
                x: &Self::Tensor,
                heads: usize,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::split_heads(&self.$field, x, heads)
            }

            #[inline]
            fn merge_heads(
                &self,
                x: &Self::Tensor,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::merge_heads(&self.$field, x)
            }

            #[inline]
            fn split_qkv(
                &self,
                qkv: &Self::Tensor,
                heads: usize,
            ) -> ::core::result::Result<[Self::Tensor; 3], Self::Error> {
                <$inner as $crate::LayerBackend>::split_qkv(&self.$field, qkv, heads)
            }

            #[inline]
            fn split_kv(
                &self,
                kv: &Self::Tensor,
                heads: usize,
            ) -> ::core::result::Result<[Self::Tensor; 2], Self::Error> {
                <$inner as $crate::LayerBackend>::split_kv(&self.$field, kv, heads)
            }

            #[inline]
            fn sdpa_bhsd(
                &self,
                q: &Self::Tensor,
                k: &Self::Tensor,
                v: &Self::Tensor,
                scale: Option<f64>,
                additive_mask: Option<&Self::Tensor>,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::sdpa_bhsd(
                    &self.$field,
                    q,
                    k,
                    v,
                    scale,
                    additive_mask,
                )
            }

            #[inline]
            fn sdpa_bhsd_nag(
                &self,
                q: &Self::Tensor,
                k: &Self::Tensor,
                v: &Self::Tensor,
                scale: Option<f64>,
                additive_mask: Option<&Self::Tensor>,
                nag: $crate::AttnNag<'_>,
                plan: $crate::AttentionPlan<'_>,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::sdpa_bhsd_nag(
                    &self.$field,
                    q,
                    k,
                    v,
                    scale,
                    additive_mask,
                    nag,
                    plan,
                )
            }

            #[inline]
            fn feed_forward(
                &self,
                up: &Self::Linear,
                down: &Self::Linear,
                x: &Self::Tensor,
                act: $crate::ActivationKind,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::feed_forward(&self.$field, up, down, x, act)
            }

            #[inline]
            fn patchify_2d(
                &self,
                x: &Self::Tensor,
                patch_size: usize,
                order: $crate::PatchOrder,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::patchify_2d(&self.$field, x, patch_size, order)
            }

            #[inline]
            fn unpatchify_2d(
                &self,
                tokens: &Self::Tensor,
                h_patches: usize,
                w_patches: usize,
                patch_size: usize,
                channels: usize,
                order: $crate::PatchOrder,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::unpatchify_2d(
                    &self.$field,
                    tokens,
                    h_patches,
                    w_patches,
                    patch_size,
                    channels,
                    order,
                )
            }

            #[inline]
            fn conv2d(
                &self,
                x: &Self::Tensor,
                weight: &Self::Tensor,
                bias: Option<&Self::Tensor>,
                stride: usize,
                padding: usize,
                layout: $crate::ConvLayout,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::conv2d(
                    &self.$field,
                    x,
                    weight,
                    bias,
                    stride,
                    padding,
                    layout,
                )
            }

            #[inline]
            fn apply_rope(
                &self,
                x: &Self::Tensor,
                cos: &Self::Tensor,
                sin: &Self::Tensor,
                style: $crate::RopeStyle,
                axes: $crate::RotationAxes,
                rot_dims: Option<usize>,
                dtype: $crate::RopeDtype,
            ) -> ::core::result::Result<Self::Tensor, Self::Error> {
                <$inner as $crate::LayerBackend>::apply_rope(
                    &self.$field,
                    x,
                    cos,
                    sin,
                    style,
                    axes,
                    rot_dims,
                    dtype,
                )
            }
        }
    };
}

/// Delegate [`AutodiffBackend`] for a local newtype wrapping an existing [`AutodiffBackend`].
///
/// Expands in the crate defining `$outer` (where `$outer`'s `Tensor` and `Error` match `$inner`),
/// adapting `M: ParameterSet<$outer>` across to `<$inner as AutodiffBackend>::compute_loss_and_grads`.
#[macro_export]
macro_rules! delegate_autodiff_backend {
    ($outer:ty => $inner:ty) => {
        $crate::delegate_autodiff_backend!($outer => $inner, 0);
    };
    ($outer:ty => $inner:ty, $field:tt) => {
        impl $crate::AutodiffBackend for $outer {
            type GradStore = <$inner as $crate::AutodiffBackend>::GradStore;

            #[inline]
            fn compute_loss_and_grads<M: $crate::ParameterSet<Self>, F>(
                &self,
                model: &mut M,
                mut loss_fn: F,
            ) -> ::core::result::Result<(f32, Self::GradStore), Self::Error>
            where
                F: ::core::ops::FnMut(&Self, &M) -> ::core::result::Result<Self::Tensor, Self::Error>,
            {
                struct Adapted<'a, M>(&'a mut M);

                impl<M> $crate::ParameterSet<$inner> for Adapted<'_, M>
                where
                    M: $crate::ParameterSet<$outer>,
                {
                    #[inline]
                    fn named_params(
                        &self,
                    ) -> ::std::vec::Vec<
                        $crate::TrainableParam<<$inner as $crate::TensorBackend>::Tensor>,
                    > {
                        self.0.named_params()
                    }

                    #[inline]
                    fn update_params(
                        &mut self,
                        updates: &[(&str, <$inner as $crate::TensorBackend>::Tensor)],
                    ) -> ::core::result::Result<(), <$inner as $crate::TensorBackend>::Error>
                    {
                        self.0.update_params(updates)
                    }
                }

                let mut adapted = Adapted(model);
                <$inner as $crate::AutodiffBackend>::compute_loss_and_grads(
                    &self.$field,
                    &mut adapted,
                    |_inner, wrapped| loss_fn(self, wrapped.0),
                )
            }

            #[inline]
            fn grad_of(
                &self,
                grads: &Self::GradStore,
                name: &str,
                tensor: &Self::Tensor,
            ) -> ::core::result::Result<::core::option::Option<Self::Tensor>, Self::Error> {
                <$inner as $crate::AutodiffBackend>::grad_of(&self.$field, grads, name, tensor)
            }

            #[inline]
            fn checkpointed<F>(
                &self,
                body: F,
            ) -> ::core::result::Result<Self::Tensor, Self::Error>
            where
                F: ::core::ops::FnOnce() -> ::core::result::Result<Self::Tensor, Self::Error>,
            {
                <$inner as $crate::AutodiffBackend>::checkpointed(&self.$field, body)
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    use gen_core::exec_policy::{
        CancelPoint, ExecCapabilities, MemoryScope, NoopExecPolicy, StreamScope,
    };
    use gen_core::runtime::CancelFlag;
    use gen_core::{Error, Result};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct ShapeTensor {
        dims: Vec<usize>,
        dtype: DType,
    }

    #[derive(Clone, Debug, Default)]
    struct ShapeExec {
        inner: NoopExecPolicy,
    }

    impl ExecPolicy for ShapeExec {
        type Tensor = ShapeTensor;
        type Error = Error;

        fn capabilities(&self) -> ExecCapabilities {
            self.inner.capabilities()
        }

        fn materialize(&self, _tensor: &ShapeTensor) -> Result<()> {
            Ok(())
        }

        fn materialize_all<'a>(
            &self,
            tensors: impl IntoIterator<Item = &'a ShapeTensor>,
        ) -> Result<()> {
            let _ = tensors.into_iter().count();
            Ok(())
        }

        fn materialize_pending_loads<'a>(
            &self,
            tensors: impl IntoIterator<Item = &'a ShapeTensor>,
        ) -> Result<()> {
            let _ = tensors.into_iter().count();
            Ok(())
        }

        fn async_eval<'a>(&self, tensors: impl IntoIterator<Item = &'a ShapeTensor>) -> Result<()> {
            let _ = tensors.into_iter().count();
            Ok(())
        }

        fn synchronize(&self) -> Result<()> {
            self.inner.synchronize()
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

    #[derive(Clone, Debug, Default)]
    struct ShapeBackend {
        mode: Cell<OpMode>,
    }

    impl TensorBackend for ShapeBackend {
        type Tensor = ShapeTensor;
        type Device = ();
        type Error = Error;
        type Exec = ShapeExec;

        fn tensor_from_f32(
            &self,
            data: &[f32],
            shape: &[usize],
            _device: &(),
        ) -> Result<ShapeTensor> {
            let expected: usize = shape.iter().product();
            if data.len() != expected {
                return Err(Error::Msg(format!(
                    "shape mismatch: {} values for {:?}",
                    data.len(),
                    shape
                )));
            }
            Ok(ShapeTensor {
                dims: shape.to_vec(),
                dtype: DType::F32,
            })
        }

        fn zeros(&self, shape: &[usize], dtype: DType, _device: &()) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: shape.to_vec(),
                dtype,
            })
        }

        fn ones(&self, shape: &[usize], dtype: DType, _device: &()) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: shape.to_vec(),
                dtype,
            })
        }

        fn dims(&self, t: &ShapeTensor) -> Result<Vec<usize>> {
            Ok(t.dims.clone())
        }

        fn dtype(&self, t: &ShapeTensor) -> Result<DType> {
            Ok(t.dtype)
        }

        fn device(&self, _t: &ShapeTensor) -> Result<()> {
            Ok(())
        }

        fn to_dtype(&self, t: &ShapeTensor, dtype: DType) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: t.dims.clone(),
                dtype,
            })
        }

        fn reshape(&self, t: &ShapeTensor, shape: &[usize]) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: shape.to_vec(),
                dtype: t.dtype,
            })
        }

        fn transpose(&self, t: &ShapeTensor, dim0: usize, dim1: usize) -> Result<ShapeTensor> {
            let mut dims = t.dims.clone();
            dims.swap(dim0, dim1);
            Ok(ShapeTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn permute(&self, t: &ShapeTensor, order: &[usize]) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: order.iter().map(|&i| t.dims[i]).collect(),
                dtype: t.dtype,
            })
        }

        fn unsqueeze(&self, t: &ShapeTensor, dim: usize) -> Result<ShapeTensor> {
            let mut dims = t.dims.clone();
            dims.insert(dim, 1);
            Ok(ShapeTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn squeeze(&self, t: &ShapeTensor, dim: usize) -> Result<ShapeTensor> {
            let mut dims = t.dims.clone();
            dims.remove(dim);
            Ok(ShapeTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn contiguous(&self, t: &ShapeTensor) -> Result<ShapeTensor> {
            Ok(t.clone())
        }

        fn broadcast_to(&self, t: &ShapeTensor, shape: &[usize]) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: shape.to_vec(),
                dtype: t.dtype,
            })
        }

        fn repeat(&self, t: &ShapeTensor, repeats: &[usize]) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: t.dims.iter().zip(repeats).map(|(a, b)| a * b).collect(),
                dtype: t.dtype,
            })
        }

        fn narrow(
            &self,
            t: &ShapeTensor,
            dim: usize,
            _start: usize,
            len: usize,
        ) -> Result<ShapeTensor> {
            let mut dims = t.dims.clone();
            dims[dim] = len;
            Ok(ShapeTensor {
                dims,
                dtype: t.dtype,
            })
        }

        fn cat(&self, tensors: &[&ShapeTensor], dim: usize) -> Result<ShapeTensor> {
            let mut dims = tensors[0].dims.clone();
            dims[dim] = tensors.iter().map(|t| t.dims[dim]).sum();
            Ok(ShapeTensor {
                dims,
                dtype: tensors[0].dtype,
            })
        }

        fn chunk(&self, t: &ShapeTensor, chunks: usize, dim: usize) -> Result<Vec<ShapeTensor>> {
            let mut dims = t.dims.clone();
            dims[dim] /= chunks;
            Ok(vec![
                ShapeTensor {
                    dims,
                    dtype: t.dtype
                };
                chunks
            ])
        }

        fn add(&self, lhs: &ShapeTensor, rhs: &ShapeTensor) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: lhs.dims.clone(),
                dtype: promote_dtype(lhs.dtype, rhs.dtype),
            })
        }

        fn sub(&self, lhs: &ShapeTensor, rhs: &ShapeTensor) -> Result<ShapeTensor> {
            self.add(lhs, rhs)
        }

        fn mul(&self, lhs: &ShapeTensor, rhs: &ShapeTensor) -> Result<ShapeTensor> {
            self.add(lhs, rhs)
        }

        fn div(&self, lhs: &ShapeTensor, rhs: &ShapeTensor) -> Result<ShapeTensor> {
            self.add(lhs, rhs)
        }

        fn add_f32(&self, lhs: &ShapeTensor, _rhs: f32) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: lhs.dims.clone(),
                dtype: promote_dtype(lhs.dtype, DType::F32),
            })
        }

        fn mul_f32(&self, lhs: &ShapeTensor, rhs: f32) -> Result<ShapeTensor> {
            self.add_f32(lhs, rhs)
        }

        fn matmul(&self, lhs: &ShapeTensor, rhs: &ShapeTensor) -> Result<ShapeTensor> {
            let mut dims = lhs.dims[..lhs.dims.len() - 1].to_vec();
            dims.push(*rhs.dims.last().unwrap());
            Ok(ShapeTensor {
                dims,
                dtype: promote_dtype(lhs.dtype, rhs.dtype),
            })
        }

        fn silu(&self, x: &ShapeTensor) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn activate(&self, x: &ShapeTensor, _kind: ActivationKind) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn exec(&self, _device: &()) -> ShapeExec {
            ShapeExec::default()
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

    #[test]
    fn tensor_backend_shape_and_op_mode_contracts_work_weights_free() {
        let backend = ShapeBackend::default();
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
        let z = backend.zeros(&[2, 16, 64], DType::F32, &()).unwrap();
        let [a, b] = backend.split_two(&z, 0).unwrap();
        assert_eq!(backend.dims(&a).unwrap(), vec![1, 16, 64]);
        assert_eq!(backend.dims(&b).unwrap(), vec![1, 16, 64]);
        let combined = backend.cfg_combine(&a, &b, 4.0).unwrap();
        assert_eq!(combined.dims, vec![1, 16, 64]);

        let inside = backend.with_op_mode(OpMode::Composable, || backend.current_op_mode());
        assert_eq!(inside, OpMode::Composable);
        assert_eq!(backend.current_op_mode(), OpMode::Fused);
    }

    impl LayerBackend for ShapeBackend {
        type Linear = usize;

        fn apply_linear(&self, out_dim: &usize, x: &ShapeTensor) -> Result<ShapeTensor> {
            let mut dims = x.dims.clone();
            if let Some(last) = dims.last_mut() {
                *last = *out_dim;
            }
            Ok(ShapeTensor {
                dims,
                dtype: x.dtype,
            })
        }

        fn layer_norm(
            &self,
            x: &ShapeTensor,
            _weight: Option<&ShapeTensor>,
            _bias: Option<&ShapeTensor>,
            _eps: f64,
            _norm_dtype: NormDtype,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn rms_norm(
            &self,
            x: &ShapeTensor,
            _weight: Option<&ShapeTensor>,
            _eps: f64,
            _norm_dtype: NormDtype,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn adaln_layer_no_affine(
            &self,
            x: &ShapeTensor,
            _shift: &ShapeTensor,
            _scale: &ShapeTensor,
            _eps: f64,
            _norm_dtype: NormDtype,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn adaln_rms_no_affine(
            &self,
            x: &ShapeTensor,
            _shift: &ShapeTensor,
            _scale: &ShapeTensor,
            _eps: f64,
            _norm_dtype: NormDtype,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn modulate_affine(
            &self,
            x: &ShapeTensor,
            _shift: &ShapeTensor,
            _scale: &ShapeTensor,
            _one_matches_scale: bool,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn gated_residual(
            &self,
            residual: &ShapeTensor,
            _gate: &ShapeTensor,
            _y: &ShapeTensor,
        ) -> Result<ShapeTensor> {
            Ok(residual.clone())
        }

        fn split_heads(&self, x: &ShapeTensor, heads: usize) -> Result<ShapeTensor> {
            let mut dims = x.dims.clone();
            let last = dims.pop().unwrap();
            dims.push(heads);
            dims.push(last / heads);
            Ok(ShapeTensor {
                dims,
                dtype: x.dtype,
            })
        }

        fn merge_heads(&self, x: &ShapeTensor) -> Result<ShapeTensor> {
            let d = x.dims.last().copied().unwrap_or(0);
            let h = x
                .dims
                .get(x.dims.len().saturating_sub(2))
                .copied()
                .unwrap_or(0);
            let mut dims = x.dims[..x.dims.len() - 2].to_vec();
            dims.push(h * d);
            Ok(ShapeTensor {
                dims,
                dtype: x.dtype,
            })
        }

        fn split_qkv(&self, qkv: &ShapeTensor, heads: usize) -> Result<[ShapeTensor; 3]> {
            let [q, k, v] = [(); 3].map(|()| {
                let mut dims = qkv.dims[..qkv.dims.len() - 1].to_vec();
                dims.push(heads);
                dims.push(*qkv.dims.last().unwrap() / (3 * heads));
                ShapeTensor {
                    dims,
                    dtype: qkv.dtype,
                }
            });
            Ok([q, k, v])
        }

        fn split_kv(&self, kv: &ShapeTensor, heads: usize) -> Result<[ShapeTensor; 2]> {
            let [k, v] = [(); 2].map(|()| {
                let mut dims = kv.dims[..kv.dims.len() - 1].to_vec();
                dims.push(heads);
                dims.push(*kv.dims.last().unwrap() / (2 * heads));
                ShapeTensor {
                    dims,
                    dtype: kv.dtype,
                }
            });
            Ok([k, v])
        }

        fn sdpa_bhsd(
            &self,
            q: &ShapeTensor,
            _k: &ShapeTensor,
            _v: &ShapeTensor,
            _scale: Option<f64>,
            _additive_mask: Option<&ShapeTensor>,
        ) -> Result<ShapeTensor> {
            Ok(q.clone())
        }

        /// Encodes every argument in the returned shape.
        fn sdpa_bhsd_nag(
            &self,
            q: &ShapeTensor,
            k: &ShapeTensor,
            v: &ShapeTensor,
            scale: Option<f64>,
            additive_mask: Option<&ShapeTensor>,
            nag: AttnNag<'_>,
            plan: AttentionPlan<'_>,
        ) -> Result<ShapeTensor> {
            Ok(ShapeTensor {
                dims: vec![
                    q.dims[2],
                    k.dims[2],
                    v.dims[3],
                    scale.unwrap() as usize,
                    additive_mask.unwrap().dims[3],
                    nag.layout.target_rows(),
                    nag.config.phi as usize,
                    plan.budget.max_score_elements() as usize,
                    usize::from(plan.is_cancelled()),
                ],
                dtype: q.dtype,
            })
        }

        fn patchify_2d(
            &self,
            x: &ShapeTensor,
            _patch_size: usize,
            _order: PatchOrder,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn unpatchify_2d(
            &self,
            tokens: &ShapeTensor,
            _h_patches: usize,
            _w_patches: usize,
            _patch_size: usize,
            _channels: usize,
            _order: PatchOrder,
        ) -> Result<ShapeTensor> {
            Ok(tokens.clone())
        }

        fn conv2d(
            &self,
            x: &ShapeTensor,
            _weight: &ShapeTensor,
            _bias: Option<&ShapeTensor>,
            _stride: usize,
            _padding: usize,
            _layout: ConvLayout,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }

        fn apply_rope(
            &self,
            x: &ShapeTensor,
            _cos: &ShapeTensor,
            _sin: &ShapeTensor,
            _style: RopeStyle,
            _axes: RotationAxes,
            _rot_dims: Option<usize>,
            _dtype: RopeDtype,
        ) -> Result<ShapeTensor> {
            Ok(x.clone())
        }
    }

    #[derive(Clone, Default)]
    struct TupleDelegatedBackend(ShapeBackend);
    delegate_layer_backend!(TupleDelegatedBackend => ShapeBackend);

    #[derive(Clone, Default)]
    struct FieldDelegatedBackend {
        inner: ShapeBackend,
    }
    delegate_layer_backend!(FieldDelegatedBackend => ShapeBackend, inner);

    #[test]
    fn delegate_layer_backend_forwards_tensor_and_layer_contracts() {
        let tuple_b = TupleDelegatedBackend::default();
        let field_b = FieldDelegatedBackend::default();
        let x = tuple_b.zeros(&[2, 8, 64], DType::F32, &()).unwrap();
        let out = tuple_b.apply_linear(&128, &x).unwrap();
        assert_eq!(out.dims, vec![2, 8, 128]);
        let heads = field_b.split_heads(&out, 4).unwrap();
        assert_eq!(heads.dims, vec![2, 8, 4, 32]);
        let merged = field_b.merge_heads(&heads).unwrap();
        assert_eq!(merged.dims, vec![2, 8, 128]);
    }

    #[test]
    fn delegated_backend_forwards_sdpa_bhsd_nag() {
        fn attend<B: LayerBackend<Tensor = ShapeTensor, Device = (), Error = Error>>(
            backend: &B,
        ) -> ShapeTensor {
            let zeros = |shape: [usize; 4]| backend.zeros(&shape, DType::F32, &()).unwrap();
            let layout = gen_core::nag::NagLayout::cached_prefix(3, 7, 2).unwrap();
            let config = gen_core::NagConfig {
                negative_prompt: "blur".into(),
                phi: 6.0,
                ..Default::default()
            };
            let cancel = CancelFlag::new();
            cancel.cancel();
            let budget =
                gen_core::attention_budget::AttentionBudget::from_score_elements(4096, false);
            backend
                .sdpa_bhsd_nag(
                    &zeros([1, 4, 7, 16]),
                    &zeros([1, 4, 12, 16]),
                    &zeros([1, 4, 12, 24]),
                    Some(5.0),
                    Some(&zeros([1, 1, 1, 12])),
                    AttnNag {
                        layout: &layout,
                        config: &config,
                    },
                    AttentionPlan::budgeted(budget).with_cancel(&cancel),
                )
                .unwrap()
        }

        let expected = vec![7, 12, 24, 5, 12, 7, 6, 4096, 1];
        assert_eq!(attend(&ShapeBackend::default()).dims, expected);
        assert_eq!(attend(&TupleDelegatedBackend::default()).dims, expected);
        assert_eq!(attend(&FieldDelegatedBackend::default()).dims, expected);
    }
}
