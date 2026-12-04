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
pub use gen_core::exec_policy::{ExecPolicy, FuseRegion};
pub use gen_core::layer_kit::{
    ActivationKind, ConvLayout, NormDtype, PatchOrder, QkNormPlacement, QkvPart, RopeDtype,
    RopeStyle, RotationAxes, SinusoidSpec,
};
pub use gen_core::op_mode::OpMode;
pub use layers::LayerBackend;
pub use tensor::TensorBackend;
pub use train::{AutodiffBackend, ParameterSet, TrainableParam};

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
}
