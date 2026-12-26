//! Memory for tensors that outlive the request that makes them, as the stored prefixes do.
use candle_core::{DType, Device, Tensor};

/// Memory for tensors that outlive the request that makes them.
pub(crate) trait LastingMemory: Send + Sync {
    /// A tensor of zeros, or `None` if there is no memory of this kind for it.
    fn zeros(&self, dims: &[usize], dtype: DType, device: &Device) -> Option<Tensor>;

    /// The counters of the driver.
    #[cfg(all(test, feature = "cuda"))]
    fn counters(&self) -> candle_quant_kernels::cuda_mempool::MemPool {
        unimplemented!("only the pool of a device has counters")
    }
}

#[cfg(feature = "cuda")]
impl LastingMemory for candle_quant_kernels::cuda_mempool::LastingPool {
    fn zeros(&self, dims: &[usize], dtype: DType, device: &Device) -> Option<Tensor> {
        self.zeros(dims, dtype, device)
    }

    #[cfg(test)]
    fn counters(&self) -> candle_quant_kernels::cuda_mempool::MemPool {
        self.counters()
    }
}

/// Zeros of the type and on the device of `like`, in `lasting` memory if there is some and in
/// ordinary memory otherwise.
pub(crate) fn lasting_zeros(
    lasting: Option<&dyn LastingMemory>,
    dims: &[usize],
    like: &Tensor,
) -> candle_core::Result<Tensor> {
    let (dtype, device) = (like.dtype(), like.device());
    match lasting.and_then(|lasting| lasting.zeros(dims, dtype, device)) {
        Some(zeros) => Ok(zeros),
        None => Tensor::zeros(dims, dtype, device),
    }
}

/// Host memory for `left` tensors, which records their addresses.
#[cfg(test)]
pub(crate) struct Few {
    left: std::sync::atomic::AtomicUsize,
    pub(crate) made: std::sync::Mutex<Vec<usize>>,
}

#[cfg(test)]
impl Few {
    pub(crate) fn new(left: usize) -> std::sync::Arc<Self> {
        let made = Default::default();
        let left = left.into();
        std::sync::Arc::new(Self { left, made })
    }
}

#[cfg(test)]
impl LastingMemory for Few {
    fn zeros(&self, dims: &[usize], dtype: DType, device: &Device) -> Option<Tensor> {
        use std::sync::atomic::Ordering::Relaxed;
        let one = |left: usize| left.checked_sub(1);
        self.left.fetch_update(Relaxed, Relaxed, one).ok()?;
        let made = Tensor::zeros(dims, dtype, device).unwrap();
        let address = crate::primitives::kv_cache::storage_address(&made).unwrap();
        self.made.lock().unwrap().push(address);
        Some(made)
    }
}
