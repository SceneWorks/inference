/// The device's bytes in use (`cuMemGetInfo` total minus free) on the CUDA card this process sees
/// (SW-7200): device-wide, so it includes the weights and whatever else holds the card. `None` off
/// CUDA. Shared by the benchmark entry point and the `run_conversations` example.
pub fn cuda_used_bytes() -> Option<u64> {
    static CONTEXT: std::sync::OnceLock<
        Option<std::sync::Arc<candle_core::cuda_backend::cudarc::driver::CudaContext>>,
    > = std::sync::OnceLock::new();
    let context = CONTEXT
        .get_or_init(|| {
            let device = candle_core::Device::new_cuda(0).ok()?;
            Some(
                device
                    .as_cuda_device()
                    .ok()?
                    .cuda_stream()
                    .context()
                    .clone(),
            )
        })
        .as_ref()?;
    let (free, total) = context.mem_get_info().ok()?;
    Some((total - free) as u64)
}
