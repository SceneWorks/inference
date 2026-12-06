//! Opt-in model-inference device readback (a6 shared contract, in-scope copy).

pub fn record_model_inference_device() {
    let Some(fqn) = std::env::var("MODEL_INFERENCE_CASE_FQN").ok() else {
        return;
    };
    let kind = match mlx_rs::Stream::task_local_or_default()
        .get_device()
        .and_then(|d| d.get_type())
    {
        Ok(mlx_rs::DeviceType::Cpu) => "mlx-cpu",
        Ok(mlx_rs::DeviceType::Gpu) => "mlx-metal",
        Err(_) => "mlx-unknown",
    };
    println!("\nMODEL_INFERENCE_DEVICE {fqn} {kind}");
}
