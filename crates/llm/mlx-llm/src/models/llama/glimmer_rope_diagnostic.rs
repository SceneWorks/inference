//! Test-only comparison of the host and Metal FP32 RoPE frequency equations.
//! An owned provider is restored even if the diagnostic fails.
use super::{CausalLm, Rope};
use crate::primitives::nn::to_f32_host;
use core_llm::glimmer as g;
use mlx_rs::{
    ops::{divide_device, power_device},
    Array, Dtype, Stream,
};
use serde_json::{json, Value};

pub(crate) const CHUNKS: [usize; 6] = [724, 1, 1, 1, 1, 1];

fn device_frequencies(stream: &Stream) -> Vec<f32> {
    let exponents: Vec<_> = (0..g::HEAD_DIM)
        .step_by(2)
        .map(|i| i as f32 / g::HEAD_DIM as f32)
        .collect();
    let exponent = Array::from_slice(&exponents, &[exponents.len() as i32]);
    let powers = power_device(Array::from_f32(g::ROPE_THETA as f32), exponent, stream).unwrap();
    let inv = divide_device(Array::from_f32(1.), powers, stream).unwrap();
    assert_eq!(inv.dtype(), Dtype::Float32);
    let values = to_f32_host(&inv).unwrap();
    assert_eq!(values.len(), g::HEAD_DIM / 2);
    assert!(values.iter().all(|v| v.is_finite() && *v > 0.));
    values
}

fn digest(values: &[f32]) -> String {
    core_llm::sha256_bytes_hex(
        &values
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn table_witness(host: &[f32], device: &[f32]) -> Value {
    assert_eq!(host.len(), device.len());
    assert!(host.iter().chain(device).all(|v| v.is_finite()));
    let mut count = 0;
    let mut max_abs = 0f64;
    let mut first = None;
    for (i, (&a, &b)) in host.iter().zip(device).enumerate() {
        max_abs = max_abs.max((f64::from(a) - f64::from(b)).abs());
        if a.to_bits() != b.to_bits() {
            count += 1;
            if first.is_none() {
                first = Some(json!({"position":i/g::HEAD_DIM,"lane":i%g::HEAD_DIM,
                    "host_bits":a.to_bits(),"device_bits":b.to_bits()}));
            }
        }
    }
    json!({"host_sha256":digest(host),"device_sha256":digest(device),
        "changed":count,"max_abs":max_abs,"first":first})
}

fn tables(rope: &Rope) -> (Vec<f32>, Vec<f32>) {
    let (mut cos, mut sin) = (Vec::new(), Vec::new());
    let mut offset = 0;
    for rows in CHUNKS {
        let (c, s) = rope.cos_sin(rows as i32, offset, Dtype::Float32).unwrap();
        assert_eq!(c.shape(), &[1, rows as i32, g::HEAD_DIM as i32]);
        assert_eq!(c.shape(), s.shape());
        cos.extend(to_f32_host(&c).unwrap());
        sin.extend(to_f32_host(&s).unwrap());
        offset += rows as i32;
    }
    (cos, sin)
}

pub(crate) fn compare(model: &mut CausalLm, mut run: impl FnMut(&CausalLm, &str)) -> Value {
    assert_eq!(model.cfg.architecture, super::Architecture::Glimmer);
    assert_eq!(model.cfg.head_dim as usize, g::HEAD_DIM);
    assert_eq!(model.cfg.rope_theta, g::ROPE_THETA as f32);
    assert_eq!(model.rope_dtype, Dtype::Float32);
    assert!(model.full_rope.is_none());
    assert!(!model.rope.interleaved());
    assert_eq!(model.rope.dim() as usize, g::HEAD_DIM);
    // Preserve the exact ordinary first pass, before computing the alternative.
    run(model, "host");
    mlx_rs::memory::clear_cache();
    let stream = Stream::task_local_or_default();
    assert!(matches!(
        stream.get_device().and_then(|d| d.get_type()),
        Ok(mlx_rs::DeviceType::Gpu)
    ));
    let device = device_frequencies(&stream);
    let candidate = Rope::scaled_neox(device, 1.);
    let host = model.rope.inv_freq();
    let (host_cos, host_sin) = tables(&model.rope);
    let (device_cos, device_sin) = tables(&candidate);
    let witness = json!({"host_bits":host.iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        "device_bits":candidate.inv_freq().iter().map(|v|v.to_bits()).collect::<Vec<_>>(),
        "cos":table_witness(&host_cos,&device_cos),"sin":table_witness(&host_sin,&device_sin)});
    struct Restore<'a> {
        model: &'a mut CausalLm,
        original: Option<Rope>,
    }
    impl Drop for Restore<'_> {
        fn drop(&mut self) {
            self.model.rope = self.original.take().unwrap();
        }
    }
    let original = std::mem::replace(&mut model.rope, candidate);
    let guard = Restore {
        model,
        original: Some(original),
    };
    run(guard.model, "device");
    drop(guard);
    witness
}

#[test]
fn table_witness_detects_signed_zero_and_absolute_position() {
    let host = vec![0.; 2 * g::HEAD_DIM];
    let mut device = host.clone();
    device[g::HEAD_DIM + 3] = -0.;
    let result = table_witness(&host, &device);
    assert_eq!(result["changed"], 1);
    assert_eq!(result["max_abs"], 0.);
    assert_eq!(result["first"]["position"], 1);
    assert_eq!(result["first"]["lane"], 3);
    assert_ne!(result["host_sha256"], result["device_sha256"]);
}
