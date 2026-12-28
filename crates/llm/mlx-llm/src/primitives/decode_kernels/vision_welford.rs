//! Diagnostic only. PyTorch v2.11.0 CUDA vectorized LayerNorm uses vec4
//! reads on 4 warps (thread_constants.h, layer_norm_kernel.cu:126-269,
//! 1034, 1103). At width 1536 each lane gets exactly three vectors. The
//! Welford populations are always equal at every join, so both mean
//! coefficients are exactly 1/2. This compares the reduction order, not
//! an assertion of cross-device bit parity for FMA or reciprocal sqrt.
use super::{kernel_stream, KernelCell, Source};
use crate::error::{Error, Result};
use mlx_layers::KernelLaunch;
use mlx_rs::{Array, Dtype};
use std::cell::OnceCell;

const WELFORD: Source = Source {
    name: "glimmer_vision_welford_probe",
    inputs: &["x", "gamma_in", "beta_in", "recip", "eps_in"],
    outputs: &["out"],
    body: r#"
    const uint tid = thread_position_in_grid.x;
    const uint row = thread_position_in_grid.y * 1536u;
    const uint lane = tid % 32u;
    const uint warp = tid / 32u;
    float mu = 0.f, m2 = 0.f;
    for (uint j = 0; j < 12; ++j) {
        float a = float(x[row + 4u * tid + (j / 4u) * 512u + j % 4u]);
        float delta = a - mu;
        mu = metal::fma(delta, recip[j], mu);
        m2 = metal::fma(delta, a - mu, m2);
    }
    float count = 12.f;
    for (ushort d = 16; d > 0; d >>= 1) {
        float other_mu = simd_shuffle_down(mu, d);
        float other_m2 = simd_shuffle_down(m2, d);
        float delta = mu - other_mu;
        mu = (other_mu * .5f) + (mu * .5f);
        m2 = metal::fma(delta * delta * count, .5f, other_m2 + m2);
        count *= 2.f;
    }
    threadgroup float2 stats[4];
    if (lane == 0) stats[warp] = float2(mu, m2);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint d = 2; d > 0; d >>= 1) {
        if (lane == 0 && warp < d) {
            float2 other = stats[warp + d];
            float delta = mu - other.x;
            mu = (other.x * .5f) + (mu * .5f);
            m2 = metal::fma(delta * delta * count, .5f, other.y + m2);
            stats[warp] = float2(mu, m2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        count *= 2.f;
    }
    float2 final_stats = stats[0];
    float inv = metal::precise::rsqrt(final_stats.y / 1536.f + eps_in);
    for (uint j = tid; j < 1536; j += 128) {
        float normalized = inv * (float(x[row+j]) - final_stats.x);
        out[row+j] = static_cast<T>(metal::fma(float(gamma_in[j]), normalized, float(beta_in[j])));
    }
"#,
};

pub(crate) fn apply(x: &Array, w: &Array, b: &Array, eps: f32) -> Result<Array> {
    thread_local!(static KERNEL: KernelCell = const { OnceCell::new() });
    let stream =
        kernel_stream().ok_or_else(|| Error::Config("vision probe requires Metal".into()))?;
    assert_eq!(x.shape(), [8, 1536]);
    assert_eq!(w.shape(), [1536]);
    assert_eq!(b.shape(), [1536]);
    assert!([x, w, b].iter().all(|a| a.dtype() == Dtype::Bfloat16));
    assert_eq!(eps, core_llm::glimmer::VISION_NORM_EPS as f32);
    let reciprocals: [f32; 12] = std::array::from_fn(|i| 1. / (i + 1) as f32);
    let recip = Array::from_slice(&reciprocals, &[12]);
    WELFORD.with(&KERNEL, |kernel| {
        let operands = [x, w, b, &recip];
        Ok(kernel
            .apply()
            .inputs([x, w, b, &recip, &Array::from_f32(eps)])
            .output_shape(x.shape().to_vec(), x.dtype())
            .template_arg("T", x.dtype())
            .launch(WELFORD.name, &operands, [128, 8, 1], [128, 1, 1])?
            .run_device(&stream)?
            .pop()
            .expect("one Welford result"))
    })
}
