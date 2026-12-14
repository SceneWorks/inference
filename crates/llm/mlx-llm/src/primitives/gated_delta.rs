//! Gated DeltaNet linear attention — the recurrence (story sc-7627).
//!
//! Qwen3.6 (`model_type` `qwen3_5`, the Qwen3-Next architecture) interleaves 3 **Gated DeltaNet**
//! linear-attention layers with 1 gated full-attention layer. Unlike softmax attention over a
//! growing KV cache, a linear layer carries a **fixed-size recurrent state** `S ∈ [Dv, Dk]` per head
//! and updates it with the gated delta rule each step — so it costs O(1) memory in sequence length.
//!
//! This module ports the **ops path** of `mlx_lm.models.gated_delta` (`gated_delta_ops` /
//! `_gated_delta_step_ops`) — the sequential reference the MLX engine itself falls back to off-GPU —
//! into `mlx-rs`. The recurrence is validated bit-for-bit against that reference via an embedded
//! numeric fixture (see the tests). The per-step update, for head state `S` (decayed by the gate `g`,
//! `β` the delta strength):
//!
//! ```text
//!   S      = S · g                          # forget (per-head scalar decay)
//!   kv_mem = (S · kᵀ) summed over Dk         # what the current key already recalls  → [Dv]
//!   Δ      = (v − kv_mem) · β                # the correction to write               → [Dv]
//!   S      = S + Δ ⊗ k                        # delta-rule outer-product write         → [Dv, Dk]
//!   y      = (S · qᵀ) summed over Dk          # read out with the query                → [Dv]
//! ```
//!
//! The gate and delta strength come from the layer's learned projections via [`compute_g`] (`g =
//! exp(−exp(A_log) · softplus(a + dt_bias))`) and `β = sigmoid(b)`; the surrounding short-conv,
//! normalisation, and in/out projections (the full layer) build on this in the layer story (sc-7628).
//! GQA is handled by repeating each of the `Hk` key/query heads to the `Hv` value heads.

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_layers::KernelLaunch;
use mlx_rs::fast::MetalKernel;
use mlx_rs::nn::{silu, softplus};
use mlx_rs::ops::{add, broadcast_to, concatenate_axis, exp, multiply, subtract, sum_axis};
use mlx_rs::{Array, Dtype, Stream};

use crate::error::{Error, Result};
use crate::primitives::stream_is_gpu;

/// The per-step gate `g = exp(−exp(A_log) · softplus(a + dt_bias))` (a faithful port of
/// `mlx_lm.models.gated_delta.compute_g`). `a` is `[B, T, Hv]` (the gating projection), `A_log` and
/// `dt_bias` are per-value-head `[Hv]`. The inner exponentials are evaluated in f32 (matching the
/// reference's `.astype(float32)`) and the result is cast back to `a`'s dtype.
pub fn compute_g(a: &Array, a_log: &Array, dt_bias: &Array) -> Result<Array> {
    let a32 = a.as_dtype(Dtype::Float32)?;
    let dt32 = dt_bias.as_dtype(Dtype::Float32)?;
    let al32 = a_log.as_dtype(Dtype::Float32)?;
    let sp = softplus(&add(&a32, &dt32)?)?; // softplus(a + dt_bias)            [B,T,Hv]
    let coeff = multiply(&exp(&al32)?, &sp)?; // exp(A_log) · softplus(...)      [B,T,Hv]
    let g = exp(&coeff.negative()?)?; // exp(−coeff)
    Ok(g.as_dtype(a.dtype())?)
}

pub(super) fn is_supported_float(dtype: Dtype) -> bool {
    matches!(dtype, Dtype::Float32 | Dtype::Bfloat16 | Dtype::Float16)
}

const GDN_PREP_HEADER: &str = r#"#pragma clang fp contract(off)

inline float sceneworks_log1p(float x) {
    const float u = 1.0f + x;
    if (u == 1.0f) {
        return x;
    }
    return metal::precise::log(u) * metal::precise::divide(x, u - 1.0f);
}
"#;

const GDN_QKV_PREP_SOURCE: &str = r#"
    const uint row_idx = thread_position_in_grid.y;
    if (int(row_idx) >= total_rows) return;
    const uint heads_per_tok = uint(2 * Hk + Hv);
    const uint tok = row_idx / heads_per_tok;
    const uint r = row_idx % heads_per_tok;
    const int lane = thread_index_in_simdgroup;
    const long stride_tok = long(2) * Hk * Dk + long(Hv) * Dv;

    if (r < uint(2 * Hk)) {
        const bool is_q = r < uint(Hk);
        const uint h = is_q ? r : (r - uint(Hk));
        const device T* src = conv_out + long(tok) * stride_tok + long(r) * Dk;
        device float* dst = (is_q ? q_out : k_out) + (long(tok) * Hk + long(h)) * Dk;
        constexpr int NR = 4 * ((Dk + 127) / 128);
        float part[NR];
        for (int i = 0; i < NR; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            if (s < Dk) {
                if (NORM_F32) {
                    const float xv = static_cast<float>(src[s]);
                    part[i] = xv * xv;
                } else {
                    const T xt = src[s];
                    const T sq = xt * xt;
                    part[i] = static_cast<float>(sq);
                }
            } else {
                part[i] = 0.0f;
            }
        }
        const float ss = sceneworks_gdn_row_sum<Dk, NR>(part, lane);
        float inv;
        if (NORM_F32) {
            inv = metal::precise::rsqrt(ss + eps_in);
        } else {
            const T ss_t = static_cast<T>(ss);
            const T denom_t = ss_t + static_cast<T>(eps_in);
            inv = static_cast<float>(static_cast<T>(metal::precise::rsqrt(static_cast<float>(denom_t))));
        }
        const T inv_t = static_cast<T>(inv);
        for (int i = 0; i < NR; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            if (s < Dk) {
                float val = NORM_F32
                    ? (static_cast<float>(src[s]) * inv)
                    : static_cast<float>(static_cast<T>(src[s] * inv_t));
                if (is_q) {
                    val = SCALE_F32
                        ? (val * scale_in)
                        : static_cast<float>(static_cast<T>(static_cast<T>(val) * static_cast<T>(scale_in)));
                }
                dst[s] = val;
            }
        }
    } else {
        const uint hv_idx = r - uint(2 * Hk);
        const device T* src = conv_out + long(tok) * stride_tok + long(2) * Hk * Dk + long(hv_idx) * Dv;
        device float* dst = v_out + (long(tok) * Hv + long(hv_idx)) * Dv;
        for (int s = lane; s < Dv; s += 32) {
            dst[s] = static_cast<float>(src[s]);
        }
    }
"#;

const GDN_GATES_PREP_SOURCE: &str = r#"
    const long e = long(thread_position_in_grid.x);
    if (e >= long(total_elems)) return;
    const int h = int(e % long(Hv));
    const float a_val = static_cast<float>(a[e]);
    const float dt_val = static_cast<float>(dt_bias[h]);
    const float al_val = static_cast<float>(a_log[h]);
    const float s = a_val + dt_val;
    const float sp = (s > 0.0f)
        ? (s + sceneworks_log1p(metal::precise::exp(-s)))
        : sceneworks_log1p(metal::precise::exp(s));
    const float coeff = metal::precise::exp(al_val) * sp;
    const float g_f32 = metal::precise::exp(-coeff);
    g_out[e] = ROUND_G_TO_A ? static_cast<float>(static_cast<TA>(g_f32)) : g_f32;
    const float b_f32 = static_cast<float>(b[e]);
    const float sig_y = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(b_f32)));
    const float sig = (b_f32 < 0.0f) ? sig_y : (1.0f - sig_y);
    beta_out[e] = static_cast<float>(static_cast<TA>(sig));
"#;

const GDN_RMS_NORM_GATED_SOURCE: &str = r#"
    const uint row = thread_position_in_grid.y;
    if (int(row) >= total_rows) return;
    const int lane = thread_index_in_simdgroup;
    const device T* xs = x + long(row) * Dv;
    const device T* gs = gate + long(row) * Dv;
    device T* os = out + long(row) * Dv;
    float acc = 0.0f;
    for (int i = lane; i < Dv; i += 32) {
        const float xv = static_cast<float>(xs[i]);
        acc += xv * xv;
    }
    const float mean_sq = metal::precise::divide(simd_sum(acc), float(Dv));
    const float inv = metal::precise::rsqrt(mean_sq + eps_in);
    for (int i = lane; i < Dv; i += 32) {
        const T normed = static_cast<T>(static_cast<float>(xs[i]) * inv * static_cast<float>(weight[i]));
        const float gf = static_cast<float>(gs[i]);
        const float sig_y = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(gf)));
        const T sig_g = static_cast<T>((gf < 0.0f) ? sig_y : (1.0f - sig_y));
        const T silu_g = static_cast<T>(gs[i] * sig_g);
        os[i] = normed * silu_g;
    }
"#;

const GDN_TREE_CONV_SOURCE: &str = r#"
    const int p = int(thread_position_in_grid.y);
    const int c = int(thread_position_in_grid.x);
    const int tid = int(thread_position_in_threadgroup.x);
    const int R = r_len;
    const int l = R + K - 1;
    const int r = p - (K - 1);
    if (p >= l) return;
    threadgroup int s_win[16];
    if (r >= 0 && tid == 0) {
        int cur = r;
        int pre = K - 2;
        for (int j = K - 1; j >= 0; --j) {
            if (cur >= 0) {
                s_win[j] = (K - 1) + cur;
                const int par = parents[cur];
                cur = (par >= 0 && par < cur) ? par : -1;
            } else {
                s_win[j] = pre >= 0 ? pre : 0;
                --pre;
            }
        }
    }
    threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    if (c >= C) return;
    if (r < 0) {
        cat_out[long(p) * C + c] = conv_state[long(p) * C + c];
        return;
    }
    cat_out[long(p) * C + c] = x[long(r) * C + c];
    if (ACCUMULATE_F32) {
        float acc = 0.0f;
        for (int j = 0; j < K; ++j) {
            const int q = s_win[j];
            const float v = static_cast<float>(
                q < K - 1 ? conv_state[long(q) * C + c] : x[long(q - (K - 1)) * C + c]);
            const float wj = static_cast<float>(w[long(c) * K + j]);
            acc += v * wj;
        }
        const T acc_t = static_cast<T>(acc);
        const float af = static_cast<float>(acc_t);
        const float sig_y = metal::precise::divide(1.0f, 1.0f + metal::precise::exp(metal::abs(af)));
        const float sig = (af < 0.0f) ? sig_y : (1.0f - sig_y);
        out[long(r) * C + c] = static_cast<T>(af * sig);
    } else {
        T acc = static_cast<T>(0.0f);
        for (int j = 0; j < K; ++j) {
            const int q = s_win[j];
            const T v = q < K - 1 ? conv_state[long(q) * C + c] : x[long(q - (K - 1)) * C + c];
            const T wj = w[long(c) * K + j];
            const T term = v * wj;
            acc = (j == 0) ? term : (acc + term);
        }
        const float af = static_cast<float>(acc);
        const T one = static_cast<T>(1.0f);
        const T ex = static_cast<T>(metal::exp(metal::abs(af)));
        const T y = one / (one + ex);
        const T sig = (af < 0.0f) ? y : (one - y);
        out[long(r) * C + c] = acc * sig;
    }
"#;

const GDN_TREE_VERIFY_SOURCE: &str = r#"
    const int tid_x = int(thread_position_in_threadgroup.x);
    const int sg = int(thread_position_in_threadgroup.y);
    const int dv_idx = int(thread_position_in_grid.y);
    const int hv_idx = int(thread_position_in_grid.z);
    const bool active = (dv_idx < Dv) && (hv_idx < Hv);
    const int hk_idx = active ? (hv_idx / (Hv / Hk)) : 0;
    constexpr int n_per_t = 4 * ((Dk + 127) / 128);
    const int lane = tid_x;
    const int steps = r_len;

    threadgroup float smem[TG_Y * R_CAP * Dk];
    threadgroup float* sg_smem = smem + sg * R_CAP * Dk;

    auto q_ = q + (active ? long(hk_idx) * Dk : 0);
    auto k_ = k + (active ? long(hk_idx) * Dk : 0);
    auto v_ = v + (active ? long(hv_idx) * Dv + dv_idx : 0);
    auto y_ = y + (active ? long(hv_idx) * Dv + dv_idx : 0);
    auto g_ = g + (active ? long(hv_idx) : 0);
    auto beta_ = beta + (active ? long(hv_idx) : 0);
    auto i_state = state_in + (active ? (long(hv_idx) * Dv + dv_idx) * Dk : 0);

    float base_s[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        const int s = (i / 4) * 128 + 4 * lane + (i % 4);
        base_s[i] = (HAS_STATE && active && s < Dk) ? static_cast<float>(i_state[s]) : 0.0f;
    }

    float st[n_per_t];
    float part[n_per_t];
    for (int r = 0; r < steps; ++r) {
        const int par = parents[r];
        if (par >= 0 && par < r) {
            const threadgroup float* ps = sg_smem + par * Dk;
            for (int i = 0; i < n_per_t; ++i) {
                const int s = (i / 4) * 128 + 4 * lane + (i % 4);
                st[i] = (s < Dk) ? ps[s] : 0.0f;
            }
        } else {
            for (int i = 0; i < n_per_t; ++i) {
                st[i] = base_s[i];
            }
        }
        const float decay = active ? static_cast<float>(g_[0]) : 0.0f;
        for (int i = 0; i < n_per_t; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            part[i] = 0.0f;
            if (active && s < Dk) {
                const float decayed = st[i] * decay;
                st[i] = decayed;
                const float recalled = decayed * static_cast<float>(k_[s]);
                part[i] = recalled;
            }
        }
        const float kv_mem = sceneworks_gdn_row_sum<Dk, n_per_t>(part, lane);
        const float residual = (active ? static_cast<float>(v_[0]) : 0.0f) - kv_mem;
        const float delta = residual * (active ? static_cast<float>(beta_[0]) : 0.0f);
        for (int i = 0; i < n_per_t; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            part[i] = 0.0f;
            if (active && s < Dk) {
                const float rank1 = static_cast<float>(k_[s]) * delta;
                const float updated = st[i] + rank1;
                st[i] = updated;
                const float readout = updated * static_cast<float>(q_[s]);
                part[i] = readout;
            }
        }
        const float out_v = sceneworks_gdn_row_sum<Dk, n_per_t>(part, lane);
        if (active && thread_index_in_simdgroup == 0) {
            y_[0] = out_v;
        }
        if (r + 1 < steps) {
            threadgroup float* dst = sg_smem + r * Dk;
            for (int i = 0; i < n_per_t; ++i) {
                const int s = (i / 4) * 128 + 4 * lane + (i % 4);
                if (s < Dk) {
                    dst[s] = st[i];
                }
            }
        }
        threadgroup_barrier(metal::mem_flags::mem_threadgroup);
        if (active) {
            q_ += Hk * Dk;
            k_ += Hk * Dk;
            v_ += Hv * Dv;
            y_ += Hv * Dv;
            g_ += Hv;
            beta_ += Hv;
        }
    }
"#;

thread_local! {
    static GDN_QKV_PREP_KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
        const { std::cell::OnceCell::new() };
    static GDN_GATES_PREP_KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
        const { std::cell::OnceCell::new() };
    static GDN_RMS_NORM_GATED_KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
        const { std::cell::OnceCell::new() };
    static GDN_TREE_CONV_KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
        const { std::cell::OnceCell::new() };
    static GDN_TREE_VERIFY_KERNEL: std::cell::OnceCell<std::result::Result<MetalKernel, String>> =
        const { std::cell::OnceCell::new() };
}

pub(super) fn force_unfused_prep() -> bool {
    #[cfg(test)]
    {
        FORCE_UNFUSED_PREP.with(std::cell::Cell::get)
    }
    #[cfg(not(test))]
    {
        false
    }
}

#[allow(clippy::too_many_arguments)]
fn try_fused_gdn_qkv_prep(
    conv_out: &Array,
    b: i32,
    s: i32,
    hk: i32,
    dk: i32,
    hv: i32,
    dv: i32,
    eps: f32,
    q_scale: f32,
    norm_f32: bool,
    scale_f32: bool,
) -> Result<Option<(Array, Array, Array)>> {
    let stream = Stream::task_local_or_default();
    if force_unfused_prep()
        || mlx_layers::is_composable_mode()
        || !stream_is_gpu(&stream)
        || !crate::switches::GDN_KERNEL.enabled()
        || !kernel_serves(dk)
        || !is_supported_float(conv_out.dtype())
        || conv_out.ndim() != 3
        || hk <= 0
        || hv <= 0
        || dv <= 0
        || b <= 0
        || s <= 0
        || conv_out.shape()[2] != 2 * hk * dk + hv * dv
    {
        return Ok(None);
    }
    let Some(heads_per_tok) = hk.checked_mul(2).and_then(|v| v.checked_add(hv)) else {
        return Ok(None);
    };
    let Some(tokens) = b.checked_mul(s) else {
        return Ok(None);
    };
    let Some(total_rows) = tokens.checked_mul(heads_per_tok) else {
        return Ok(None);
    };
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    let eps_arr = Array::from_f32(eps);
    let scale_arr = Array::from_f32(q_scale);
    let total_rows_arr = Array::from_int(total_rows);
    let mut outs = GDN_QKV_PREP_KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sceneworks_gdn_qkv_prep",
                    &["conv_out", "eps_in", "scale_in", "total_rows"],
                    &["q_out", "k_out", "v_out"],
                    GDN_QKV_PREP_SOURCE,
                    GDN_KERNEL_HEADER,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("gdn_qkv_prep kernel: {e}")))?;
        let tg_y = if total_rows % 4 == 0 {
            4
        } else if total_rows % 2 == 0 {
            2
        } else {
            1
        };
        Ok(kernel
            .apply()
            .inputs([conv_out, &eps_arr, &scale_arr, &total_rows_arr])
            .output_shape([b, s, hk, dk], Dtype::Float32)
            .output_shape([b, s, hk, dk], Dtype::Float32)
            .output_shape([b, s, hv, dv], Dtype::Float32)
            .template_arg("T", conv_out.dtype())
            .template_arg("Hk", hk)
            .template_arg("Dk", dk)
            .template_arg("Hv", hv)
            .template_arg("Dv", dv)
            .template_arg("NORM_F32", norm_f32)
            .template_arg("SCALE_F32", scale_f32)
            .launch(
                "sceneworks_gdn_qkv_prep",
                &[conv_out, &eps_arr, &scale_arr, &total_rows_arr],
                [32, total_rows, 1],
                [32, tg_y, 1],
            )?
            .run_device(&stream)?)
    })?;
    let v = outs.pop().expect("three gdn_qkv_prep outputs");
    let k = outs.pop().expect("three gdn_qkv_prep outputs");
    let q = outs.pop().expect("three gdn_qkv_prep outputs");
    Ok(Some((q, k, v)))
}

/// Pick the 1D Metal threadgroup width for `total` work items (`1..=256`).
///
/// Computed in unsigned `usize` rather than a cascading signed `i32` `if/else if/else .max(1)`
/// chain, which `rustc 1.96.0` (LLVM 22 AArch64) miscompiles under `-O` by eliding both upper
/// clamps (`>= 256` and `>= 64`) and returning `total.max(1)` directly — triggering a Metal
/// `threadgroup > 1024` launch failure on prefill shapes such as `[1, 226, 48] = 10848`.
#[inline]
pub(crate) fn gdn_1d_threadgroup(total: usize) -> i32 {
    match total {
        256.. => 256,
        64..=255 => 64,
        1..=63 => total as i32,
        0 => 1,
    }
}

fn try_fused_gdn_gates_prep(
    a_in: &Array,
    b_in: &Array,
    a_log: &Array,
    dt_bias: &Array,
    round_g_to_a: bool,
) -> Result<Option<(Array, Array)>> {
    let stream = Stream::task_local_or_default();
    if force_unfused_prep()
        || mlx_layers::is_composable_mode()
        || !stream_is_gpu(&stream)
        || !crate::switches::GDN_KERNEL.enabled()
        || !is_supported_float(a_in.dtype())
        || a_in.dtype() != b_in.dtype()
        || a_log.dtype() != dt_bias.dtype()
        || !is_supported_float(a_log.dtype())
        || a_in.shape() != b_in.shape()
        || a_in.ndim() != 3
        || a_in.size() == 0
    {
        return Ok(None);
    }
    let sh = a_in.shape();
    let hv = sh[2];
    if hv <= 0 || a_log.shape() != [hv] || dt_bias.shape() != [hv] {
        return Ok(None);
    }
    let Ok(total_elems) = i32::try_from(a_in.size()) else {
        return Ok(None);
    };
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    let total_elems_arr = Array::from_int(total_elems);
    let mut outs = GDN_GATES_PREP_KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sceneworks_gdn_gates_prep",
                    &["a", "b", "a_log", "dt_bias", "total_elems"],
                    &["g_out", "beta_out"],
                    GDN_GATES_PREP_SOURCE,
                    GDN_PREP_HEADER,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("gdn_gates_prep kernel: {e}")))?;
        let tg = gdn_1d_threadgroup(a_in.size());
        let grid_x = ((total_elems + tg - 1) / tg) * tg;
        Ok(kernel
            .apply()
            .inputs([a_in, b_in, a_log, dt_bias, &total_elems_arr])
            .output_shape(sh.to_vec(), Dtype::Float32)
            .output_shape(sh.to_vec(), Dtype::Float32)
            .template_arg("TA", a_in.dtype())
            .template_arg("TP", a_log.dtype())
            .template_arg("Hv", hv)
            .template_arg("ROUND_G_TO_A", round_g_to_a)
            .launch(
                "sceneworks_gdn_gates_prep",
                &[a_in, b_in, a_log, dt_bias, &total_elems_arr],
                [grid_x, 1, 1],
                [tg, 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    let beta = outs.pop().expect("two gdn_gates_prep outputs");
    let g = outs.pop().expect("two gdn_gates_prep outputs");
    Ok(Some((g, beta)))
}

/// Prepare `(q, k, v, g, beta)` (all `Float32`) from `conv_out` `[B, S, 2*Hk*Dk + Hv*Dv]`, `a_in`,
/// `b_in` `[B, S, Hv]`, and `[Hv]` parameters `a_log` / `dt_bias`.
///
/// On a GPU stream with `GDN_KERNEL` enabled (and `Dk <= KERNEL_MAX_DK`), fuses QKV splitting +
/// L2-norm + Q scaling + gate (`softplus` / `exp` / `sigmoid`) + F32 widening into two custom Metal
/// kernels while matching the op-by-op `PrecisionProfile` arithmetic. Falls back cleanly to the
/// op chain off-GPU or when disabled/incompatible.
#[allow(clippy::too_many_arguments)]
pub fn prepare_gdn_recurrence_inputs(
    conv_out: &Array,
    a_in: &Array,
    b_in: &Array,
    a_log: &Array,
    dt_bias: &Array,
    b: i32,
    s: i32,
    hk: i32,
    hv: i32,
    dk: i32,
    dv: i32,
    norm_f32: bool,
    scale_f32: bool,
    round_g_to_a: bool,
) -> Result<(Array, Array, Array, Array, Array)> {
    let q_scale = (dk as f32).powf(-0.5);
    let qkv = try_fused_gdn_qkv_prep(
        conv_out, b, s, hk, dk, hv, dv, 1e-6, q_scale, norm_f32, scale_f32,
    )?;
    let (q32, k32, v32) = match qkv {
        Some(triple) => triple,
        None => {
            let key_dim = hk * dk;
            let cp = mlx_rs::ops::split_sections(conv_out, &[key_dim, 2 * key_dim], 2)?;
            let qc = cp[0].reshape(&[b, s, hk, dk])?;
            let kc = cp[1].reshape(&[b, s, hk, dk])?;
            let vc = cp[2].reshape(&[b, s, hv, dv])?;
            let (qc, kc) = if norm_f32 {
                (qc.as_dtype(Dtype::Float32)?, kc.as_dtype(Dtype::Float32)?)
            } else {
                (qc, kc)
            };
            let l2norm = |x: &Array| -> Result<Array> {
                let ss = sum_axis(&multiply(x, x)?, -1, true)?;
                let inv =
                    mlx_rs::ops::rsqrt(&add(&ss, &Array::from_f32(1e-6).as_dtype(ss.dtype())?)?)?;
                Ok(multiply(x, &inv)?)
            };
            let qn = l2norm(&qc)?;
            let qn = if scale_f32 && !norm_f32 {
                let qn32 = qn.as_dtype(Dtype::Float32)?;
                multiply(&qn32, Array::from_f32(q_scale))?
            } else {
                let s_arr = Array::from_f32(q_scale).as_dtype(qn.dtype())?;
                multiply(&qn, &s_arr)?
            };
            let kn = l2norm(&kc)?;
            (
                cast_to(qn, Dtype::Float32)?,
                cast_to(kn, Dtype::Float32)?,
                cast_to(vc, Dtype::Float32)?,
            )
        }
    };
    let gates = try_fused_gdn_gates_prep(a_in, b_in, a_log, dt_bias, round_g_to_a)?;
    let (g32, beta32) = match gates {
        Some(pair) => pair,
        None => {
            let beta = mlx_rs::ops::sigmoid(b_in)?;
            let g = if round_g_to_a {
                compute_g(a_in, a_log, dt_bias)?
            } else {
                compute_g(&a_in.as_dtype(Dtype::Float32)?, a_log, dt_bias)?
            };
            (cast_to(g, Dtype::Float32)?, cast_to(beta, Dtype::Float32)?)
        }
    };
    Ok((q32, k32, v32, g32, beta32))
}

/// Run the gated delta recurrence over a `[B, T, ·]` chunk — the entry point every Qwen35-family
/// linear layer reaches (sc-24443).
///
/// Shapes: `q`, `k` are `[B, T, Hk, Dk]`; `v` is `[B, T, Hv, Dv]`; `g` (the per-step gate from
/// [`compute_g`]) and `beta` are `[B, T, Hv]`; `state` (the carried recurrent state, or `None` to
/// start from zeros) is `[B, Hv, Dv, Dk]`. Returns the per-step output `y` `[B, T, Hv, Dv]` (in
/// `q`'s dtype) and the final `state` `[B, Hv, Dv, Dk]` (in the carried state's dtype, or `q`'s
/// when starting from zeros) — feed `state` back in for the next chunk / decode step.
///
/// GQA: when `Hv > Hk` each key/query head pairs with `Hv / Hk` value heads (`Hv` must be a
/// multiple of `Hk`).
///
/// Dispatch (the kernel and chunked routes accumulate in f32 whatever the input dtype, the op
/// route in the inputs' dtype, which Qwen35 makes f32):
/// - **GPU, any `T`, `Dk ≤ `[`KERNEL_MAX_DK`]** — decode (`T = 1`), speculative verify (`T = M`)
///   and prefill: the fused Metal recurrence ([`gated_delta_kernel`]), one dispatch per
///   [`KERNEL_MAX_STEPS`] tokens with the state in registers. It is **bit-identical** to the f32
///   op-by-op reference [`gated_delta_recurrence_ops`] (SW-6139: same IEEE operation per step, no
///   contraction, and MLX's own row-reduction order for both `Dk` dot products — see
///   `GDN_KERNEL_SOURCE`), so switching it off ([`GDN_KERNEL`](crate::switches::GDN_KERNEL))
///   never changes a token. It is measured faster than the chunkwise form on Metal at every
///   length (release, Qwen3.6-27B linear-layer dims `Hk = 16, Hv = 48, Dk = Dv = 128`: 1.7 ms vs
///   2.7 ms at 512 tokens, 7.3 ms vs 11.3 ms at 2048, against 40 / 161 ms for the op loop),
///   whereas MLX runs f32 GEMMs as TF32 on NAX GPUs (M5+), which puts the chunkwise form ~2e-3
///   off the reference there. A wider `Dk` (whose MLX reduction spans several simdgroups) takes
///   the op-by-op reference, counted with reason `shape`.
///   With the kernel switched off ([`GDN_KERNEL`](crate::switches::GDN_KERNEL)) a GPU stream runs
///   the op-by-op reference (the pre-sc-24443 path), not the chunkwise form, whose TF32 GEMMs are
///   not exact there.
/// - **CPU stream, `T ≥ `[`CHUNKED_PREFILL_MIN_TOKENS`]** — the chunkwise-parallel form
///   ([`gated_delta_chunked`]; a custom Metal kernel cannot run off the GPU, and the CPU GEMMs are
///   exact f32), unless the MLX defaults-table row turns it off (`gdn_chunked_prefill`).
/// - **CPU stream, shorter `T`** — the op-by-op reference.
///
/// The recurrent state layout is unchanged by every path: `[B, Hv, Dv, Dk]`, the value-major form
/// `y = S · q` reads. This entry point returns the **final** state only; a forward that must be
/// able to roll back to any of its tokens (a speculative verify step feeding the DeltaNet
/// checkpoint ring, sc-24435) takes [`gated_delta_recurrence_checkpointed`] instead, so decode and
/// prefill never pay for per-token states.
pub fn gated_delta_recurrence(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
) -> Result<(Array, Array)> {
    use super::fused::{
        note_fused, note_reference, REASON_CPU_STREAM, REASON_DISABLED, REASON_SHAPE,
    };
    #[cfg(test)]
    if FORCE_OPS_REFERENCE.with(|f| f.get()) {
        note_reference(super::fused::REASON_FORCED_REFERENCE);
        return gated_delta_recurrence_ops(q, k, v, g, beta, state);
    }
    let t = q.shape()[1];
    // Resolve the stream once: the device check and the kernel dispatch must see the same one
    // (the task-local stream when set, which need not be on the process default device).
    let stream = Stream::task_local_or_default();
    // Each route counts in the request's fused-primitive report (E3): the fused Metal kernel, or
    // — off the GPU or in composable/differentiable mode — the chunkwise or op-by-op reference forms.
    let (y, next) = if mlx_layers::is_composable_mode() {
        note_reference(REASON_DISABLED);
        if core_llm::defaults::MLX.gdn_chunked_prefill && t >= CHUNKED_PREFILL_MIN_TOKENS {
            gated_delta_chunked(q, k, v, g, beta, state)?
        } else {
            return gated_delta_recurrence_ops(q, k, v, g, beta, state);
        }
    } else if stream_is_gpu(&stream) {
        if !crate::switches::GDN_KERNEL.enabled() {
            note_reference(REASON_DISABLED);
            return gated_delta_recurrence_ops(q, k, v, g, beta, state);
        }
        if !kernel_serves(q.shape()[3]) {
            note_reference(REASON_SHAPE);
            return gated_delta_recurrence_ops(q, k, v, g, beta, state);
        }
        note_fused();
        let (y, next, _) = kernel_segmented(q, k, v, g, beta, state, &stream, false)?;
        (y, next)
    } else if core_llm::defaults::MLX.gdn_chunked_prefill && t >= CHUNKED_PREFILL_MIN_TOKENS {
        note_reference(REASON_CPU_STREAM);
        gated_delta_chunked(q, k, v, g, beta, state)?
    } else {
        note_reference(REASON_CPU_STREAM);
        return gated_delta_recurrence_ops(q, k, v, g, beta, state);
    };
    let state_dtype = state.map_or(q.dtype(), Array::dtype);
    Ok((cast_to(y, q.dtype())?, cast_to(next, state_dtype)?))
}

/// [`gated_delta_recurrence`] that also returns the state **after every token**: `(y, final_state,
/// states)` with `states` `[B, T, Hv, Dv, Dk]` (row `t` is the state a step starting right after
/// token `t` is seeded with; row `T - 1` equals `final_state`). The per-token rows are the
/// DeltaNet checkpoint ring's input (sc-24435): a partially accepted speculative verify step
/// restores the row of its last kept token instead of replaying a forward.
///
/// Dispatch: on a GPU stream the fused kernel's checkpoint variant (the same bit-exact per-step
/// arithmetic as [`gated_delta_kernel`], plus one state-row write per token; `Dk` above
/// [`KERNEL_MAX_DK`] takes the op loop, reason `shape`); off the GPU the op-by-op reference,
/// collecting its per-step states. Meant for verify widths (a handful of tokens) —
/// `states` holds `T` full recurrent states. Dtypes follow [`gated_delta_recurrence`]: `y` in
/// `q`'s dtype, both state outputs in the carried state's (or `q`'s from zeros).
pub fn gated_delta_recurrence_checkpointed(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
) -> Result<(Array, Array, Array)> {
    let stream = Stream::task_local_or_default();
    #[cfg(test)]
    let force_ops = FORCE_OPS_REFERENCE.with(|f| f.get());
    #[cfg(not(test))]
    let force_ops = false;
    let gpu = stream_is_gpu(&stream);
    let enabled = crate::switches::GDN_KERNEL.enabled();
    let serves = kernel_serves(q.shape()[3]);
    let (y, next, states) = if !force_ops && gpu && enabled && serves {
        super::fused::note_fused();
        let (y, next, states) = kernel_segmented(q, k, v, g, beta, state, &stream, true)?;
        (
            y,
            next,
            states.expect("the checkpoint kernel returns per-token states"),
        )
    } else {
        super::fused::note_reference(if force_ops {
            super::fused::REASON_FORCED_REFERENCE
        } else if !gpu {
            super::fused::REASON_CPU_STREAM
        } else if !enabled {
            super::fused::REASON_DISABLED
        } else {
            super::fused::REASON_SHAPE
        });
        let (y, next, states) = ops_recurrence(q, k, v, g, beta, state, true)?;
        (y, next, states.expect("collected per-token states"))
    };
    let state_dtype = state.map_or(q.dtype(), Array::dtype);
    Ok((
        cast_to(y, q.dtype())?,
        cast_to(next, state_dtype)?,
        cast_to(states, state_dtype)?,
    ))
}

/// The most tokens one [`gated_delta_kernel`] dispatch runs: a longer sequence is split into
/// dispatches carrying the state, so no single command stays on the GPU long enough to approach
/// the Metal watchdog (a dispatch is ~15 ms at Qwen3.6-27B dims) however long the prompt is.
pub const KERNEL_MAX_STEPS: i32 = 4096;

/// The widest key head [`gated_delta_kernel`] serves. MLX reduces a row of up to 512 elements in
/// one 32-lane simdgroup (`row_reduce_small` / `row_reduce_simple` / `row_reduce_looped` all
/// launch 32 threads per row there), an order the kernel replays exactly; a wider row is split
/// across simdgroups through threadgroup memory, which the kernel does not replay — so it takes
/// the op-by-op reference rather than an inexact fused path. Every shipped Qwen35-family model
/// has `Dk = 128`.
pub const KERNEL_MAX_DK: i32 = 512;

/// Whether the fused kernel serves key-head width `dk` bit-identically (see [`KERNEL_MAX_DK`]).
pub fn kernel_serves(dk: i32) -> bool {
    (1..=KERNEL_MAX_DK).contains(&dk)
}

/// [`gated_delta_kernel`] (or, with `checkpoint`, its per-token-state variant) over `T` in
/// dispatches of at most [`KERNEL_MAX_STEPS`] tokens. Returns `(y, final_state, states)`, `states`
/// `Some` exactly when `checkpoint`.
#[allow(clippy::too_many_arguments)]
fn kernel_segmented(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
    stream: &Stream,
    checkpoint: bool,
) -> Result<(Array, Array, Option<Array>)> {
    let t = q.shape()[1];
    if t <= KERNEL_MAX_STEPS {
        return kernel_on(q, k, v, g, beta, state, stream, checkpoint);
    }
    let mut state = state.cloned();
    let mut ys = Vec::new();
    let mut all_states = Vec::new();
    let mut start = 0;
    while start < t {
        let end = (start + KERNEL_MAX_STEPS).min(t);
        let part = |x: &Array| slice_axis(x, 1, start, end);
        let (y, next, states) = kernel_on(
            &part(q)?,
            &part(k)?,
            &part(v)?,
            &part(g)?,
            &part(beta)?,
            state.as_ref(),
            stream,
            checkpoint,
        )?;
        ys.push(y);
        all_states.extend(states);
        state = Some(next);
        start = end;
    }
    let refs: Vec<&Array> = ys.iter().collect();
    let states = if checkpoint {
        let refs: Vec<&Array> = all_states.iter().collect();
        Some(concatenate_axis(&refs, 1)?)
    } else {
        None
    };
    Ok((
        concatenate_axis(&refs, 1)?,
        state.expect("t > 0 ran a segment"),
        states,
    ))
}

/// The shortest sequence [`gated_delta_recurrence`] runs chunkwise on a CPU stream (one full
/// chunk); shorter ones take the op-by-op reference.
pub const CHUNKED_PREFILL_MIN_TOKENS: i32 = GDN_CHUNK;

/// Tokens per chunk of the chunkwise-parallel form (the flash-linear-attention default).
const GDN_CHUNK: i32 = 64;

/// Chunks whose intra-chunk work is batched into one graph before the carried state and outputs
/// are evaluated: bounds the prefill's transient to `GDN_SEGMENT_CHUNKS · GDN_CHUNK` tokens'
/// `[C, C]` matrices however long the prompt is (the role `EVAL_CHUNK` plays in the ops path).
const GDN_SEGMENT_CHUNKS: i32 = 8;

#[cfg(test)]
thread_local! {
    /// Test-only switch routing [`gated_delta_recurrence`] to the op-by-op reference on this thread,
    /// so a model-level test can compare the production dispatch against the reference path.
    static FORCE_OPS_REFERENCE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Test-only switch routing [`prepare_gdn_recurrence_inputs`], [`rms_norm_gated`] and the
    /// kernels of [`decode_kernels`](super::decode_kernels) onto the unfused op-by-op path on this
    /// thread, so parity proofs can compare fused kernels against the op chain on the same GPU
    /// stream.
    static FORCE_UNFUSED_PREP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with [`gated_delta_recurrence`] forced onto the op-by-op reference (this thread only).
#[cfg(test)]
pub(crate) fn with_ops_reference<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_OPS_REFERENCE.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCE_OPS_REFERENCE.with(|c| c.replace(true)));
    f()
}

/// Run `f` with GDN prep kernels and fused gated RMSNorm disabled on this thread (test parity seam).
#[cfg(test)]
pub(crate) fn with_unfused_prep<R>(f: impl FnOnce() -> R) -> R {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCE_UNFUSED_PREP.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(FORCE_UNFUSED_PREP.with(|c| c.replace(true)));
    f()
}

/// Which recurrence implementation ran — recorded (test builds only) at each implementation's
/// entry, so a test can assert the route [`gated_delta_recurrence`] took, not just its numbers.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    /// One fused Metal kernel dispatch (a long run records one per segment).
    Kernel,
    /// One dispatch of the fused kernel's per-token-state (checkpoint) variant.
    CheckpointKernel,
    /// Single-dispatch fused Metal tree verify recurrence kernel (`SW-7354`).
    TreeKernel,
    /// One call of the chunkwise-parallel form.
    Chunked,
    /// One call of the op-by-op reference.
    Ops,
}

#[cfg(test)]
thread_local! {
    static ROUTES: std::cell::RefCell<Option<Vec<Route>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn record(route: Route) {
    ROUTES.with(|r| {
        if let Some(routes) = r.borrow_mut().as_mut() {
            routes.push(route);
        }
    });
}

/// Run `f`, returning every [`Route`] a recurrence implementation recorded on this thread.
#[cfg(test)]
pub(crate) fn recording_routes<R>(f: impl FnOnce() -> R) -> (R, Vec<Route>) {
    let previous = ROUTES.with(|r| r.replace(Some(Vec::new())));
    let out = f();
    let routes = ROUTES.with(|r| r.replace(previous)).unwrap_or_default();
    (out, routes)
}

fn cast_to(x: Array, dtype: Dtype) -> Result<Array> {
    Ok(if x.dtype() == dtype {
        x
    } else {
        x.as_dtype(dtype)?
    })
}

/// File-scope prelude of the fused recurrence ([`GDN_KERNEL_SOURCE`]'s MLX `header`).
///
/// - `#pragma clang fp contract(off)`: MLX JIT-compiles custom kernels in Metal's *safe* math
///   mode, whose default (`-ffp-contract=on`) still fuses `a + b * c` written as one expression
///   into an FMA (one rounding where the op chain's separate `multiply` and `add` kernels round
///   twice) — the SW-6139 divergence. The body also writes every product and sum as its own
///   statement, so it stays unfused even where the pragma were ignored.
/// - `sceneworks_gdn_row_sum`: the sum of one state row's `Dk` products in exactly the order
///   MLX's GPU `sum` over the last axis of a row-contiguous f32 `[B, Hv, Dv, Dk]` tensor adds
///   them (mlx v0.32.0 `backend/metal/reduce.cpp` + `kernels/reduction/reduce_row.h`,
///   `REDUCE_N_READS = 4`; every accumulator starts at `+0` and adds `x + total`):
///   * `Dk ≤ 64` → `row_reduce_small` (one output per thread: `non_row_reductions = 1 ≤ 8`): a
///     single left-to-right sum over the whole row. Lane `l` holds elements `4l .. 4l + 3`, so
///     every lane replays it by shuffling each lane's four products in in lane order.
///   * `64 < Dk ≤ 512` → `row_reduce_simple` (≥ 32 rows) or `row_reduce_looped` (fewer), both
///     with a 32-thread threadgroup and the same per-thread loop: thread `l` adds, in order,
///     elements `128·b + 4l + i` for blocks `b` and `i = 0..3` (the ragged last block keeps only
///     elements `< Dk`), then one `simd_sum` across the 32 lanes (`simdgroups_per_threadgroup =
///     1`, so no threadgroup-memory stage). The kernel lays the state row out the same way
///     (register `r` of lane `l` is element `128·(r/4) + 4l + r%4`), so each lane's partial and
///     the `simd_sum` see exactly MLX's operands in MLX's lanes.
const GDN_KERNEL_HEADER: &str = r#"
#pragma clang fp contract(off)

template <int Dk, int NR>
inline float sceneworks_gdn_row_sum(const thread float* part, const int lane) {
    float total = 0.0f;
    if (Dk <= 64) {
        for (int src = 0; src < (Dk + 3) / 4; ++src) {
            for (int i = 0; i < 4; ++i) {
                const float x = simd_shuffle(part[i], ushort(src));
                if (4 * src + i < Dk) {
                    total = total + x;
                }
            }
        }
        return total;
    }
    for (int r = 0; r < NR; ++r) {
        const int s = (r / 4) * 128 + 4 * lane + (r % 4);
        if (s < Dk) {
            total = total + part[r];
        }
    }
    return simd_sum(total);
}
"#;

/// The fused recurrence body — **bit-identical** to the f32 op-by-op reference
/// ([`gated_delta_recurrence_ops`] / `delta_step`) for every `Dk ≤ `[`KERNEL_MAX_DK`] (SW-6139).
///
/// Provenance (SW-F287 E10): the launch shape (one simdgroup per state row, the row in registers
/// across all `T` steps, GQA by head index, pointer walk) follows `mlx_lm.models.gated_delta`'s
/// Metal kernel (MIT, Copyright © 2023-2025 Apple Inc.); the arithmetic and reduction order are
/// rewritten here against this crate's op chain.
///
/// One SIMD group (32 lanes) owns one `(batch, value head, value row)` state row `S[dv, :]`,
/// `NR = 4·⌈Dk/128⌉` registers per lane laid out as MLX's row reduction reads the row (see
/// [`GDN_KERNEL_HEADER`]). Per step, with every value f32 (inputs of any float dtype widen
/// exactly) and each line one IEEE-rounded operation, as the op chain's kernels compute it:
///
/// ```text
///   s1[e] = S[e] · g                         multiply(state, g)
///   p[e]  = s1[e] · k[e]                     multiply(state, k)
///   kv    = row_sum(p)                       sum_axis(-1), MLX's order
///   d0    = v − kv ;  δ = d0 · β             subtract, multiply
///   u[e]  = k[e] · δ ;  S[e] = s1[e] + u[e]  multiply(k, δ), add
///   r[e]  = S[e] · q[e] ;  y = row_sum(r)    multiply(state, q), sum_axis(-1)
/// ```
///
/// `y` and `state_out` are f32.
const GDN_KERNEL_SOURCE: &str = r#"
    const uint n = thread_position_in_grid.z;
    const uint b_idx = n / Hv;
    const uint hv_idx = n % Hv;
    const uint hk_idx = hv_idx / (Hv / Hk);
    constexpr int n_per_t = 4 * ((Dk + 127) / 128);
    const int lane = thread_position_in_threadgroup.x;
    const uint dv_idx = thread_position_in_grid.y;
    const int steps = t_len;

    auto q_ = q + (b_idx * steps * Hk + hk_idx) * Dk;
    auto k_ = k + (b_idx * steps * Hk + hk_idx) * Dk;
    auto v_ = v + (b_idx * steps * Hv + hv_idx) * Dv;
    auto y_ = y + (b_idx * steps * Hv + hv_idx) * Dv;
    auto g_ = g + b_idx * steps * Hv + hv_idx;
    auto beta_ = beta + b_idx * steps * Hv + hv_idx;
    auto i_state = state_in + (n * Dv + dv_idx) * Dk;
    auto o_state = state_out + (n * Dv + dv_idx) * Dk;
    // @checkpoint-init

    float st[n_per_t];
    float part[n_per_t];
    for (int i = 0; i < n_per_t; ++i) {
        const int s = (i / 4) * 128 + 4 * lane + (i % 4);
        st[i] = s < Dk ? static_cast<float>(i_state[s]) : 0.0f;
    }
    for (int t = 0; t < steps; ++t) {
        const float decay = static_cast<float>(g_[0]);
        for (int i = 0; i < n_per_t; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            part[i] = 0.0f;
            if (s < Dk) {
                const float decayed = st[i] * decay;
                st[i] = decayed;
                const float recalled = decayed * static_cast<float>(k_[s]);
                part[i] = recalled;
            }
        }
        const float kv_mem = sceneworks_gdn_row_sum<Dk, n_per_t>(part, lane);
        const float residual = static_cast<float>(v_[dv_idx]) - kv_mem;
        const float delta = residual * static_cast<float>(beta_[0]);
        // @probe-step
        for (int i = 0; i < n_per_t; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            part[i] = 0.0f;
            if (s < Dk) {
                const float rank1 = static_cast<float>(k_[s]) * delta;
                const float updated = st[i] + rank1;
                st[i] = updated;
                const float readout = updated * static_cast<float>(q_[s]);
                part[i] = readout;
            }
        }
        const float out = sceneworks_gdn_row_sum<Dk, n_per_t>(part, lane);
        if (thread_index_in_simdgroup == 0) {
            y_[dv_idx] = out;
        }
        // @checkpoint-step
        q_ += Hk * Dk;
        k_ += Hk * Dk;
        v_ += Hv * Dv;
        y_ += Hv * Dv;
        g_ += Hv;
        beta_ += Hv;
    }
    for (int i = 0; i < n_per_t; ++i) {
        const int s = (i / 4) * 128 + 4 * lane + (i % 4);
        if (s < Dk) {
            o_state[s] = st[i];
        }
    }
"#;

/// The checkpoint variant's extra lines: `states` `[B, T, Hv, Dv, Dk]` receives each lane's slice of
/// the state row after every step — the same registers the final `state_out` write reads, so row
/// `T - 1` is bit-identical to `state_out`.
const GDN_CHECKPOINT_INIT: &str =
    "    auto c_state = states + ((b_idx * steps * Hv + hv_idx) * Dv + dv_idx) * Dk;";
const GDN_CHECKPOINT_STEP: &str = r#"        for (int i = 0; i < n_per_t; ++i) {
            const int s = (i / 4) * 128 + 4 * lane + (i % 4);
            if (s < Dk) {
                c_state[s] = st[i];
            }
        }
        c_state += Hv * Dv * Dk;"#;

/// The splice markers of [`GDN_KERNEL_SOURCE`].
const CHECKPOINT_INIT_MARKER: &str = "    // @checkpoint-init";
const CHECKPOINT_STEP_MARKER: &str = "        // @checkpoint-step";

/// [`GDN_KERNEL_SOURCE`] with the per-token state writes spliced in (built once).
fn checkpoint_kernel_source() -> &'static str {
    static SOURCE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SOURCE.get_or_init(|| {
        let (init, step) = (CHECKPOINT_INIT_MARKER, CHECKPOINT_STEP_MARKER);
        assert!(
            GDN_KERNEL_SOURCE.matches(init).count() == 1
                && GDN_KERNEL_SOURCE.matches(step).count() == 1,
            "the gated-delta kernel source lost a checkpoint splice marker"
        );
        GDN_KERNEL_SOURCE
            .replace(init, GDN_CHECKPOINT_INIT)
            .replace(step, GDN_CHECKPOINT_STEP)
    })
}

/// The gated delta recurrence as one fused Metal kernel (decode `T = 1`, verify `T = M`, or any
/// `T`): the whole `T`-step loop runs on the GPU with the state in registers, bit-identical to
/// the f32 op-by-op reference (`GDN_KERNEL_SOURCE`). Shapes as [`gated_delta_recurrence`];
/// inputs may be f32/bf16/f16 and are accumulated in f32; returns `(y [B,T,Hv,Dv], state
/// [B,Hv,Dv,Dk])`, **both f32**. Dispatches on the task-local default stream (else the default
/// device's), which must be a GPU stream. `Dk` above [`KERNEL_MAX_DK`] is refused.
pub fn gated_delta_kernel(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
) -> Result<(Array, Array)> {
    let (y, next, _) = kernel_on(
        q,
        k,
        v,
        g,
        beta,
        state,
        &Stream::task_local_or_default(),
        false,
    )?;
    Ok((y, next))
}

/// [`gated_delta_kernel`] dispatched on `stream` (a GPU stream). With `checkpoint` it runs the
/// variant that also writes every token's state, returned as `Some([B, T, Hv, Dv, Dk])` (f32).
#[allow(clippy::too_many_arguments)]
fn kernel_on(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
    stream: &Stream,
    checkpoint: bool,
) -> Result<(Array, Array, Option<Array>)> {
    #[cfg(test)]
    record(if checkpoint {
        Route::CheckpointKernel
    } else {
        Route::Kernel
    });
    let mut out = if checkpoint {
        launch_kernel(
            "sceneworks_gated_delta_step_checkpoint_exact",
            checkpoint_kernel_source(),
            &["y", "state_out", "states"],
            &[KernelExtra::PerTokenState],
            [q, k, v, g, beta],
            state,
            stream,
        )?
    } else {
        launch_kernel(
            "sceneworks_gated_delta_step_exact",
            GDN_KERNEL_SOURCE,
            &["y", "state_out"],
            &[],
            [q, k, v, g, beta],
            state,
            stream,
        )?
    };
    let states = if checkpoint {
        Some(out.pop().expect("three checkpoint-kernel outputs"))
    } else {
        None
    };
    let next = out.pop().expect("two kernel outputs");
    let y = out.pop().expect("two kernel outputs");
    Ok((y, next, states))
}

/// An output a kernel variant adds after `y` and `state_out`.
#[derive(Clone, Copy)]
enum KernelExtra {
    /// `[B, T, Hv, Dv, Dk]`: the state after every token.
    PerTokenState,
    /// `[B, T, Hv, Dv]`: one per-row value per token (the test-only probe variant).
    #[cfg(test)]
    PerTokenRow,
}

/// Compile (once per name and source — MLX caches the library) and dispatch one variant of the
/// fused recurrence: outputs `y` `[B,T,Hv,Dv]`, `state_out` `[B,Hv,Dv,Dk]`, then `extra`, all
/// f32. Refuses a `Dk` the kernel does not replay MLX's reduction for ([`KERNEL_MAX_DK`]).
fn launch_kernel(
    name: &str,
    source: &str,
    outputs: &[&str],
    extra: &[KernelExtra],
    [q, k, v, g, beta]: [&Array; 5],
    state: Option<&Array>,
    stream: &Stream,
) -> Result<Vec<Array>> {
    let qs = q.shape();
    let (b, t, hk, dk) = (qs[0], qs[1], qs[2], qs[3]);
    let vs = v.shape();
    let (hv, dv) = (vs[2], vs[3]);
    if !kernel_serves(dk) {
        return Err(Error::Unsupported(format!(
            "gated_delta_kernel: Dk = {dk} is outside the bit-exact kernel's 1..={KERNEL_MAX_DK}"
        )));
    }
    let state = match state {
        Some(s) => s.clone(),
        None => zeros_state(b, hv, dv, dk, Dtype::Float32)?,
    };
    let steps = Array::from_int(t);
    let kernel = MetalKernel::with_options(
        name,
        &["q", "k", "v", "g", "beta", "state_in", "t_len"],
        outputs,
        source,
        GDN_KERNEL_HEADER,
        true,
        false,
    )?;
    // Four value rows per threadgroup when they divide `Dv` (the grid is exact either way).
    let rows = if dv % 4 == 0 {
        4
    } else if dv % 2 == 0 {
        2
    } else {
        1
    };
    let mut dispatch = kernel
        .apply()
        .inputs([q, k, v, g, beta, &state, &steps])
        .output_shape([b, t, hv, dv], Dtype::Float32)
        .output_shape([b, hv, dv, dk], Dtype::Float32);
    for e in extra {
        dispatch = match e {
            KernelExtra::PerTokenState => dispatch.output_shape([b, t, hv, dv, dk], Dtype::Float32),
            #[cfg(test)]
            KernelExtra::PerTokenRow => dispatch.output_shape([b, t, hv, dv], Dtype::Float32),
        };
    }
    let out = dispatch
        .template_arg("Dk", dk)
        .template_arg("Dv", dv)
        .template_arg("Hk", hk)
        .template_arg("Hv", hv)
        .launch(
            name,
            &[q, k, v, g, beta, &state, &steps],
            [32, dv, b * hv],
            [32, rows, 1],
        )?
        .run_device(stream)?;
    Ok(out)
}

/// The gated delta recurrence in its **chunkwise-parallel** form (the WY / flash-linear-attention
/// `chunk_gated_delta_rule` formulation), for prefill. Shapes as [`gated_delta_recurrence`];
/// inputs of any float dtype are computed in f32 and `(y, state)` are returned **f32**.
///
/// Within a chunk of `C` tokens starting from state `S₀`, with `Γᵢ = ∏_{j≤i} gⱼ` (a cumulative
/// sum of `ln g`), the per-token deltas `δᵢ = βᵢ(vᵢ − gᵢSᵢ₋₁kᵢ)` solve the unit-lower-triangular
/// system `(I + A) Δ = V_β − (K_β Γ) S₀ᵀ` with `Aᵢⱼ = βᵢ (Γᵢ/Γⱼ) kᵢ·kⱼ` (`i > j`), so with
/// `T = (I + A)⁻¹`, `U = T V_β` and `W = T (K_β Γ)` (all chunks at once):
///
/// ```text
///   Δ    = U − W S₀ᵀ
///   Y    = (Q Γ) S₀ᵀ + ((Q Kᵀ) ⊙ Γᵢ/Γⱼ, j ≤ i) Δ
///   S_C  = Γ_C S₀ + Δᵀ (K Γ_C/Γ)
/// ```
///
/// Only the `S₀ → S_C` hand-off is sequential (one step per chunk, not per token). `T` is built
/// by block doubling — `T₂ₛ = Tₛ − Tₛ Eₛ Tₛ`, `Eₛ` the part of `A` inside the `2s`-diagonal
/// blocks but outside the `s`-diagonal ones — which is exact block forward substitution. Every
/// exponent is `≤ 0` (`g ∈ (0, 1]`), so nothing overflows; a gate that underflowed to 0 is
/// clamped to the smallest normal f32 before its log.
pub fn gated_delta_chunked(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
) -> Result<(Array, Array)> {
    #[cfg(test)]
    record(Route::Chunked);
    let f32 = Dtype::Float32;
    let c = GDN_CHUNK;
    let qs = q.shape();
    let (b, t, hk, dk) = (qs[0], qs[1], qs[2], qs[3]);
    let vs = v.shape();
    let (hv, dv) = (vs[2], vs[3]);
    let (q, k) = if hv != hk {
        let r = hv / hk;
        (repeat_heads(q, r)?, repeat_heads(k, r)?)
    } else {
        (q.clone(), k.clone())
    };

    // Pad T to whole chunks with inert steps (g = 1, β = 0, k = q = v = 0 leave the state as is),
    // then lay every tensor out per head and chunk: [B, Hv, nC, C, ·].
    let n_chunks = (t + c - 1) / c;
    let pad = n_chunks * c - t;
    let heads_first = |x: &Array, fill: f32, d: i32| -> Result<Array> {
        let x = x.as_dtype(f32)?;
        let x = if pad > 0 {
            let mut shape = x.shape().to_vec();
            shape[1] = pad;
            let filler = mlx_rs::ops::full::<f32>(&shape, Array::from_f32(fill))?;
            concatenate_axis(&[&x, &filler], 1)?
        } else {
            x
        };
        if d == 0 {
            // [B, Tp, Hv] → [B, Hv, nC, C]
            Ok(x.transpose_axes(&[0, 2, 1])?
                .reshape(&[b, hv, n_chunks, c])?)
        } else {
            // [B, Tp, Hv, D] → [B, Hv, nC, C, D]
            Ok(x.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, hv, n_chunks, c, d])?)
        }
    };
    let q = heads_first(&q, 0.0, dk)?;
    let k = heads_first(&k, 0.0, dk)?;
    let v = heads_first(v, 0.0, dv)?;
    let g = heads_first(g, 1.0, 0)?;
    let beta = heads_first(beta, 0.0, 0)?;

    let masks = ChunkMasks::new(c)?;
    let mut state = match state {
        Some(s) => s.as_dtype(f32)?,
        None => zeros_state(b, hv, dv, dk, f32)?,
    };
    let mut ys: Vec<Array> = Vec::with_capacity(n_chunks as usize);
    let mut seg_start = 0;
    while seg_start < n_chunks {
        let n = GDN_SEGMENT_CHUNKS.min(n_chunks - seg_start);
        let seg = |x: &Array| -> Result<Array> { slice_axis(x, 2, seg_start, seg_start + n) };
        let (qc, kc, vc, gc, bc) = (seg(&q)?, seg(&k)?, seg(&v)?, seg(&g)?, seg(&beta)?);

        // Intra-chunk work, batched over the segment's chunks: [B, Hv, n, C, ·].
        let log_g = mlx_rs::ops::log(&mlx_rs::ops::maximum(
            &gc,
            Array::from_f32(f32::MIN_POSITIVE),
        )?)?;
        let cum = log_g.cumsum(-1, None, None)?; // ln Γᵢ           [B,Hv,n,C]
        let gamma = exp(&cum)?; // Γᵢ                              [B,Hv,n,C]
        let diff = subtract(&cum.expand_dims(-1)?, &cum.expand_dims(-2)?)?; // ln Γᵢ − ln Γⱼ
        let decay = multiply(
            &exp(&mlx_rs::ops::minimum(&diff, Array::from_f32(0.0))?)?,
            &masks.lower,
        )?; // Γᵢ/Γⱼ for j ≤ i, else 0                            [B,Hv,n,C,C]
        let k_t = kc.swap_axes(-1, -2)?;
        let kb = multiply(&kc, &bc.expand_dims(-1)?)?; // β k
        let a = multiply(
            &multiply(&mlx_rs::ops::matmul(&kb, &k_t)?, &decay)?,
            &masks.strict,
        )?; // Aᵢⱼ, i > j
        let tinv = unit_lower_inverse(&a, &masks)?; // (I + A)⁻¹
        let w = mlx_rs::ops::matmul(&tinv, &multiply(&kb, &gamma.expand_dims(-1)?)?)?; // [..,C,Dk]
        let u = mlx_rs::ops::matmul(&tinv, &multiply(&vc, &bc.expand_dims(-1)?)?)?; // [..,C,Dv]
        let q_gamma = multiply(&qc, &gamma.expand_dims(-1)?)?; // Q Γ
        let qk = multiply(&mlx_rs::ops::matmul(&qc, &k_t)?, &decay)?; // causal (Q Kᵀ) ⊙ Γᵢ/Γⱼ
        let last = slice_axis(&cum, -1, c - 1, c)?; // ln Γ_C          [B,Hv,n,1]
        let k_tail = multiply(&kc, &exp(&subtract(&last, &cum)?)?.expand_dims(-1)?)?; // K Γ_C/Γ
        let chunk_decay = exp(&last)?; // Γ_C                          [B,Hv,n,1]

        // The sequential hand-off, one step per chunk.
        for i in 0..n {
            let pick = |x: &Array| -> Result<Array> {
                Ok(slice_axis(x, 2, i, i + 1)?.squeeze_axes(&[2])?)
            };
            let s_t = state.swap_axes(-1, -2)?; // S₀ᵀ [B,Hv,Dk,Dv]
            let delta = subtract(&pick(&u)?, &mlx_rs::ops::matmul(&pick(&w)?, &s_t)?)?; // [B,Hv,C,Dv]
            let y = add(
                &mlx_rs::ops::matmul(&pick(&q_gamma)?, &s_t)?,
                &mlx_rs::ops::matmul(&pick(&qk)?, &delta)?,
            )?; // [B,Hv,C,Dv]
            let carried = multiply(&state, &pick(&chunk_decay)?.expand_dims(-1)?)?; // Γ_C S₀
            state = add(
                &carried,
                &mlx_rs::ops::matmul(&delta.swap_axes(-1, -2)?, &pick(&k_tail)?)?,
            )?; // + Δᵀ (K Γ_C/Γ)
            ys.push(y);
        }
        seg_start += n;
        if seg_start < n_chunks && !mlx_layers::is_composable_mode() {
            // Materialize this segment's outputs and the carried state so its [C, C] transients
            // free before the next segment is built.
            MlxExecPolicy::new().materialize_all(ys.iter().chain(std::iter::once(&state)))?;
        }
    }
    let refs: Vec<&Array> = ys.iter().collect();
    let y = concatenate_axis(&refs, 2)?; // [B,Hv,Tp,Dv]
    let y = slice_axis(&y, 2, 0, t)?.transpose_axes(&[0, 2, 1, 3])?; // [B,T,Hv,Dv]
    Ok((y, state))
}

/// Constant `[C, C]` masks of the chunkwise form, plus the block-doubling bands.
struct ChunkMasks {
    /// `1` where `j ≤ i`.
    lower: Array,
    /// `1` where `j < i`.
    strict: Array,
    /// The identity.
    eye: Array,
    /// For each doubling level `s` (1, 2, 4, …, C/2): `1` where `i, j` share a `2s` block but
    /// not an `s` block.
    bands: Vec<Array>,
}

impl ChunkMasks {
    fn new(c: i32) -> Result<Self> {
        let n = c as usize;
        let build = |f: &dyn Fn(usize, usize) -> bool| -> Array {
            let data: Vec<f32> = (0..n * n)
                .map(|x| if f(x / n, x % n) { 1.0 } else { 0.0 })
                .collect();
            Array::from_slice(&data, &[c, c])
        };
        let mut bands = Vec::new();
        let mut s = 1usize;
        while s < n {
            bands.push(build(&|i, j| i / (2 * s) == j / (2 * s) && i / s != j / s));
            s *= 2;
        }
        Ok(Self {
            lower: build(&|i, j| j <= i),
            strict: build(&|i, j| j < i),
            eye: build(&|i, j| i == j),
            bands,
        })
    }
}

/// `(I + A)⁻¹` for strictly-lower-triangular `A` `[…, C, C]` by block doubling:
/// `T₁ = I`, `T₂ₛ = Tₛ − Tₛ (A ⊙ bandₛ) Tₛ` — exact, since `bandₛ` holds exactly the one
/// off-diagonal block each `2s` block adds and `Eₛ Tₛ Eₛ = 0`.
fn unit_lower_inverse(a: &Array, masks: &ChunkMasks) -> Result<Array> {
    let mut inv = broadcast_to(&masks.eye, a.shape())?;
    for band in &masks.bands {
        let e = multiply(a, band)?;
        let correction = mlx_rs::ops::matmul(&mlx_rs::ops::matmul(&inv, &e)?, &inv)?;
        inv = subtract(&inv, &correction)?;
    }
    Ok(inv)
}

/// `x[.., start..end, ..]` along `axis` (negative counts from the end).
fn slice_axis(x: &Array, axis: i32, start: i32, end: i32) -> Result<Array> {
    let idx: Vec<i32> = (start..end).collect();
    let arr = Array::from_slice(&idx, &[idx.len() as i32]);
    Ok(x.take_axis(&arr, axis)?)
}

/// The op-by-op gated delta recurrence — a faithful port of the `mlx_lm.models.gated_delta` ops
/// path (`gated_delta_ops` / `_gated_delta_step_ops`), one graph node group per token. It is the
/// **numeric reference** the fused kernel and the chunked form are tested against, and the path
/// [`gated_delta_recurrence`] takes off the GPU. Shapes as [`gated_delta_recurrence`]; the math runs
/// in the inputs' dtype.
pub fn gated_delta_recurrence_ops(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
) -> Result<(Array, Array)> {
    let (y, next, _) = ops_recurrence(q, k, v, g, beta, state, false)?;
    Ok((y, next))
}

/// [`gated_delta_recurrence_ops`], optionally also returning every step's state stacked
/// `[B, T, Hv, Dv, Dk]` (`collect`).
#[allow(clippy::too_many_arguments)]
fn ops_recurrence(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
    collect: bool,
) -> Result<(Array, Array, Option<Array>)> {
    #[cfg(test)]
    record(Route::Ops);
    let qs = q.shape();
    let (b, t, hk, dk) = (qs[0], qs[1], qs[2], qs[3]);
    let vs = v.shape();
    let (hv, dv) = (vs[2], vs[3]);

    // GQA: repeat each of the Hk key/query heads to the Hv value heads (contiguous, matching
    // `mx.repeat(q, Hv/Hk, axis=-2)`): expand → broadcast → reshape, the engine's GQA idiom.
    let (q, k) = if hv != hk {
        let r = hv / hk;
        (repeat_heads(q, r)?, repeat_heads(k, r)?)
    } else {
        (q.clone(), k.clone())
    };

    let mut state = match state {
        Some(s) => s.clone(),
        None => zeros_state(b, hv, dv, dk, q.dtype())?,
    };

    // The recurrence is sequential, so the whole `t`-step graph is built before the caller's single
    // `eval` at the end of the forward. Every step eagerly allocates index arrays (one Metal buffer
    // each, via `slice_time`'s gather) that stay live until that eval — so on a long sequence the live
    // buffer count grows without bound and trips the Metal allocator's resource limit, surfacing as a
    // spurious "expected a non-empty mlx_array" from the next gather (a high-res image expands to
    // thousands of vision tokens × the decoder's many linear layers). Force the outputs + carried
    // state every `EVAL_CHUNK` steps so MLX materializes and frees the chunk's transients, bounding
    // peak buffers to one chunk. Decode (`t == 1`) and short prefills never reach the cadence, so their
    // graphs — and the per-step sync cost `sc-7469` warned against — are unchanged.
    const EVAL_CHUNK: i32 = 256;
    let mut ys: Vec<Array> = Vec::with_capacity(t as usize);
    let mut states: Vec<Array> = Vec::new();
    let mut flushed = 0usize;
    for ti in 0..t {
        let qt = slice_time(&q, ti)?; // [B,Hv,Dk]
        let kt = slice_time(&k, ti)?; // [B,Hv,Dk]
        let vt = slice_time(v, ti)?; // [B,Hv,Dv]
        let gt = slice_time(g, ti)?; // [B,Hv]
        let bt = slice_time(beta, ti)?; // [B,Hv]
        let (y, next) = delta_step(&qt, &kt, &vt, &gt, &bt, &state, b, hv, dk, dv)?;
        state = next;
        if collect {
            states.push(state.expand_dims(1)?); // [B,1,Hv,Dv,Dk]
        }
        ys.push(y.expand_dims(1)?); // [B,1,Hv,Dv]
        if (ti + 1) % EVAL_CHUNK == 0 && !mlx_layers::is_composable_mode() {
            // Force this chunk's outputs + the carried state (which transitively pins every step's
            // index/intermediate arrays) so they free before the next chunk.
            MlxExecPolicy::new()
                .materialize_all(ys[flushed..].iter().chain(std::iter::once(&state)))?;
            flushed = ys.len();
        }
    }
    let refs: Vec<&Array> = ys.iter().collect();
    let y = concatenate_axis(&refs, 1)?; // [B,T,Hv,Dv]
    let states = if collect {
        let refs: Vec<&Array> = states.iter().collect();
        Some(concatenate_axis(&refs, 1)?) // [B,T,Hv,Dv,Dk]
    } else {
        None
    };
    Ok((y, state, states))
}

/// Causal depthwise short convolution over `[B, S, C]` with per-channel kernel `weight` `[C, K]`
/// (the HF/MLX depthwise `Conv1d`, no bias), left-seeded by `conv_state` `[B, K-1, C]` (the previous
/// step's tail). Returns `(silu(conv) [B,S,C], new_conv_state [B,K-1,C])` — a port of the Qwen3-Next
/// short-conv path: `out[b,s,c] = silu(Σ_j weight[c,j] · concat(conv_state, x)[b, s+j, c])`. Mixing
/// q/k/v through this 1-D conv before the recurrence is what gives Gated DeltaNet its local context.
pub fn causal_depthwise_conv(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
) -> Result<(Array, Array)> {
    let (out, trace) = causal_depthwise_conv_traced(x, weight, conv_state)?;
    Ok((out, trace.tail_after(trace.tokens() - 1)?))
}

/// The conv input of one forward — `[conv_state ‖ x]`, `[B, S+K-1, C]` — from which the conv tail
/// **after any token** of the forward is a slice: the state after token `ti` (0-based) is rows
/// `ti+1 .. ti+K` ([`tail_after`](Self::tail_after)). [`causal_depthwise_conv_traced`] returns it so
/// the DeltaNet checkpoint ring (sc-24435) can restore any token's conv state without recomputing
/// the conv.
#[derive(Clone, Debug)]
pub struct ConvTrace {
    cat: Array,
    tokens: i32,
    tail: i32,
}

impl ConvTrace {
    /// Tokens `S` of the forward this trace belongs to.
    pub fn tokens(&self) -> i32 {
        self.tokens
    }

    /// Rows of one conv tail (`K - 1`).
    pub fn tail_len(&self) -> i32 {
        self.tail
    }

    /// The conv tail after token `ti` (0-based) of this forward — the `[B, K-1, C]` state a step
    /// starting right after that token is seeded with. `ti` outside `0..tokens()` is an error.
    pub fn tail_after(&self, ti: i32) -> Result<Array> {
        if ti < 0 || ti >= self.tokens {
            return Err(Error::Msg(format!(
                "ConvTrace: token {ti} outside a {}-token forward",
                self.tokens
            )));
        }
        slice_seq(&self.cat, ti + 1, ti + 1 + self.tail)
    }

    /// Extract a single batch row `[1, K - 1 + S, C]` from a batched conv trace `[B, K - 1 + S, C]`.
    pub fn slice_batch(&self, row: i32) -> Result<Self> {
        let b = self.cat.shape()[0];
        if row < 0 || row >= b {
            return Err(Error::Msg(format!(
                "ConvTrace::slice_batch: row {row} outside batch {b}"
            )));
        }
        let cat = if b == 1 {
            self.cat.clone()
        } else {
            slice_axis(&self.cat, 0, row, row + 1)?
        };
        Ok(Self {
            cat,
            tokens: self.tokens,
            tail: self.tail,
        })
    }

    #[cfg(test)]
    pub(crate) fn from_raw(cat: Array, tokens: i32, tail: i32) -> Self {
        Self { cat, tokens, tail }
    }
}

/// [`causal_depthwise_conv`] returning the [`ConvTrace`] (the conv input) instead of only the final
/// tail, so the caller can take the tail after **every** token.
pub fn causal_depthwise_conv_traced(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
) -> Result<(Array, ConvTrace)> {
    causal_depthwise_conv_traced_impl(x, weight, conv_state, false)
}

/// Frozen HF Conv1d precision: accumulate taps in F32, narrow the convolution
/// result before SiLU, and retain the original input-dtype cache trace.
pub fn causal_depthwise_conv_traced_f32_accum(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
) -> Result<(Array, ConvTrace)> {
    causal_depthwise_conv_traced_impl(x, weight, conv_state, true)
}

/// [`causal_depthwise_conv_traced`] / [`causal_depthwise_conv_traced_f32_accum`] for the profiles
/// that run [`decode_kernels`](super::decode_kernels), computing the tokens of a decode or verify
/// step in one kernel. Falls back to the unfused op chain off-GPU, in composable mode, for
/// `s > CHAIN_CONV_MAX_S`, or with [`GDN_KERNEL`](crate::switches::GDN_KERNEL) off.
pub(crate) fn causal_depthwise_conv_traced_fused(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
    accumulate_f32: bool,
) -> Result<(Array, ConvTrace)> {
    let s = x.shape()[1];
    if super::decode_kernels::kernel_stream().is_some() && s <= CHAIN_CONV_MAX_S {
        let parents: Vec<i32> = (-1..s - 1).collect();
        let fused = try_fused_gdn_tree_conv1d(x, weight, conv_state, &parents, accumulate_f32)?;
        if let Some((out, cat)) = fused {
            let trace = ConvTrace {
                cat,
                tokens: s,
                tail: weight.shape()[1] - 1,
            };
            return Ok((out, trace));
        }
    }
    causal_depthwise_conv_traced_impl(x, weight, conv_state, accumulate_f32)
}

fn causal_depthwise_conv_traced_impl(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
    accumulate_f32: bool,
) -> Result<(Array, ConvTrace)> {
    let s = x.shape()[1];
    let kk = weight.shape()[1]; // kernel size K (weight is [C, K])
    let cat = concatenate_axis(&[conv_state, x], 1)?; // [B, S+K-1, C]
    let out = depthwise_conv_windows(&cat, x.dtype(), weight, accumulate_f32, |j| {
        slice_seq(&cat, j, j + s) // cat[:, j:j+S, :] → [B,S,C]
    })?;
    Ok((
        out,
        ConvTrace {
            cat,
            tokens: s,
            tail: kk - 1,
        },
    ))
}

/// A causal depthwise conv whose taps are `dilation` rows apart, then SiLU, rounding as the frozen
/// Transformers path does. `cat` `[B, (K - 1) * dilation + S, C]` is the input after the rows
/// before it, `weight` `[C, K]`; returns `[B, S, C]`.
pub(crate) fn dilated_causal_depthwise_conv(
    cat: &Array,
    weight: &Array,
    dilation: i32,
) -> Result<Array> {
    let s = cat.shape()[1] - (weight.shape()[1] - 1) * dilation;
    depthwise_conv_windows(cat, cat.dtype(), weight, true, |j| {
        slice_seq(cat, j * dilation, j * dilation + s)
    })
}

/// The short conv's arithmetic over caller-chosen input windows: `window(j)` is the `[B, S, C]`
/// input each output row multiplies with tap `j` (`0` the oldest). One body for the linear conv
/// (contiguous slices) and the tree conv (each row's ancestor rows), so both round identically.
fn depthwise_conv_windows(
    cat: &Array,
    out_dtype: Dtype,
    weight: &Array,
    accumulate_f32: bool,
    window: impl Fn(i32) -> Result<Array>,
) -> Result<Array> {
    let c = cat.shape()[2];
    let kk = weight.shape()[1];
    let mut acc: Option<Array> = None;
    for j in 0..kk {
        let window = window(j)?;
        let wj = weight
            .take_axis(Array::from_slice(&[j], &[1]), 1)? // weight[:, j] → [C,1]
            .reshape(&[1, 1, c])?; // → [1,1,C] (broadcast over B,S)
        let term = if accumulate_f32 {
            multiply(
                &window.as_dtype(Dtype::Float32)?,
                &wj.as_dtype(Dtype::Float32)?,
            )?
        } else {
            multiply(&window, &wj)?
        };
        acc = Some(match acc {
            None => term,
            Some(a) => add(&a, &term)?,
        });
    }
    let acc = acc.expect("conv kernel size must be >= 1");
    let acc = if accumulate_f32 {
        acc.as_dtype(out_dtype)?
    } else {
        acc
    };
    Ok(if accumulate_f32 {
        // HF's fused SiLU computes from the narrowed Conv1d output in F32.
        // MLX's BF16 sigmoid/multiply expression has an extra sigmoid rounding.
        silu(&acc.as_dtype(Dtype::Float32)?)?.as_dtype(out_dtype)?
    } else {
        silu(acc)?
    }) // [B,S,C]
}

// ---------------------------------------------------------------------------------------------
// Tree verification (feature SW-F328, story SW-6914).
// ---------------------------------------------------------------------------------------------

pub use core_llm::TreePlan;

/// [`TreePlan::conv_windows`] for a `k`-tap kernel as the tensor index type the tree conv gathers
/// with.
pub fn tree_conv_windows(plan: &TreePlan, k: i32) -> Vec<Vec<i32>> {
    plan.conv_windows(k as usize)
        .into_iter()
        .map(|w| w.into_iter().map(|i| i as i32).collect())
        .collect()
}

/// [`causal_depthwise_conv_traced`] over a verify **tree**: each row convolves its own ancestor
/// rows (and the pre-step `conv_state` above the anchor) per [`TreePlan::conv_windows`] instead
/// of the rows packed before it. Returns `(silu(conv) [B, rows, C], [conv_state ‖ x])`.
pub fn tree_depthwise_conv(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
    windows: &[Vec<i32>],
    accumulate_f32: bool,
) -> Result<(Array, Array)> {
    let cat = concatenate_axis(&[conv_state, x], 1)?;
    let out = depthwise_conv_windows(&cat, x.dtype(), weight, accumulate_f32, |j| {
        let idx: Vec<i32> = windows.iter().map(|w| w[j as usize]).collect();
        Ok(cat.take_axis(Array::from_slice(&idx, &[idx.len() as i32]), 1)?)
    })?;
    Ok((out, cat))
}

/// Single-dispatch GPU causal tree conv1d + SiLU backed by [`TreePlan::parents`] (`SW-7354`),
/// falling back cleanly to [`tree_depthwise_conv`] off-GPU or when fused kernels are disabled.
pub fn tree_depthwise_conv_for_plan(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
    plan: &TreePlan,
    windows: &[Vec<i32>],
    accumulate_f32: bool,
) -> Result<(Array, Array)> {
    let parents: Vec<i32> = plan
        .parents
        .iter()
        .map(|p| p.map_or(-1i32, |v| v as i32))
        .collect();
    if let Some((out, cat)) =
        try_fused_gdn_tree_conv1d(x, weight, conv_state, &parents, accumulate_f32)?
    {
        return Ok((out, cat));
    }
    tree_depthwise_conv(x, weight, conv_state, windows, accumulate_f32)
}

const TREE_CONV_MAX_K: i32 = 16;
/// Tokens of a decode or verify step, which the tree kernel convolves as a tree with one branch.
const CHAIN_CONV_MAX_S: i32 = 16;

fn try_fused_gdn_tree_conv1d(
    x: &Array,
    weight: &Array,
    conv_state: &Array,
    parents: &[i32],
    accumulate_f32: bool,
) -> Result<Option<(Array, Array)>> {
    let stream = Stream::task_local_or_default();
    if force_unfused_prep()
        || mlx_layers::is_composable_mode()
        || !stream_is_gpu(&stream)
        || !crate::switches::GDN_KERNEL.enabled()
        || !is_supported_float(x.dtype())
        || conv_state.dtype() != x.dtype()
        || weight.dtype() != x.dtype()
        || x.ndim() != 3
        || weight.ndim() != 2
        || conv_state.ndim() != 3
    {
        return Ok(None);
    }
    let sh = x.shape();
    let (b, r, c) = (sh[0], sh[1], sh[2]);
    let wsh = weight.shape();
    let k = wsh[1];
    if b != 1
        || r <= 0
        || r as usize != parents.len()
        || c <= 0
        || wsh[0] != c
        || !(2..=TREE_CONV_MAX_K).contains(&k)
        || conv_state.shape() != [1, k - 1, c]
    {
        return Ok(None);
    }
    let parents_arr = Array::from_slice(parents, &[r]);
    let r_len_arr = Array::from_int(r);
    let l = r + k - 1;
    #[cfg(test)]
    super::decode_kernels::testing::count();
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    let mut outs = GDN_TREE_CONV_KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sceneworks_gdn_tree_conv1d",
                    &["conv_state", "x", "w", "parents", "r_len"],
                    &["cat_out", "out"],
                    GDN_TREE_CONV_SOURCE,
                    GDN_PREP_HEADER,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("gdn_tree_conv1d kernel: {e}")))?;
        let tg = gdn_1d_threadgroup(c as usize);
        let grid_x = ((c + tg - 1) / tg) * tg;
        Ok(kernel
            .apply()
            .inputs([conv_state, x, weight, &parents_arr, &r_len_arr])
            .output_shape([1, l, c], x.dtype())
            .output_shape([1, r, c], x.dtype())
            .template_arg("T", x.dtype())
            .template_arg("K", k)
            .template_arg("C", c)
            .template_arg("ACCUMULATE_F32", accumulate_f32)
            .launch(
                "sceneworks_gdn_tree_conv1d",
                &[conv_state, x, weight, &parents_arr, &r_len_arr],
                [grid_x, l, 1],
                [tg, 1, 1],
            )?
            .run_device(&stream)?)
    })?;
    let out = outs.pop().expect("two gdn_tree_conv1d outputs");
    let cat = outs.pop().expect("two gdn_tree_conv1d outputs");
    Ok(Some((out, cat)))
}

/// Threadgroup Y simdgroup factor and static threadgroup row capacity for [`sceneworks_gdn_tree_verify`].
pub(crate) fn tree_verify_geometry(dk: i32, dv: i32) -> (i32, i32) {
    let tg_y = if dk <= 128 && dv >= 2 { 2 } else { 1 };
    let r_cap = if dk <= 256 { 17 } else { 16 };
    (tg_y, r_cap)
}

/// Maximum Metal threadgroup shared-memory budget (32 KiB on Apple Silicon GPUs).
pub(crate) const METAL_THREADGROUP_SHARED_LIMIT: usize = 32 * 1024;

/// Whether the single-dispatch fused tree verify kernel serves key width `dk`, value width `dv`,
/// and `rows` tree rows within Apple Silicon's 32 KiB threadgroup memory budget.
pub(crate) fn tree_verify_serves(dk: i32, dv: i32, rows: i32) -> bool {
    if !kernel_serves(dk) || dv <= 0 || rows <= 0 {
        return false;
    }
    let (tg_y, r_cap) = tree_verify_geometry(dk, dv);
    let smem_bytes = (tg_y as usize)
        .saturating_mul(r_cap as usize)
        .saturating_mul(dk as usize)
        .saturating_mul(4);
    rows <= r_cap && smem_bytes <= METAL_THREADGROUP_SHARED_LIMIT
}

#[allow(clippy::too_many_arguments)]
fn try_fused_gdn_tree_verify(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: Option<&Array>,
    plan: &TreePlan,
) -> Result<Option<Array>> {
    #[cfg(test)]
    if FORCE_OPS_REFERENCE.with(|f| f.get()) {
        return Ok(None);
    }
    let stream = Stream::task_local_or_default();
    if mlx_layers::is_composable_mode()
        || !stream_is_gpu(&stream)
        || !crate::switches::GDN_KERNEL.enabled()
    {
        return Ok(None);
    }
    let qs = q.shape();
    let vs = v.shape();
    if qs.len() != 4 || vs.len() != 4 {
        return Ok(None);
    }
    let (b, r, hk, dk) = (qs[0], qs[1], qs[2], qs[3]);
    let (vb, vr, hv, dv) = (vs[0], vs[1], vs[2], vs[3]);
    if b != 1
        || vb != 1
        || r != vr
        || r as usize != plan.rows()
        || hk <= 0
        || hv <= 0
        || hv % hk != 0
        || !tree_verify_serves(dk, dv, r)
    {
        return Ok(None);
    }
    let parents_i32: Vec<i32> = plan
        .parents
        .iter()
        .map(|p| p.map_or(-1i32, |v| v as i32))
        .collect();
    let parents_arr = Array::from_slice(&parents_i32, &[r]);
    let r_len_arr = Array::from_int(r);
    let (tg_y, r_cap) = tree_verify_geometry(dk, dv);
    let has_state = state.is_some();
    let state_in = state.unwrap_or(q);
    let dv_grid = ((dv + tg_y - 1) / tg_y) * tg_y;
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    #[cfg(test)]
    record(Route::TreeKernel);
    let mut outs = GDN_TREE_VERIFY_KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sceneworks_gdn_tree_verify",
                    &["q", "k", "v", "g", "beta", "state_in", "parents", "r_len"],
                    &["y"],
                    GDN_TREE_VERIFY_SOURCE,
                    GDN_KERNEL_HEADER,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("gdn_tree_verify kernel: {e}")))?;
        Ok(kernel
            .apply()
            .inputs([q, k, v, g, beta, state_in, &parents_arr, &r_len_arr])
            .output_shape([1, r, hv, dv], Dtype::Float32)
            .template_arg("Dk", dk)
            .template_arg("Dv", dv)
            .template_arg("Hk", hk)
            .template_arg("Hv", hv)
            .template_arg("R_CAP", r_cap)
            .template_arg("TG_Y", tg_y)
            .template_arg("HAS_STATE", has_state)
            .launch(
                "sceneworks_gdn_tree_verify",
                &[q, k, v, g, beta, state_in, &parents_arr, &r_len_arr],
                [32, dv_grid, hv],
                [32, tg_y, 1],
            )?
            .run_device(&stream)?)
    })?;
    let y = outs.pop().expect("single gdn_tree_verify output");
    Ok(Some(cast_to(y, q.dtype())?))
}

/// Compact per-row replay data for a pending tree verify forward (`SW-7354`): stores only the
/// rank-1 vectors `(k, v, g, beta)` + conv trace (`~47 MiB` across all 48 27B layers at `R = 17`
/// vs `~2.45 GiB` for full `[R, Hv, Dv, Dk]` SSM states), replaying only the accepted branch on
/// [`DeltaNetCache::commit_tree`].
#[derive(Clone, Debug)]
struct TreeStates {
    /// The conv input `[conv_state ‖ tree rows]`.
    cat: Array,
    /// Every row's conv taps ([`TreePlan::conv_windows`]).
    windows: Vec<Vec<i32>>,
    /// Per-row normalized key vectors `[1, R, Hk, Dk]` (`Float32`).
    k: Array,
    /// Per-row value vectors `[1, R, Hv, Dv]` (`Float32`).
    v: Array,
    /// Per-row decay scalars `[1, R, Hv]` (`Float32`).
    g: Array,
    /// Per-row update rates `[1, R, Hv]` (`Float32`).
    beta: Array,
    /// State dtype to preserve when committing.
    state_dtype: Dtype,
}

fn try_fused_rms_norm_gated(
    x: &Array,
    weight: &Array,
    gate: &Array,
    eps: f32,
) -> Result<Option<Array>> {
    let stream = Stream::task_local_or_default();
    if force_unfused_prep()
        || mlx_layers::is_composable_mode()
        || !stream_is_gpu(&stream)
        || !crate::switches::GDN_KERNEL.enabled()
        || !is_supported_float(x.dtype())
        || x.dtype() != weight.dtype()
        || x.dtype() != gate.dtype()
        || x.ndim() < 1
        || x.shape() != gate.shape()
        || x.size() == 0
    {
        return Ok(None);
    }
    let dv = *x.shape().last().expect("ndim >= 1");
    if dv <= 0 || weight.shape() != [dv] {
        return Ok(None);
    }
    let Ok(total_rows) = i32::try_from(x.size() / (dv as usize)) else {
        return Ok(None);
    };
    if total_rows <= 0 {
        return Ok(None);
    }
    mlx_rs::transforms::compile::prepare_retained_compilation_thread();
    let eps_arr = Array::from_f32(eps);
    let total_rows_arr = Array::from_int(total_rows);
    let mut outs = GDN_RMS_NORM_GATED_KERNEL.with(|cell| -> Result<Vec<Array>> {
        let kernel = cell
            .get_or_init(|| {
                MetalKernel::with_options(
                    "sceneworks_rms_norm_gated",
                    &["x", "weight", "gate", "eps_in", "total_rows"],
                    &["out"],
                    GDN_RMS_NORM_GATED_SOURCE,
                    GDN_PREP_HEADER,
                    true,
                    false,
                )
                .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("rms_norm_gated kernel: {e}")))?;
        let tg_y = if total_rows % 4 == 0 {
            4
        } else if total_rows % 2 == 0 {
            2
        } else {
            1
        };
        Ok(kernel
            .apply()
            .inputs([x, weight, gate, &eps_arr, &total_rows_arr])
            .output_shape(x.shape().to_vec(), x.dtype())
            .template_arg("T", x.dtype())
            .template_arg("Dv", dv)
            .launch(
                "sceneworks_rms_norm_gated",
                &[x, weight, gate, &eps_arr, &total_rows_arr],
                [32, total_rows, 1],
                [32, tg_y, 1],
            )?
            .run_device(&stream)?)
    })?;
    Ok(Some(outs.pop().expect("single rms_norm_gated output")))
}

/// Gated RMSNorm (`Qwen3NextRMSNormGated`): `rms_norm(x, weight, eps) · silu(gate)`. Applied to the
/// delta-net output before the out-projection (`x`, `gate`, and `weight` share the head-value dim).
pub fn rms_norm_gated(x: &Array, weight: &Array, gate: &Array, eps: f32) -> Result<Array> {
    if let Some(out) = try_fused_rms_norm_gated(x, weight, gate, eps)? {
        return Ok(out);
    }
    let normed = mlx_rs::fast::rms_norm(x, weight, eps)?;
    Ok(multiply(&normed, &silu(gate)?)?)
}

/// The recurrent state of one Gated DeltaNet layer — the linear-attention analog of a KV-cache slot
/// (the Mamba/SSM cache). It holds the short-conv tail `conv_state` `[B, K-1, conv_dim]` and the
/// delta-rule `ssm_state` `[B, Hv, Dv, Dk]`, both **fixed size** in sequence length (unlike the
/// growing KV cache). A hybrid decoder keeps one of these per linear layer alongside a
/// [`KvCache`](super::KvCache) per full-attention layer (the decoder assembles the mixed list).
///
/// ## The checkpoint ring (sc-24435)
/// A recurrence cannot be inverted, so rolling the layer back after a rejected speculative draft
/// needs the state *as it was* at the kept position. [`arm_checkpoints`](Self::arm_checkpoints)
/// opens a **checkpoint window** at the current position: it keeps the live state there, and
/// every forward until the window closes keeps the state after each of its tokens — a multi-token
/// forward runs [`gated_delta_recurrence_checkpointed`] and keeps its `[B, T, Hv, Dv, Dk]` output
/// as produced (no copy), a single-token forward keeps its final state (which *is* its per-token
/// state), and each keeps its conv input ([`ConvTrace`]). [`rollback_to`](Self::rollback_to) any
/// position from the window start to the current one selects that state: no replay forward, no
/// copy of the cache. The window spans any number of forwards (a verify step is one; a draft
/// model's autoregressive proposal is several) and closes on a rollback,
/// [`close_checkpoints`](Self::close_checkpoints), [`update`](Self::update) or
/// [`reset`](Self::reset); the next forward after that drops what it kept. A window records at
/// most the `max_tokens` it was armed with: a forward that would take it past that is refused
/// ([`Error::CheckpointWindowFull`]) before it runs. Holding a window of `N` tokens costs `N + 1`
/// recurrent states and about `N + 2K` conv rows per layer on top of the live state — what
/// request admission prices for the speculative width, whose `width + 1` tokens are the cap the
/// speculative engine arms. Forwards outside a window (prefill, plain decode) take the
/// final-state-only [`gated_delta_recurrence`] and pay nothing.
#[derive(Clone, Debug, Default)]
pub struct DeltaNetCache {
    /// The short-conv history (previous `K-1` tokens), or `None` before the first step.
    pub conv_state: Option<Array>,
    /// The delta-rule recurrent state, or `None` before the first step.
    pub ssm_state: Option<Array>,
    offset: i32,
    /// The open or last-closed checkpoint window.
    window: Option<CheckpointWindow>,
    /// Positions the next forward outside a checkpoint window captures its state at
    /// ([`capture_at`](DeltaNetCache::capture_at) /
    /// [`capture_at_many`](DeltaNetCache::capture_at_many)), if any.
    captures: Vec<i32>,
    /// `(position, conv_state, ssm_state)` entries the last forward captured, or the forwards up to
    /// `capture_end` ([`capture_across`](DeltaNetCache::capture_across)).
    captured: Vec<(i32, Array, Array)>,
    capture_end: i32,
    /// The per-row states of a tree verify forward not yet kept or dropped (feature SW-F328).
    tree: Option<TreeStates>,
    /// The tree the next forward verifies ([`arm_tree`](DeltaNetCache::arm_tree)).
    tree_plan: Option<std::sync::Arc<TreePlan>>,
}

/// A checkpoint window: the state at `start` and the per-token states of every forward since.
#[derive(Clone, Debug)]
struct CheckpointWindow {
    /// The position the window was opened at.
    start: i32,
    /// The most tokens the window records; a forward past it is refused.
    max_tokens: i32,
    /// The live `(conv_state, ssm_state)` at `start` (`None` on a cache that has not run).
    at_start: Option<(Array, Array)>,
    /// The forwards recorded since `start`, in order and contiguous.
    chunks: Vec<Checkpoints>,
    /// Whether forwards are still being recorded.
    open: bool,
}

/// One recorded forward's per-token states: positions `base + 1 ..= base + T`.
#[derive(Clone, Debug)]
struct Checkpoints {
    /// The position the forward started at.
    base: i32,
    /// `[B, T, Hv, Dv, Dk]` — row `t` is the state after position `base + t + 1`.
    ssm: Array,
    /// The forward's conv input.
    conv: ConvTrace,
}

impl Checkpoints {
    fn end(&self) -> i32 {
        self.base + self.conv.tokens()
    }
}

impl DeltaNetCache {
    /// An empty cache (no conv history, zero recurrent state).
    pub fn new() -> Self {
        Self::default()
    }

    /// Positions consumed so far (the linear-layer analog of [`KvCache::offset`](super::KvCache::offset)).
    pub fn offset(&self) -> i32 {
        self.offset
    }

    /// Store the post-step `(conv_state, ssm_state)` and advance the position by `step` tokens.
    /// The positions stepped over are not restorable (any checkpoint window is dropped).
    pub fn update(&mut self, conv_state: Array, ssm_state: Array, step: i32) {
        self.conv_state = Some(conv_state);
        self.ssm_state = Some(ssm_state);
        self.offset += step;
        self.window = None;
    }

    /// Open a checkpoint window at the current position (dropping any previous one): the state
    /// here and after every token of each forward until the window closes stays restorable by
    /// [`rollback_to`](Self::rollback_to). The window records at most `max_tokens` tokens: a
    /// forward that would record more is [`Error::CheckpointWindowFull`] and leaves the cache
    /// untouched.
    pub fn arm_checkpoints(&mut self, max_tokens: i32) {
        self.window = Some(CheckpointWindow {
            start: self.offset,
            max_tokens,
            at_start: self.live_state().map(|(c, s)| (c.clone(), s.clone())),
            chunks: Vec::new(),
            open: true,
        });
    }

    /// Drop the checkpoint window, open or closed, keeping only the live state: the cache can
    /// then return to no earlier position. What a cross-turn prefix-cache entry holds (sc-24437)
    /// — its state exists only at its own position, and it is charged exactly the live state.
    pub fn discard_checkpoints(&mut self) {
        self.window = None;
        self.captured.clear();
    }

    /// Stop recording: later forwards run the final-state-only recurrence and drop the window.
    /// Its positions stay restorable until then.
    pub fn close_checkpoints(&mut self) {
        if let Some(w) = self.window.as_mut() {
            w.open = false;
        }
    }

    /// Whether this cache currently has an open checkpoint window recording per-token states.
    pub fn is_recording(&self) -> bool {
        self.window.as_ref().is_some_and(|w| w.open)
    }

    /// Push every recorded `(conv.cat, ssm)` array in an open checkpoint window so sequential layer
    /// streaming evaluates and detaches them at the layer boundary without pinning streamed weights.
    pub fn push_checkpoint_arrays(&self, out: &mut Vec<Array>) {
        if let Some(w) = self.window.as_ref().filter(|w| w.open) {
            for chunk in &w.chunks {
                out.push(chunk.conv.cat.clone());
                out.push(chunk.ssm.clone());
            }
        }
    }

    /// Validate that an open checkpoint window can record `t` additional tokens before running a
    /// batched recurrence step.
    pub fn check_recording_capacity(&self, t: i32) -> Result<()> {
        if let Some(w) = self.window.as_ref().filter(|w| w.open) {
            let recorded = self.checkpointed_tokens();
            if recorded + t > w.max_tokens {
                return Err(Error::CheckpointWindowFull {
                    recorded,
                    requested: t,
                    max_tokens: w.max_tokens,
                });
            }
        }
        Ok(())
    }

    /// Store one batched step's per-token checkpoints (`ssm_states`: `[1, T, Hv, Dv, Dk]`, `conv`:
    /// `[1, K-1+T, C]`) together with its final `(next_conv, next_ssm)` and advance `offset` by
    /// `step`. When the window is not open, this behaves like [`update`](Self::update).
    pub fn record_batched_step(
        &mut self,
        conv: ConvTrace,
        ssm_states: Array,
        next_conv: Array,
        next_ssm: Array,
        step: i32,
    ) -> Result<()> {
        if !self.is_recording() {
            self.update(next_conv, next_ssm, step);
            return Ok(());
        }
        self.check_recording_capacity(step)?;
        self.record(conv, ssm_states);
        self.conv_state = Some(next_conv);
        self.ssm_state = Some(next_ssm);
        self.offset += step;
        Ok(())
    }

    /// Run the recurrence over the `T` tokens of one forward from the live state and advance the
    /// position by `T`. `conv` is this forward's conv trace (its last tail becomes the live conv
    /// state); `q`, `k`, `v`, `g`, `beta` are shaped as for [`gated_delta_recurrence`]. Returns
    /// `y` `[B, T, Hv, Dv]`.
    ///
    /// Inside an open checkpoint window the forward's per-token states are kept (a multi-token
    /// forward runs [`gated_delta_recurrence_checkpointed`]); otherwise it runs the
    /// final-state-only [`gated_delta_recurrence`] and drops any closed window, whose positions it
    /// has moved past. A forward that would take an open window past the `max_tokens` it was armed
    /// with is [`Error::CheckpointWindowFull`], refused before anything runs: the cache is
    /// untouched.
    pub fn advance(
        &mut self,
        conv: ConvTrace,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
    ) -> Result<Array> {
        let t = q.shape()[1];
        if conv.tokens() != t {
            return Err(Error::Msg(format!(
                "DeltaNetCache::advance: conv trace covers {} tokens, recurrence {t}",
                conv.tokens()
            )));
        }
        let recording = match self.window.as_ref() {
            Some(w) if w.open => {
                let recorded = self.checkpointed_tokens();
                if recorded + t > w.max_tokens {
                    return Err(Error::CheckpointWindowFull {
                        recorded,
                        requested: t,
                        max_tokens: w.max_tokens,
                    });
                }
                true
            }
            _ => false,
        };
        if !recording {
            // Released before the new graph is built. A live state restored from the window is a
            // lazy row gather that keeps it alive until evaluated — the hybrid cache schedules that
            // evaluation when it rolls back, so the window does not linger into this forward.
            self.window = None;
        }
        let conv_state = conv.tail_after(t - 1)?;
        let offset = self.offset;
        let mut pending = std::mem::take(&mut self.captures);
        let mut at_end = false;
        if offset < self.capture_end {
            at_end = !recording && pending.contains(&(offset + t));
            self.captures = pending
                .iter()
                .copied()
                .filter(|&p| p > offset + t)
                .collect();
        } else {
            self.captured.clear();
        }
        if recording {
            pending.clear();
        }
        let mut cuts: Vec<i32> = pending
            .into_iter()
            .filter(|&p| p > offset && p < offset + t)
            .collect();
        cuts.sort_unstable();
        cuts.dedup();
        let (y, ssm_state) = if !cuts.is_empty() {
            // Multiple boundaries inside one prefill (SW-F356 / sc-24446): split segment by
            // segment along `cuts` carrying `ssm`, saving each `(p, conv_tail, ssm)` without
            // disturbing the recurrence output or running extra forwards.
            let mut ys = Vec::with_capacity(cuts.len() + 1);
            let mut ssm = self.ssm_state.clone();
            let mut prev_b = 0i32;
            for p in cuts {
                let b = p - offset;
                let seg = |x: &Array| slice_axis(x, 1, prev_b, b);
                let (y_seg, at) = gated_delta_recurrence(
                    &seg(q)?,
                    &seg(k)?,
                    &seg(v)?,
                    &seg(g)?,
                    &seg(beta)?,
                    ssm.as_ref(),
                )?;
                self.captured.push((p, conv.tail_after(b - 1)?, at.clone()));
                ys.push(y_seg);
                ssm = Some(at);
                prev_b = b;
            }
            let seg = |x: &Array| slice_axis(x, 1, prev_b, t);
            let (y_tail, last) = gated_delta_recurrence(
                &seg(q)?,
                &seg(k)?,
                &seg(v)?,
                &seg(g)?,
                &seg(beta)?,
                ssm.as_ref(),
            )?;
            ys.push(y_tail);
            let refs: Vec<&Array> = ys.iter().collect();
            (concatenate_axis(&refs, 1)?, last)
        } else if recording && t > 1 {
            let (y, last, states) =
                gated_delta_recurrence_checkpointed(q, k, v, g, beta, self.ssm_state.as_ref())?;
            self.record(conv, states);
            (y, last)
        } else {
            let (y, last) = gated_delta_recurrence(q, k, v, g, beta, self.ssm_state.as_ref())?;
            if recording {
                // One token: its final state is its per-token state — kept, not recomputed.
                self.record(conv, last.expand_dims(1)?);
            }
            (y, last)
        };
        if at_end {
            self.captured
                .push((offset + t, conv_state.clone(), ssm_state.clone()));
        }
        self.conv_state = Some(conv_state);
        self.ssm_state = Some(ssm_state);
        self.offset += t;
        Ok(y)
    }

    /// Run the recurrence over a verify **tree** (feature SW-F328 / SW-7354): every row continues
    /// the state of its parent row (the live state for the anchor), so each row's output matches a
    /// linear decode of its branch. On Metal (`Dk <= KERNEL_MAX_DK`), runs in ONE single GPU kernel
    /// dispatch (`sceneworks_gdn_tree_verify`) holding intermediate row states on-chip in
    /// threadgroup memory (`0 B` global state allocation) while saving only compact rank-1 vectors
    /// `(k, v, g, beta)` for [`commit_tree`](Self::commit_tree). Falls back cleanly off-GPU or for
    /// oversized shapes.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_tree(
        &mut self,
        cat: Array,
        windows: Vec<Vec<i32>>,
        q: &Array,
        k: &Array,
        v: &Array,
        g: &Array,
        beta: &Array,
    ) -> Result<Array> {
        let plan = self
            .tree_plan
            .take()
            .ok_or_else(|| Error::Msg("DeltaNetCache::advance_tree: no tree armed".into()))?;
        let rows = plan.rows();
        if q.shape()[1] as usize != rows || windows.len() != rows {
            return Err(Error::Msg(format!(
                "DeltaNetCache::advance_tree: {} rows for a {rows}-row tree",
                q.shape()[1]
            )));
        }
        let y = if let Some(y_fused) =
            try_fused_gdn_tree_verify(q, k, v, g, beta, self.ssm_state.as_ref(), &plan)?
        {
            super::fused::note_fused();
            y_fused
        } else {
            let mut states: Vec<Option<Array>> = vec![None; rows];
            let mut ys: Vec<Array> = Vec::with_capacity(rows);
            let mut order: Vec<usize> = Vec::with_capacity(rows);
            for level in plan.levels() {
                let m = level.len() as i32;
                let idx: Vec<i32> = level.iter().map(|&r| r as i32).collect();
                let idx = Array::from_slice(&idx, &[m]);
                let batch = |x: &Array| -> Result<Array> {
                    let picked = x.take_axis(&idx, 1)?;
                    let mut shape = picked.shape().to_vec();
                    shape[0] = m;
                    shape[1] = 1;
                    Ok(picked.reshape(&shape)?)
                };
                let parents: Vec<&Array> = level
                    .iter()
                    .filter_map(|&r| plan.parents[r].and_then(|p| states[p].as_ref()))
                    .collect();
                let start = if parents.is_empty() {
                    self.ssm_state.clone()
                } else {
                    Some(concatenate_axis(&parents, 0)?)
                };
                let (y, next) = gated_delta_recurrence(
                    &batch(q)?,
                    &batch(k)?,
                    &batch(v)?,
                    &batch(g)?,
                    &batch(beta)?,
                    start.as_ref(),
                )?;
                for (i, &r) in level.iter().enumerate() {
                    states[r] = Some(next.take_axis(Array::from_slice(&[i as i32], &[1]), 0)?);
                }
                let sh = y.shape();
                ys.push(y.reshape(&[1, m, sh[2], sh[3]])?);
                order.extend(&level);
            }
            let mut inverse = vec![0i32; rows];
            for (packed, &row) in order.iter().enumerate() {
                inverse[row] = packed as i32;
            }
            concatenate_axis(&ys, 1)?.take_axis(Array::from_slice(&inverse, &[rows as i32]), 1)?
        };
        let state_dtype = self.ssm_state.as_ref().map_or(q.dtype(), Array::dtype);
        self.tree = Some(TreeStates {
            cat,
            windows,
            k: cast_to(k.clone(), Dtype::Float32)?,
            v: cast_to(v.clone(), Dtype::Float32)?,
            g: cast_to(g.clone(), Dtype::Float32)?,
            beta: cast_to(beta.clone(), Dtype::Float32)?,
            state_dtype,
        });
        Ok(y)
    }

    /// Verify the next forward's rows as `plan`'s tree (feature SW-F328): the layer's forward
    /// convolves and recurs along each row's branch ([`advance_tree`](Self::advance_tree)).
    pub fn arm_tree(&mut self, plan: std::sync::Arc<TreePlan>) {
        self.tree = None;
        self.tree_plan = Some(plan);
    }

    /// The tree the next forward verifies, when one is armed.
    pub fn armed_tree(&self) -> Option<std::sync::Arc<TreePlan>> {
        self.tree_plan.clone()
    }

    /// Keep the tree branch `path` (`path[0] == 0` anchor to last kept row) by replaying only those
    /// `path.len()` accepted rank-1 updates onto the live `ssm_state` in one recurrence launch
    /// (`SW-7354`), advancing the conv tail and offset cleanly. Any checkpoint window is dropped.
    pub fn commit_tree(&mut self, path: &[usize]) -> Result<()> {
        let row = *path
            .last()
            .ok_or_else(|| Error::Msg("DeltaNetCache::commit_tree: empty path".into()))?;
        let tree = self.tree.take().ok_or_else(|| {
            Error::Msg("DeltaNetCache::commit_tree: no tree forward to keep a branch of".into())
        })?;
        if row >= tree.windows.len() {
            return Err(Error::Msg(format!(
                "DeltaNetCache::commit_tree: row {row} outside {}-row tree",
                tree.windows.len()
            )));
        }
        for &r in path {
            if r >= tree.windows.len() {
                return Err(Error::Msg(format!(
                    "DeltaNetCache::commit_tree: path row {r} outside {}-row tree",
                    tree.windows.len()
                )));
            }
        }
        let taps = &tree.windows[row];
        let tail = Array::from_slice(&taps[1..], &[taps.len() as i32 - 1]);
        self.conv_state = Some(tree.cat.take_axis(&tail, 1)?);

        let path_i32: Vec<i32> = path.iter().map(|&r| r as i32).collect();
        let idx = Array::from_slice(&path_i32, &[path_i32.len() as i32]);
        let kp = tree.k.take_axis(&idx, 1)?;
        let vp = tree.v.take_axis(&idx, 1)?;
        let gp = tree.g.take_axis(&idx, 1)?;
        let bp = tree.beta.take_axis(&idx, 1)?;
        let (_, next_ssm) =
            gated_delta_recurrence(&kp, &kp, &vp, &gp, &bp, self.ssm_state.as_ref())?;
        self.ssm_state = Some(cast_to(next_ssm, tree.state_dtype)?);
        self.offset += path.len() as i32;
        self.window = None;
        Ok(())
    }

    /// Drop a tree forward's per-row states (and an armed tree the forward never reached),
    /// keeping the live state (feature SW-F328).
    pub fn abort_tree(&mut self) {
        self.tree = None;
        self.tree_plan = None;
    }

    /// Bytes a pending tree forward holds (its conv input and compact replay vectors).
    pub fn tree_bytes(&self) -> usize {
        self.tree.as_ref().map_or(0, |t| {
            t.cat.nbytes() + t.k.nbytes() + t.v.nbytes() + t.g.nbytes() + t.beta.nbytes()
        })
    }

    /// Ask the next forward to capture the state after `position` — a boundary strictly inside
    /// that forward, which runs outside a checkpoint window (a prefill) — so the prefix cache can
    /// snapshot the layer there without splitting the prefill into two forwards (sc-24446).
    pub fn capture_at(&mut self, position: i32) {
        self.captures = vec![position];
    }

    /// Ask the next forward outside a checkpoint window to capture states at every boundary in
    /// `positions` strictly inside that forward (SW-F356).
    pub fn capture_at_many(&mut self, positions: &[i32]) {
        self.captures = positions.to_vec();
    }

    /// The prefill that the pending captures belong to runs in several forwards, up to position
    /// `end`: each takes the boundaries it passes or stops at and leaves the rest to the next, and
    /// the captured states stay until a forward past `end`. Without a pending capture this does
    /// nothing, so that the steps of a reply do not keep the prompt's states.
    pub fn capture_across(&mut self, end: i32) {
        if !self.captures.is_empty() {
            self.capture_end = end;
        }
    }

    /// Drop any pending [`capture_at`](Self::capture_at) /
    /// [`capture_at_many`](Self::capture_at_many) the last forward did not consume: a later
    /// forward must never capture a stale boundary.
    pub fn clear_capture(&mut self) {
        self.captures.clear();
        self.capture_end = 0;
    }

    /// The captured states, for a caller that computes them.
    pub(crate) fn captured_arrays(&self) -> impl Iterator<Item = &Array> {
        self.captured.iter().flat_map(|(_, conv, ssm)| [conv, ssm])
    }

    /// This layer as it was after `position`, from the state the last forward captured there — no
    /// checkpoint window, no pending capture — or `None` when it captured none there.
    pub fn at_captured(&self, position: i32) -> Option<DeltaNetCache> {
        let (_, conv, ssm) = self.captured.iter().find(|(p, _, _)| *p == position)?;
        Some(DeltaNetCache {
            conv_state: Some(conv.clone()),
            ssm_state: Some(ssm.clone()),
            offset: position,
            ..DeltaNetCache::default()
        })
    }

    fn record(&mut self, conv: ConvTrace, ssm: Array) {
        let base = self.offset;
        if let Some(w) = self.window.as_mut() {
            w.chunks.push(Checkpoints { base, ssm, conv });
        }
    }

    /// The positions [`rollback_to`](Self::rollback_to) can return to besides zero (a reset) and
    /// the current one (a no-op): the checkpoint window's, from its start up to the current
    /// position (empty without a window).
    pub fn restorable(&self) -> std::ops::Range<i32> {
        match &self.window {
            Some(w) => w.start.min(self.offset)..self.offset,
            None => self.offset..self.offset,
        }
    }

    /// Whether [`rollback_to`](Self::rollback_to)`(n)` would succeed.
    pub fn can_rollback_to(&self, n: i32) -> bool {
        n == 0 || n == self.offset || self.restorable().contains(&n)
    }

    /// Roll back so the next step continues from position `n`: `n == offset()` is a no-op, `n == 0`
    /// a [`reset`](Self::reset), and any position of the checkpoint window selects the state kept
    /// there as the live state — lazily, without a forward (the caller evaluates it;
    /// [`live_state`](Self::live_state)). The window closes and keeps only the positions up to
    /// `n`. Anything else is [`Error::Unsupported`] and leaves the cache untouched.
    pub fn rollback_to(&mut self, n: i32) -> Result<()> {
        if n == self.offset {
            self.close_checkpoints();
            return Ok(());
        }
        if n == 0 {
            self.reset();
            return Ok(());
        }
        if !self.restorable().contains(&n) {
            let held = self.restorable();
            return Err(Error::Unsupported(format!(
                "DeltaNetCache: cannot roll back to position {n} from {}: the checkpoint window \
                 holds positions {}..{}",
                self.offset, held.start, held.end
            )));
        }
        let w = self
            .window
            .as_mut()
            .expect("a non-empty restorable range has a window");
        w.open = false;
        w.chunks.retain(|c| c.base < n);
        let (conv_state, ssm_state) = match w.chunks.last() {
            None => w
                .at_start
                .clone()
                .expect("a window opened past position 0 kept the live state"),
            Some(c) => {
                let ti = n - c.base - 1;
                let row = c.ssm.take_axis(Array::from_slice(&[ti], &[1]), 1)?; // [B,1,Hv,Dv,Dk]
                let mut shape = row.shape().to_vec();
                shape.remove(1);
                (c.conv.tail_after(ti)?, row.reshape(&shape)?)
            }
        };
        debug_assert!(w.chunks.last().is_none_or(|c| c.end() >= n));
        self.conv_state = Some(conv_state);
        self.ssm_state = Some(ssm_state);
        self.offset = n;
        Ok(())
    }

    /// The live `(conv_state, ssm_state)`, when the layer has run.
    pub fn live_state(&self) -> Option<(&Array, &Array)> {
        self.conv_state.as_ref().zip(self.ssm_state.as_ref())
    }

    /// Bytes this layer holds: the live state plus the checkpoint window (its start state, and
    /// every recorded forward's per-token states and conv input) — the resident footprint
    /// admission prices. A buffer shared by two of them (a single-token forward's final state is
    /// both live and its checkpoint) is counted twice, so this never under-reports.
    pub fn resident_bytes(&self) -> usize {
        let pair = |(c, s): (&Array, &Array)| c.nbytes() + s.nbytes();
        let live = self.live_state().map_or(0, pair);
        let window = self.window.as_ref().map_or(0, |w| {
            w.at_start.as_ref().map_or(0, |(c, s)| pair((c, s)))
                + w.chunks
                    .iter()
                    .map(|c| c.ssm.nbytes() + c.conv.cat.nbytes())
                    .sum::<usize>()
        });
        live + window
    }

    /// Tokens recorded in the checkpoint window (`0` without one).
    pub fn checkpointed_tokens(&self) -> i32 {
        self.window
            .as_ref()
            .map_or(0, |w| w.chunks.iter().map(|c| c.conv.tokens()).sum::<i32>())
    }

    /// Drop all state, returning the cache to its freshly-constructed condition.
    pub fn reset(&mut self) {
        self.conv_state = None;
        self.ssm_state = None;
        self.offset = 0;
        self.window = None;
        self.captures.clear();
        self.captured.clear();
        self.capture_end = 0;
        self.tree = None;
        self.tree_plan = None;
    }
}

/// Slice `x` `[B, L, ...]` to `x[:, start:end, ...]` (a contiguous range along the sequence axis).
fn slice_seq(x: &Array, start: i32, end: i32) -> Result<Array> {
    let idx: Vec<i32> = (start..end).collect();
    let arr = Array::from_slice(&idx, &[idx.len() as i32]);
    Ok(x.take_axis(&arr, 1)?)
}

/// One recurrent step (`_gated_delta_step_ops`). `q`,`k` `[B,Hv,Dk]`; `v` `[B,Hv,Dv]`; `g`,`beta`
/// `[B,Hv]`; `state` `[B,Hv,Dv,Dk]`. Returns `(y [B,Hv,Dv], new_state [B,Hv,Dv,Dk])`.
#[allow(clippy::too_many_arguments)]
fn delta_step(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    b: i32,
    hv: i32,
    dk: i32,
    dv: i32,
) -> Result<(Array, Array)> {
    let parts = delta_step_parts(q, k, v, g, beta, state, b, hv, dk, dv)?;
    Ok((parts.y, parts.state))
}

/// Every value one [`delta_step`] computes — the op chain the fused kernel replays, exposed whole
/// so the kernel's per-step intermediates can be checked against the very same ops.
#[cfg_attr(not(test), allow(dead_code))]
struct StepParts {
    /// `(S·g · k)` summed over `Dk`, `[B,Hv,Dv]`.
    kv_mem: Array,
    /// `(v − kv_mem) · β`, `[B,Hv,Dv]`.
    delta: Array,
    /// The state after the step, `[B,Hv,Dv,Dk]`.
    state: Array,
    /// The step's output, `[B,Hv,Dv]`.
    y: Array,
}

#[allow(clippy::too_many_arguments)]
fn delta_step_parts(
    q: &Array,
    k: &Array,
    v: &Array,
    g: &Array,
    beta: &Array,
    state: &Array,
    b: i32,
    hv: i32,
    dk: i32,
    dv: i32,
) -> Result<StepParts> {
    let decay = g.reshape(&[b, hv, 1, 1])?; // [B,Hv,1,1]
    let state = multiply(state, &decay)?; // S · g
    let k_r = k.reshape(&[b, hv, 1, dk])?; // [B,Hv,1,Dk]
    let kv_mem = sum_axis(&multiply(&state, &k_r)?, -1, false)?; // (S·k).sum(Dk) → [B,Hv,Dv]
    let delta = multiply(&subtract(v, &kv_mem)?, &beta.reshape(&[b, hv, 1])?)?; // (v−kv)·β → [B,Hv,Dv]
    let state = add(&state, &multiply(&k_r, &delta.reshape(&[b, hv, dv, 1])?)?)?; // S + Δ⊗k
    let q_r = q.reshape(&[b, hv, 1, dk])?;
    let y = sum_axis(&multiply(&state, &q_r)?, -1, false)?; // (S·q).sum(Dk) → [B,Hv,Dv]
    Ok(StepParts {
        kv_mem,
        delta,
        state,
        y,
    })
}

/// Repeat each head of `x` `[B,T,H,D]` `r` times along the head axis (contiguous), giving
/// `[B,T,H·r,D]` — the GQA expansion (`mx.repeat(x, r, axis=-2)`).
fn repeat_heads(x: &Array, r: i32) -> Result<Array> {
    let s = x.shape();
    let (b, t, h, d) = (s[0], s[1], s[2], s[3]);
    let expanded = x.expand_dims(3)?; // [B,T,H,1,D]
    let broad = broadcast_to(&expanded, &[b, t, h, r, d])?; // [B,T,H,r,D]
    Ok(broad.reshape(&[b, t, h * r, d])?) // [B,T,H·r,D]
}

/// Take time index `t` along axis 1 of `[B, T, ...]`, dropping that axis.
fn slice_time(x: &Array, t: i32) -> Result<Array> {
    let idx = Array::from_slice(&[t], &[1]);
    let picked = x.take_axis(&idx, 1)?; // [B,1,...]
    let mut shape: Vec<i32> = picked.shape().to_vec();
    shape.remove(1);
    Ok(picked.reshape(&shape)?)
}

/// A zero recurrent state `[B, Hv, Dv, Dk]` in `dtype`.
fn zeros_state(b: i32, hv: i32, dv: i32, dk: i32, dtype: Dtype) -> Result<Array> {
    let n = (b * hv * dv * dk) as usize;
    Ok(Array::from_slice(&vec![0.0f32; n], &[b, hv, dv, dk]).as_dtype(dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::sigmoid;

    // Numeric oracle generated from `mlx_lm.models.gated_delta.gated_delta_update(..., use_kernel=
    // False)` (the ops reference) on seeded inputs — B=1, T=3, Hk=2, Hv=4 (GQA ×2), Dk=2, Dv=2.
    // Regenerate with the venv MLX: see story sc-7627.
    const Q: &[f32] = &[
        -0.8805123, -0.2520431, 0.6974789, -0.8069373, 0.5367976, -0.5163696, 0.4404979, -0.721925,
        0.7900037, -0.5997525, 0.0088437, -0.2685511,
    ];
    const K: &[f32] = &[
        -0.5530653, -0.0336156, 0.34984, -0.9507952, 0.3385786, 0.7130073, 0.4130355, 0.7005113,
        -0.9424242, -0.8679754, 0.0911343, -0.1635016,
    ];
    const V: &[f32] = &[
        0.9033704, 0.9242766, -0.5594231, 0.5815381, -0.9665546, 0.8363392, 0.8484675, -0.1261052,
        -0.8719618, 0.0562458, 0.8790255, 0.7971791, -0.8360307, -0.2071904, -0.6701862,
        -0.7691332, -0.2697922, -0.7519733, 0.0098643, -0.2587476, 0.5248392, 0.9719371,
        -0.0304079, -0.2898675,
    ];
    const A: &[f32] = &[
        -0.6942793, -1.9834223, 1.6954608, 1.8882596, 1.5180013, 1.9647338, -0.7497661, -1.9337821,
        -1.3342639, 1.7648504, -0.3198055, -1.4922521,
    ];
    const B: &[f32] = &[
        -1.6042936, 1.7927692, 0.1977825, 0.2890182, 0.152185, -0.4371433, 0.8649859, 0.2619474,
        -1.2190499, -1.3681375, -1.4745429, 1.3650055,
    ];
    const A_LOG: &[f32] = &[2.0919125, 1.5201275, 2.7469416, 0.104467];
    const DT_BIAS: &[f32] = &[-0.2865368, -0.2390987, 0.5489618, 0.1692053];
    const EXP_Y: &[f32] = &[
        0.0749167, 0.0766504, -0.2376069, 0.2469999, -0.5368805, 0.4645513, 0.490568, -0.0729116,
        0.0874512, -0.0056413, -0.0642828, -0.0583461, 0.1904479, 0.0472361, 0.4258981, 0.0956538,
        0.0364119, 0.0369535, -0.0004748, 0.0117344, 0.0043713, 0.0080946, 0.1139456, 0.041226,
    ];
    const EXP_STATE: &[f32] = &[
        0.0431024, -0.0039364, 0.1626127, 0.1525815, -0.0018656, -0.0016657, 0.0495011, 0.0456383,
        0.0089079, -0.015984, 0.0164975, -0.0295984, 0.0197504, -0.4236471, -0.1824342, -0.1595202,
    ];

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn recurrence_matches_python_ops_reference() {
        let q = Array::from_slice(Q, &[1, 3, 2, 2]);
        let k = Array::from_slice(K, &[1, 3, 2, 2]);
        let v = Array::from_slice(V, &[1, 3, 4, 2]);
        let a = Array::from_slice(A, &[1, 3, 4]);
        let b_raw = Array::from_slice(B, &[1, 3, 4]);
        let a_log = Array::from_slice(A_LOG, &[4]);
        let dt_bias = Array::from_slice(DT_BIAS, &[4]);

        // beta = sigmoid(b); g = compute_g(a, A_log, dt_bias) — exactly what gated_delta_update does.
        let beta = sigmoid(&b_raw).unwrap();
        let g = compute_g(&a, &a_log, &dt_bias).unwrap();
        let (y, state) = gated_delta_recurrence(&q, &k, &v, &g, &beta, None).unwrap();

        assert_eq!(y.shape(), &[1, 3, 4, 2]);
        assert_eq!(state.shape(), &[1, 4, 2, 2]);

        let yh = y
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        let sh = state
            .as_dtype(Dtype::Float32)
            .unwrap()
            .as_slice::<f32>()
            .to_vec();
        assert!(
            max_abs_diff(&yh, EXP_Y) < 1e-4,
            "y diff {}",
            max_abs_diff(&yh, EXP_Y)
        );
        assert!(
            max_abs_diff(&sh, EXP_STATE) < 1e-4,
            "state diff {}",
            max_abs_diff(&sh, EXP_STATE)
        );
    }

    #[test]
    fn decode_step_matches_chunked_prefill() {
        // Feeding the sequence one token at a time (carrying state) must equal one T-step call —
        // the prefill/decode equivalence the hybrid cache relies on.
        let q = Array::from_slice(Q, &[1, 3, 2, 2]);
        let k = Array::from_slice(K, &[1, 3, 2, 2]);
        let v = Array::from_slice(V, &[1, 3, 4, 2]);
        let g = Array::from_slice(
            &[
                0.6f32, 0.7, 0.8, 0.9, 0.5, 0.55, 0.65, 0.75, 0.85, 0.95, 0.4, 0.45,
            ],
            &[1, 3, 4],
        );
        let beta = Array::from_slice(
            &[
                0.2f32, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.1, 0.15, 0.25, 0.35,
            ],
            &[1, 3, 4],
        );

        let (y_full, s_full) = gated_delta_recurrence(&q, &k, &v, &g, &beta, None).unwrap();

        // Step one token at a time, carrying the state.
        let pick =
            |x: &Array, t: i32| -> Array { slice_time(x, t).unwrap().expand_dims(1).unwrap() };
        let mut state: Option<Array> = None;
        let mut ys = Vec::new();
        for t in 0..3 {
            let (y, s) = gated_delta_recurrence(
                &pick(&q, t),
                &pick(&k, t),
                &pick(&v, t),
                &pick(&g, t),
                &pick(&beta, t),
                state.as_ref(),
            )
            .unwrap();
            ys.push(y);
            state = Some(s);
        }
        let refs: Vec<&Array> = ys.iter().collect();
        let y_step = concatenate_axis(&refs, 1).unwrap();

        let yf = y_full.as_slice::<f32>().to_vec();
        let ys = y_step.as_slice::<f32>().to_vec();
        let sf = s_full.as_slice::<f32>().to_vec();
        let ss = state.unwrap().as_slice::<f32>().to_vec();
        assert!(
            max_abs_diff(&yf, &ys) < 1e-5,
            "prefill vs step y: {}",
            max_abs_diff(&yf, &ys)
        );
        assert!(max_abs_diff(&sf, &ss) < 1e-5, "prefill vs step state");
    }

    #[test]
    fn compute_g_is_in_unit_interval_and_shaped() {
        // g = exp(−positive) ∈ (0, 1]: a per-head forget gate.
        let a = Array::from_slice(A, &[1, 3, 4]);
        let a_log = Array::from_slice(A_LOG, &[4]);
        let dt_bias = Array::from_slice(DT_BIAS, &[4]);
        let g = compute_g(&a, &a_log, &dt_bias).unwrap();
        assert_eq!(g.shape(), &[1, 3, 4]);
        for x in g.as_slice::<f32>() {
            assert!(*x > 0.0 && *x <= 1.0 + 1e-6, "gate out of (0,1]: {x}");
        }
    }

    // Conv oracle from MLX's depthwise `nn.Conv1d` + silu — C=3, K=4, S=2, conv_state K-1=3.
    const CW: &[f32] = &[
        0.2422637, 0.3207079, 0.3157361, 0.493552, 0.6888506, 0.2758986, -0.2604986, 0.5719915,
        -0.677193, -0.1786878, -0.1721832, 0.024104,
    ];
    const CX: &[f32] = &[
        -0.3929182, -0.15279, -0.0340949, -0.1223795, -0.5179096, 0.7106992,
    ];
    const CSTATE: &[f32] = &[
        0.2526282, 0.8012137, 0.0075967, -0.7815045, -0.8113322, -0.8019857, 0.0879031, 0.8514872,
        0.00599,
    ];
    const CEXP_OUT: &[f32] = &[
        -0.1465172, 0.0095216, 0.0727914, -0.1432332, -0.2082713, 0.3602719,
    ];
    const CEXP_STATE: &[f32] = &[
        0.0879031, 0.8514872, 0.00599, -0.3929182, -0.15279, -0.0340949, -0.1223795, -0.5179096,
        0.7106992,
    ];

    #[test]
    fn causal_conv_matches_mlx_conv1d() {
        // weight stored [C,K,1] in the checkpoint; the helper takes [C,K] (squeezed).
        let weight = Array::from_slice(CW, &[3, 4]);
        let x = Array::from_slice(CX, &[1, 2, 3]);
        let state = Array::from_slice(CSTATE, &[1, 3, 3]);
        let (out, new_state) = causal_depthwise_conv(&x, &weight, &state).unwrap();
        assert_eq!(out.shape(), &[1, 2, 3]);
        assert_eq!(new_state.shape(), &[1, 3, 3]);
        assert!(max_abs_diff(out.as_slice::<f32>(), CEXP_OUT) < 1e-5);
        // new conv_state is the last K-1 tokens of [conv_state ++ x] — exact (a slice, no arithmetic).
        assert_eq!(new_state.as_slice::<f32>().to_vec(), CEXP_STATE.to_vec());
    }

    #[test]
    fn delta_cache_tracks_state_and_offset() {
        let mut cache = DeltaNetCache::new();
        assert_eq!(cache.offset(), 0);
        assert!(cache.conv_state.is_none() && cache.ssm_state.is_none());
        let conv = Array::from_slice(&[0.0f32; 9], &[1, 3, 3]);
        let ssm = Array::from_slice(&[0.0f32; 16], &[1, 4, 2, 2]);
        cache.update(conv, ssm, 5);
        assert_eq!(cache.offset(), 5);
        assert!(cache.conv_state.is_some() && cache.ssm_state.is_some());
        cache.reset();
        assert_eq!(cache.offset(), 0);
        assert!(cache.conv_state.is_none());
    }

    /// Deterministic uniform `[-1, 1)` values (a 64-bit LCG), so the parity fixtures need no RNG state.
    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut x = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Model-shaped recurrence inputs: L2-normalized q (scaled by `1/√Dk`) and k, gates from
    /// [`compute_g`], `β = sigmoid(b)`, plus a non-zero carried state — all rounded through `dtype`
    /// so the f32 reference sees exactly the values the path under test reads.
    struct Inputs {
        q: Array,
        k: Array,
        v: Array,
        g: Array,
        beta: Array,
        state: Array,
    }

    fn inputs(dims: [i32; 6], dtype: Dtype, seed: u64) -> Inputs {
        let [b, t, hk, hv, dk, dv] = dims;
        let n = |shape: &[i32]| shape.iter().product::<i32>() as usize;
        let arr = |shape: &[i32], s: u64| Array::from_slice(&lcg(n(shape), seed ^ s), shape);
        let l2 = |x: Array| -> Array {
            let norm =
                mlx_rs::ops::sqrt(sum_axis(multiply(&x, &x).unwrap(), -1, true).unwrap() + 1e-6f32)
                    .unwrap();
            mlx_rs::ops::divide(&x, &norm).unwrap()
        };
        let round = |x: Array| x.as_dtype(dtype).unwrap();
        let q = l2(arr(&[b, t, hk, dk], 1)) * (dk as f32).powf(-0.5);
        let k = l2(arr(&[b, t, hk, dk], 2));
        let a = arr(&[b, t, hv], 4) * 3.0f32;
        let a_log = arr(&[hv], 5);
        let dt_bias = arr(&[hv], 6);
        Inputs {
            q: round(q),
            k: round(k),
            v: round(arr(&[b, t, hv, dv], 3)),
            g: round(compute_g(&a, &a_log, &dt_bias).unwrap()),
            beta: round(sigmoid(&(arr(&[b, t, hv], 7) * 2.0f32)).unwrap()),
            state: arr(&[b, hv, dv, dk], 8) * 0.5f32,
        }
    }

    /// Host copy in logical (row-major) order. `as_slice` reads raw memory, and an elementwise op
    /// keeps a permuted input's layout (the chunked `y` is a transposed view), so materialize with
    /// one (no view offset) and walk the strides.
    fn host32(x: &Array) -> Vec<f32> {
        let x = add(x.as_dtype(Dtype::Float32).unwrap(), Array::from_f32(0.0)).unwrap();
        x.eval().unwrap();
        let (shape, strides) = (x.shape().to_vec(), x.strides().to_vec());
        let data = x.as_slice::<f32>();
        let mut out = Vec::with_capacity(x.size());
        let mut idx = vec![0i32; shape.len()];
        for _ in 0..x.size() {
            let at: usize = idx
                .iter()
                .zip(&strides)
                .map(|(&i, &s)| i as usize * s)
                .sum();
            out.push(data[at]);
            for d in (0..shape.len()).rev() {
                idx[d] += 1;
                if idx[d] < shape[d] {
                    break;
                }
                idx[d] = 0;
            }
        }
        out
    }

    /// `(max |a − r| / max |r|, max |a − r|)` — scale-relative and absolute error against the
    /// reference `r` (never a cosine: that is scale-invariant).
    fn errors(a: &Array, r: &Array) -> (f32, f32) {
        let (a, r) = (host32(a), host32(r));
        assert_eq!(a.len(), r.len());
        assert!(a.iter().all(|x| x.is_finite()), "non-finite output");
        let abs = max_abs_diff(&a, &r);
        let scale = r.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        (abs / scale, abs)
    }

    /// The f32 op-by-op reference on the (already dtype-rounded) inputs.
    fn reference(x: &Inputs, carry: bool) -> (Array, Array) {
        let f = |a: &Array| a.as_dtype(Dtype::Float32).unwrap();
        let state = carry.then(|| f(&x.state));
        gated_delta_recurrence_ops(
            &f(&x.q),
            &f(&x.k),
            &f(&x.v),
            &f(&x.g),
            &f(&x.beta),
            state.as_ref(),
        )
        .unwrap()
    }

    type Path =
        fn(&Array, &Array, &Array, &Array, &Array, Option<&Array>) -> Result<(Array, Array)>;

    /// Run `path` against the f32 reference over `(label, dims)` × {f32, bf16, f16} × {zero, carried
    /// state}, asserting `y` and the final state within `rel` (scale-relative) and `abs`.
    fn assert_matches_reference(
        path: Path,
        name: &str,
        cases: &[(&str, [i32; 6])],
        rel: f32,
        abs: f32,
    ) {
        for &(label, dims) in cases {
            for dtype in [Dtype::Float32, Dtype::Bfloat16, Dtype::Float16] {
                for carry in [false, true] {
                    let x = inputs(dims, dtype, dims.iter().product::<i32>() as u64);
                    let state = carry.then_some(&x.state);
                    let (y, s) = path(&x.q, &x.k, &x.v, &x.g, &x.beta, state).unwrap();
                    let (y_ref, s_ref) = reference(&x, carry);
                    assert_eq!(y.shape(), y_ref.shape());
                    assert_eq!(s.shape(), s_ref.shape());
                    let (y_rel, y_abs) = errors(&y, &y_ref);
                    let (s_rel, s_abs) = errors(&s, &s_ref);
                    eprintln!(
                        "{name} {label} {dims:?} {dtype:?} carry={carry}: y rel {y_rel:.2e} abs \
                         {y_abs:.2e} | state rel {s_rel:.2e} abs {s_abs:.2e}"
                    );
                    assert!(
                        y_rel <= rel && y_abs <= abs && s_rel <= rel && s_abs <= abs,
                        "{name} {label} {dtype:?} carry={carry}: y rel {y_rel} abs {y_abs}, \
                         state rel {s_rel} abs {s_abs} (budget rel {rel} abs {abs})"
                    );
                }
            }
        }
    }

    /// Distance in units in the last place between two f32 values on the ordered-integer line
    /// (0 iff bit-identical; `+0` / `−0` are 1 apart, so a sign-of-zero flip is reported too).
    fn ulps(a: f32, b: f32) -> u64 {
        let ordered = |x: f32| -> i64 {
            let bits = i64::from(x.to_bits());
            if bits & 0x8000_0000 != 0 {
                0x8000_0000 - bits - 1
            } else {
                bits
            }
        };
        (ordered(a) - ordered(b)).unsigned_abs()
    }

    /// `None` when `got` and `want` are bit-identical; else a report of how many elements differ,
    /// the first differing element (multi-index — axis 1 is the step for `[B, T, …]` tensors —
    /// and both values with their bits), the largest |diff| and the largest ULP distance.
    fn bit_mismatch(got: &Array, want: &Array) -> Option<String> {
        assert_eq!(got.shape(), want.shape());
        let shape: Vec<usize> = want.shape().iter().map(|&d| d as usize).collect();
        let (g, w) = (host32(got), host32(want));
        let (mut count, mut first, mut max_ulp, mut max_abs) = (0usize, None, 0u64, 0f32);
        for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
            if a.to_bits() != b.to_bits() {
                count += 1;
                first.get_or_insert(i);
                max_ulp = max_ulp.max(ulps(a, b));
                max_abs = max_abs.max((a - b).abs());
            }
        }
        let i = first?;
        let mut at = vec![0usize; shape.len()];
        let mut rest = i;
        for d in (0..shape.len()).rev() {
            at[d] = rest % shape[d];
            rest /= shape[d];
        }
        Some(format!(
            "{count}/{} elements differ; first at {at:?}: got {:e} ({:#010x}) want {:e} \
             ({:#010x}) = {} ulp; max |diff| {max_abs:.3e}, max {max_ulp} ulp",
            g.len(),
            g[i],
            g[i].to_bits(),
            w[i],
            w[i].to_bits(),
            ulps(g[i], w[i]),
        ))
    }

    /// Assert every `(what, got, want)` bit-identical, printing a line per comparison and, on
    /// failure, every mismatch report at once (so one GPU round trip shows the whole picture).
    fn assert_all_bitwise(context: &str, checks: &[(String, Array, Array)]) {
        let mut failures = Vec::new();
        for (what, got, want) in checks {
            match bit_mismatch(got, want) {
                None => eprintln!("{context} {what}: bit-identical"),
                Some(report) => {
                    eprintln!("{context} {what}: MISMATCH {report}");
                    failures.push(format!("{context} {what}: {report}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} bitwise mismatches:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// The geometries the bit-exact kernel must hold at: the Qwen3.6/3.8 linear-layer dims
    /// (`Hk = 16, Hv = 48, Dk = Dv = 128`) at decode and verify width, GQA ×2 decode / verify /
    /// 512- and 2048-token prefill, and one case per MLX row-reduction class the kernel replays —
    /// `row_reduce_small` (`Dk ≤ 64`: 4, 33, 64), `row_reduce_simple` (`64 < Dk ≤ 512` with ≥ 32
    /// rows: 96, 128, 200, 256, 512) and `row_reduce_looped` (the same widths with < 32 rows).
    const BITWISE_CASES: &[(&str, [i32; 6])] = &[
        ("qwen-decode", [1, 1, 16, 48, 128, 128]),
        ("qwen-verify", [1, 4, 16, 48, 128, 128]),
        ("decode", [1, 1, 2, 4, 128, 128]),
        ("verify", [1, 4, 2, 4, 128, 128]),
        ("prefill", [1, 512, 2, 4, 128, 128]),
        ("prefill", [1, 2048, 2, 4, 128, 128]),
        ("batch2-small", [2, 5, 1, 2, 64, 32]),
        ("tiny-dims", [1, 7, 2, 4, 4, 6]),
        ("small-odd", [1, 3, 1, 2, 33, 16]),
        ("simple-ragged", [1, 3, 1, 2, 96, 16]),
        ("simple-2blocks", [1, 3, 1, 2, 256, 16]),
        ("simple-ragged-2blocks", [1, 3, 1, 2, 200, 16]),
        ("simple-max", [1, 2, 1, 1, 512, 32]),
        ("looped", [1, 3, 1, 1, 128, 8]),
        ("looped-max", [1, 2, 1, 1, 512, 8]),
    ];

    /// Run `path` against the f32 GPU op-by-op reference over `cases` × {f32, bf16, f16} inputs
    /// × {zero, carried state}, asserting `y` and the final state **bit-identical**.
    fn assert_bitwise_reference(path: Path, name: &str, cases: &[(&str, [i32; 6])]) {
        let mut failures = Vec::new();
        for &(label, dims) in cases {
            for dtype in [Dtype::Float32, Dtype::Bfloat16, Dtype::Float16] {
                for carry in [false, true] {
                    let x = inputs(dims, dtype, dims.iter().product::<i32>() as u64);
                    let state = carry.then_some(&x.state);
                    let (y, s) = path(&x.q, &x.k, &x.v, &x.g, &x.beta, state).unwrap();
                    let (y_ref, s_ref) = reference(&x, carry);
                    assert_eq!(y.shape(), y_ref.shape());
                    assert_eq!(s.shape(), s_ref.shape());
                    let case = format!("{name} {label} {dims:?} {dtype:?} carry={carry}");
                    for (what, got, want) in [("y", &y, &y_ref), ("state", &s, &s_ref)] {
                        match bit_mismatch(got, want) {
                            None => eprintln!("{case} {what}: bit-identical"),
                            Some(report) => {
                                eprintln!("{case} {what}: MISMATCH {report}");
                                failures.push(format!("{case} {what}: {report}"));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} kernel/reference bitwise mismatches:\n{}",
            failures.len(),
            failures.join("\n")
        );
    }

    /// AC (SW-6139, tightening sc-24443's 1e-5 budget): the fused Metal recurrence is
    /// **bit-identical** to the op-by-op reference run on the GPU — `y` and the final state, at
    /// decode, verify and prefill widths, the Qwen3.6/3.8 linear-layer dims, and every MLX
    /// row-reduction class it replays ([`BITWISE_CASES`]) — on f32, bf16 and f16 inputs (widened
    /// exactly, accumulated in f32), from a zero and from a carried state. A token-level kernel
    /// vs ops divergence (the 2-of-5-prompt Qwen3.8 drift of run 45986818819) cannot hide inside
    /// a tolerance here.
    #[test]
    fn metal_kernel_matches_ops_reference() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            assert_bitwise_reference(gated_delta_kernel, "kernel", BITWISE_CASES)
        });
    }

    /// The test-only probe splice: lane 0 of each row also writes the step's `kv_mem` and `delta`.
    const GDN_PROBE_STEP: &str = r#"        if (thread_index_in_simdgroup == 0) {
            kv_probe[((b_idx * steps + t) * Hv + hv_idx) * Dv + dv_idx] = kv_mem;
            delta_probe[((b_idx * steps + t) * Hv + hv_idx) * Dv + dv_idx] = delta;
        }"#;

    /// The checkpoint kernel with [`GDN_PROBE_STEP`] spliced in: `[y, state_out, states,
    /// kv_probe, delta_probe]`, every per-token intermediate the reference also produces.
    fn probe_kernel(x: &Inputs, carry: bool) -> Vec<Array> {
        let base = checkpoint_kernel_source();
        let marker = "        // @probe-step";
        assert_eq!(base.matches(marker).count(), 1, "the probe splice marker");
        let source = base.replace(marker, GDN_PROBE_STEP);
        launch_kernel(
            "sceneworks_gated_delta_step_probe_exact",
            &source,
            &["y", "state_out", "states", "kv_probe", "delta_probe"],
            &[
                KernelExtra::PerTokenState,
                KernelExtra::PerTokenRow,
                KernelExtra::PerTokenRow,
            ],
            [&x.q, &x.k, &x.v, &x.g, &x.beta],
            carry.then_some(&x.state),
            &Stream::task_local_or_default(),
        )
        .unwrap()
    }

    /// SW-6139 diagnostic: per op and per step, the kernel against the op chain **from the
    /// kernel's own pre-step state** — `kv_mem` (the `S·k` reduction), `delta`, the post-step
    /// state and `y` (the `S·q` reduction) — so a mismatch names the first op that rounds
    /// differently (with its ULP distance) instead of a drifted end state; then the whole
    /// trajectory against [`ops_recurrence`]. Every comparison must be bit-identical.
    #[test]
    fn kernel_matches_each_reference_op_step_by_step() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let mut failures = Vec::new();
            // `denormal`: gates cycling through subnormal, zero, smallest-normal and ordinary
            // values (real Qwen3.8 gates underflow this far), so a flush-to-zero difference
            // between the JIT kernel and MLX's metallib kernels shows up as its own op mismatch.
            for &(label, dims, denormal) in &[
                ("qwen-verify", [1, 6, 16, 48, 128, 128], false),
                ("denormal-gates", [1, 6, 2, 4, 128, 128], true),
                ("small", [1, 4, 1, 2, 33, 16], false),
                ("simple-2blocks", [1, 4, 1, 2, 256, 16], false),
                ("looped", [1, 4, 1, 1, 200, 8], false),
            ] {
                let [_, t, hk, hv, _, _] = dims;
                for dtype in [Dtype::Float32, Dtype::Bfloat16] {
                    for carry in [false, true] {
                        let mut x = inputs(
                            dims,
                            dtype,
                            0x6139_0b17 ^ dims.iter().product::<i32>() as u64,
                        );
                        if denormal {
                            const GATES: [f32; 8] =
                                [1e-40, 2.5e-39, 0.0, 1.2e-38, 0.9, 1.0, 5e-42, 0.3];
                            let n = x.g.size();
                            let g: Vec<f32> = (0..n).map(|i| GATES[i % GATES.len()]).collect();
                            x.g = Array::from_slice(&g, x.g.shape());
                        }
                        let out = probe_kernel(&x, carry);
                        let [y, last, states, kv, delta] = <[Array; 5]>::try_from(out)
                            .unwrap_or_else(|_| panic!("five probe-kernel outputs"));
                        let f = |a: &Array| a.as_dtype(Dtype::Float32).unwrap();
                        let (q32, k32) = if hv != hk {
                            (
                                repeat_heads(&f(&x.q), hv / hk).unwrap(),
                                repeat_heads(&f(&x.k), hv / hk).unwrap(),
                            )
                        } else {
                            (f(&x.q), f(&x.k))
                        };
                        let (v32, g32, b32) = (f(&x.v), f(&x.g), f(&x.beta));
                        let s0 = if carry {
                            f(&x.state)
                        } else {
                            let s = x.state.shape();
                            zeros_state(s[0], s[1], s[2], s[3], Dtype::Float32).unwrap()
                        };
                        let case = format!("{label} {dims:?} {dtype:?} carry={carry}");
                        let mut first_bad: Option<String> = None;
                        for ti in 0..t {
                            let prev = if ti == 0 {
                                s0.clone()
                            } else {
                                row(&states, ti - 1)
                            };
                            let qs = q32.shape();
                            let parts = delta_step_parts(
                                &row(&q32, ti),
                                &row(&k32, ti),
                                &row(&v32, ti),
                                &row(&g32, ti),
                                &row(&b32, ti),
                                &prev,
                                qs[0],
                                hv,
                                qs[3],
                                v32.shape()[3],
                            )
                            .unwrap();
                            for (op, got, want) in [
                                ("kv_mem = sum(S*g*k)", row(&kv, ti), parts.kv_mem),
                                ("delta = (v - kv)*beta", row(&delta, ti), parts.delta),
                                ("state = S*g + k*delta", row(&states, ti), parts.state),
                                ("y = sum(state*q)", row(&y, ti), parts.y),
                            ] {
                                if let Some(report) = bit_mismatch(&got, &want) {
                                    let line = format!("{case} step {ti} op `{op}`: {report}");
                                    eprintln!("MISMATCH {line}");
                                    first_bad.get_or_insert(line.clone());
                                    failures.push(line);
                                }
                            }
                        }
                        // The whole trajectory (each side from its own state) and the final row.
                        let carried = carry.then(|| f(&x.state));
                        let (y_ref, last_ref, states_ref) = ops_recurrence(
                            &f(&x.q),
                            &f(&x.k),
                            &v32,
                            &g32,
                            &b32,
                            carried.as_ref(),
                            true,
                        )
                        .unwrap();
                        for (what, got, want) in [
                            ("trajectory y", &y, &y_ref),
                            ("trajectory final", &last, &last_ref),
                            ("trajectory states", &states, states_ref.as_ref().unwrap()),
                        ] {
                            if let Some(report) = bit_mismatch(got, want) {
                                let line = format!("{case} {what}: {report}");
                                eprintln!("MISMATCH {line}");
                                failures.push(line);
                            }
                        }
                        match first_bad {
                            None => eprintln!("{case}: every op of every step bit-identical"),
                            Some(line) => eprintln!("{case}: FIRST DIVERGENCE {line}"),
                        }
                    }
                }
            }
            assert!(
                failures.is_empty(),
                "{} per-op kernel/reference mismatches:\n{}",
                failures.len(),
                failures.join("\n")
            );
        });
    }

    /// AC (sc-24443): the chunkwise prefill matches the per-token reference's outputs and final
    /// state at 512 and 2048 tokens (plus a batch of two at a length that is not a whole number of
    /// chunks), on f32, bf16 and f16 inputs, from a zero and from a carried state. Run on the CPU
    /// stream — the route [`gated_delta_recurrence`] gives it, where GEMMs are exact f32 (MLX's
    /// GPU GEMMs are TF32 on NAX hardware, a ~2e-3 floor for any matmul formulation).
    #[test]
    fn chunked_prefill_matches_ops_reference() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            assert_matches_reference(
                gated_delta_chunked,
                "chunked",
                &[
                    ("512", [1, 512, 2, 4, 128, 128]),
                    ("2048", [1, 2048, 2, 4, 128, 128]),
                    ("ragged", [2, 300, 1, 2, 64, 32]),
                ],
                2e-5,
                2e-5,
            )
        });
    }

    /// The dispatcher's contract: every route agrees with the reference — the GPU kernel at any
    /// length (split into dispatches past [`KERNEL_MAX_STEPS`]), and on a CPU stream (where a Metal
    /// kernel cannot run) the chunked form from [`CHUNKED_PREFILL_MIN_TOKENS`] and the op loop
    /// below it — each length takes exactly that route, and output dtypes follow the inputs (y in
    /// `q`'s dtype, state in the carried state's).
    #[test]
    fn dispatch_routes_by_device_and_length_and_keeps_dtypes() {
        let check = |t: i32, dims: [i32; 4], route: &[Route]| {
            let [hk, hv, dk, dv] = dims;
            let x = inputs([1, t, hk, hv, dk, dv], Dtype::Float32, t as u64);
            let tally = crate::primitives::fused::fused_tally();
            let ((y, s), routes) = recording_routes(|| {
                gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap()
            });
            assert_eq!(routes, route, "t={t}");
            // E3: the request's fused-primitive report counts the route that ran — the kernel as
            // `fused`, the chunked and op forms as `reference` named for the CPU stream.
            let ran = crate::primitives::fused::fused_tally().since(&tally);
            if route[0] == Route::Kernel {
                assert_eq!(
                    (ran.fused, ran.reference, ran.label()),
                    (1, 0, "fused"),
                    "t={t}"
                );
            } else {
                assert_eq!(
                    (ran.fused, ran.reference, ran.reference_reason),
                    (0, 1, Some(crate::primitives::fused::REASON_CPU_STREAM)),
                    "t={t}"
                );
            }
            let (y_ref, s_ref) = reference(&x, true);
            if route[0] == Route::Chunked {
                let (ey, es) = (errors(&y, &y_ref), errors(&s, &s_ref));
                assert!(ey.0 < 2e-5 && es.0 < 2e-5, "t={t}: y {ey:?} state {es:?}");
            } else {
                // The kernel (SW-6139) and the op loop are the reference bit for bit.
                assert_all_bitwise(
                    &format!("t={t} {route:?}"),
                    &[("y".into(), y, y_ref), ("state".into(), s, s_ref)],
                );
            }
        };
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            for t in [1, 4, 200] {
                check(t, [2, 4, 32, 16], &[Route::Kernel]);
            }
            check(
                KERNEL_MAX_STEPS + 37,
                [1, 2, 32, 8],
                &[Route::Kernel, Route::Kernel],
            );
            // A key head wider than the kernel replays MLX's reduction for takes the op loop on
            // the GPU, counted as a `shape` reference — never an inexact fused result.
            let x = inputs([1, 2, 1, 1, KERNEL_MAX_DK + 128, 4], Dtype::Float32, 7);
            let tally = crate::primitives::fused::fused_tally();
            let (_, routes) = recording_routes(|| {
                gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap();
                gated_delta_recurrence_checkpointed(&x.q, &x.k, &x.v, &x.g, &x.beta, None).unwrap();
            });
            assert_eq!(routes, [Route::Ops, Route::Ops]);
            let ran = crate::primitives::fused::fused_tally().since(&tally);
            assert_eq!(
                (ran.fused, ran.reference, ran.reference_reason),
                (0, 2, Some(crate::primitives::fused::REASON_SHAPE))
            );
            assert!(
                gated_delta_kernel(&x.q, &x.k, &x.v, &x.g, &x.beta, None).is_err(),
                "the public kernel refuses a Dk it cannot run exactly"
            );
            assert!(kernel_serves(KERNEL_MAX_DK) && !kernel_serves(KERNEL_MAX_DK + 1));
        });
        mlx_rs::with_new_default_stream(Stream::cpu(), || {
            for t in [3, CHUNKED_PREFILL_MIN_TOKENS - 1] {
                check(t, [2, 4, 32, 16], &[Route::Ops]);
            }
            for t in [CHUNKED_PREFILL_MIN_TOKENS, 150] {
                check(t, [2, 4, 32, 16], &[Route::Chunked]);
            }
        });

        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let x = inputs([1, 3, 2, 4, 32, 16], Dtype::Bfloat16, 9);
            let (y, s) = gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, None).unwrap();
            assert_eq!((y.dtype(), s.dtype()), (Dtype::Bfloat16, Dtype::Bfloat16));
            let (_, s) =
                gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap();
            assert_eq!(s.dtype(), Dtype::Float32);
        });
    }

    /// sc-24446 (E5): with the GDN kernel switched off (`MLX_LLM_GDN_KERNEL`; here its
    /// thread-scoped layer) a GPU stream runs the op-by-op reference for both entry points, at
    /// the length the kernel would otherwise take, and matches the kernel's result.
    #[test]
    fn the_gdn_kernel_switch_off_runs_the_reference_on_the_gpu() {
        use crate::switches::GDN_KERNEL;
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let x = inputs([1, 80, 2, 4, 32, 16], Dtype::Float32, 41);
            let run = || gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state));
            let ((y_on, s_on), on) = recording_routes(|| run().unwrap());
            assert_eq!(on, [Route::Kernel]);
            let start = crate::primitives::fused::fused_tally();
            let ((y_off, s_off), off) =
                GDN_KERNEL.scoped(false, || recording_routes(|| run().unwrap()));
            assert_eq!(
                off,
                [Route::Ops],
                "the switch is off: the reference, not chunked"
            );
            // E3: the request's fused-primitive report names the switch as the reason.
            let ran = crate::primitives::fused::fused_tally().since(&start);
            assert_eq!(
                (ran.fused, ran.reference, ran.reference_reason),
                (0, 1, Some(crate::primitives::fused::REASON_DISABLED))
            );
            // SW-6139: switching the kernel off changes no bit.
            assert_all_bitwise(
                "kernel off vs on",
                &[("y".into(), y_off, y_on), ("state".into(), s_off, s_on)],
            );

            let checkpointed =
                || gated_delta_recurrence_checkpointed(&x.q, &x.k, &x.v, &x.g, &x.beta, None);
            let (_, on) = recording_routes(|| checkpointed().unwrap());
            assert_eq!(on, [Route::CheckpointKernel]);
            let start = crate::primitives::fused::fused_tally();
            let (_, off) =
                GDN_KERNEL.scoped(false, || recording_routes(|| checkpointed().unwrap()));
            assert!(
                !off.contains(&Route::CheckpointKernel) && !off.is_empty(),
                "the switch is off: {off:?}"
            );
            let ran = crate::primitives::fused::fused_tally().since(&start);
            assert_eq!(
                (ran.fused, ran.reference, ran.reference_reason),
                (0, 1, Some(crate::primitives::fused::REASON_DISABLED))
            );
        });
    }

    /// The route follows the innermost task-local stream ops are issued on: a GPU scope nested in a
    /// CPU scope runs the kernel on that GPU stream, and once it returns the enclosing CPU scope
    /// takes the ops route again (`dispatch_routes_by_device_and_length_and_keeps_dtypes` covers a
    /// CPU scope under the GPU default). Both scopes are task-local — never the process-global
    /// default device: switching that races every parallel test in this binary (the sc-24439
    /// greedy-parity flake), and a global CPU default under a task-local GPU stream has
    /// livelocked MLX's stream threads, so that combination is not tested at all.
    #[test]
    fn kernel_runs_on_the_task_local_gpu_stream_inside_a_cpu_scope() {
        crate::primitives::kv_cache::testing::on_cpu(|| {
            mlx_rs::with_new_default_stream(Stream::gpu(), || {
                let x = inputs([1, 4, 2, 4, 32, 16], Dtype::Float32, 21);
                let ((y, s), routes) = recording_routes(|| {
                    gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap()
                });
                assert_eq!(routes, [Route::Kernel]);
                let (y_ref, s_ref) = reference(&x, true);
                assert_all_bitwise(
                    "dispatch",
                    &[
                        ("y".into(), y, y_ref.clone()),
                        ("state".into(), s, s_ref.clone()),
                    ],
                );
                // The public kernel entry point dispatches on the same task-local stream.
                let (y, s) =
                    gated_delta_kernel(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap();
                assert_all_bitwise(
                    "kernel",
                    &[("y".into(), y, y_ref), ("state".into(), s, s_ref)],
                );
            });
            let x = inputs([1, 4, 2, 4, 32, 16], Dtype::Float32, 22);
            let (_, routes) = recording_routes(|| {
                gated_delta_recurrence(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap()
            });
            assert_eq!(routes, [Route::Ops], "the enclosing CPU scope is restored");
        });
    }

    /// Row `t` of the sequence axis of `x` `[B, T, ...]`, the axis dropped.
    fn row(x: &Array, t: i32) -> Array {
        slice_time(x, t).unwrap()
    }

    /// AC (sc-24435, bitwise since SW-6139): the fused kernel's checkpoint variant writes every
    /// token's state **bit-identical** to the op-by-op reference's per-step state, with `y` and
    /// the final state bit-identical too and the last row equal to the final state — at verify
    /// widths up to `1 + 8` (GQA ×2 at the Qwen3.6 head dims, and the Qwen3.6/3.8 linear-layer
    /// dims), a batch of two, tiny head dims and the other MLX reduction classes, on f32/bf16/f16
    /// inputs from a zero and from a carried state. Every call takes exactly the
    /// checkpoint-kernel route.
    #[test]
    fn checkpoint_kernel_per_token_states_match_ops_reference() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let mut failures = Vec::new();
            for (label, dims) in [
                ("verify2", [1, 2, 2, 4, 128, 128]),
                ("verify5", [1, 5, 2, 4, 128, 128]),
                ("verify9", [1, 9, 2, 4, 128, 128]),
                ("qwen-verify4", [1, 4, 16, 48, 128, 128]),
                ("batch2", [2, 4, 1, 2, 64, 32]),
                ("tiny-dims", [1, 7, 2, 4, 4, 6]),
                ("simple-2blocks", [1, 3, 1, 2, 256, 16]),
                ("looped", [1, 3, 1, 1, 200, 8]),
            ] {
                let [b, t, _, hv, dk, dv] = dims;
                for dtype in [Dtype::Float32, Dtype::Bfloat16, Dtype::Float16] {
                    for carry in [false, true] {
                        let x = inputs(dims, dtype, 0x24435 ^ dims.iter().product::<i32>() as u64);
                        let state = carry.then_some(&x.state);
                        let stream = Stream::task_local_or_default();
                        let ((y, last, states), routes) = recording_routes(|| {
                            kernel_on(&x.q, &x.k, &x.v, &x.g, &x.beta, state, &stream, true)
                                .unwrap()
                        });
                        assert_eq!(routes, [Route::CheckpointKernel], "{label}");
                        let states = states.expect("the checkpoint variant returns states");
                        assert_eq!(states.shape(), &[b, t, hv, dv, dk], "{label}");
                        let f = |a: &Array| a.as_dtype(Dtype::Float32).unwrap();
                        let carried = carry.then(|| f(&x.state));
                        let (y_ref, last_ref, states_ref) = ops_recurrence(
                            &f(&x.q),
                            &f(&x.k),
                            &f(&x.v),
                            &f(&x.g),
                            &f(&x.beta),
                            carried.as_ref(),
                            true,
                        )
                        .unwrap();
                        let states_ref = states_ref.unwrap();
                        let mut checks = vec![
                            ("y".to_string(), y.clone(), y_ref),
                            ("final".to_string(), last.clone(), last_ref),
                        ];
                        for ti in 0..t {
                            checks.push((
                                format!("state[{ti}]"),
                                row(&states, ti),
                                row(&states_ref, ti),
                            ));
                        }
                        for (what, got, want) in &checks {
                            let context = format!("{label} {dtype:?} carry={carry} {what}");
                            match bit_mismatch(got, want) {
                                None => eprintln!("{context}: bit-identical"),
                                Some(report) => {
                                    eprintln!("{context}: MISMATCH {report}");
                                    failures.push(format!("{context}: {report}"));
                                }
                            }
                        }
                        assert_eq!(
                            bit_mismatch(&row(&states, t - 1), &last),
                            None,
                            "{label} {dtype:?} carry={carry}: the last row is the final state"
                        );
                    }
                }
            }
            assert!(
                failures.is_empty(),
                "{} checkpoint-kernel bitwise mismatches:\n{}",
                failures.len(),
                failures.join("\n")
            );
        });
    }

    /// SW-6139 mutation check 1 ("drop the decay multiply"): the fixture has to *discriminate*. A
    /// kernel that skipped the per-token decay `g` would equal the reference run with `g = 1`;
    /// here the real kernel is the reference bit for bit while that mutant's outputs and final
    /// state sit orders of magnitude away, at decode, verify and prefill widths, so the kernel
    /// arm of [`metal_kernel_matches_ops_reference`] fails for it.
    #[test]
    fn dropping_the_decay_multiply_fails_the_kernel_fixture() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            for dims in [
                [1, 1, 2, 4, 128, 128],
                [1, 4, 2, 4, 128, 128],
                [1, 512, 2, 4, 128, 128],
            ] {
                let x = inputs(dims, Dtype::Float32, 0x6139 ^ dims[1] as u64);
                let (y, s) =
                    gated_delta_kernel(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&x.state)).unwrap();
                let (y_ok, s_ok) = reference(&x, true);
                assert_all_bitwise(
                    &format!("{dims:?} the real kernel"),
                    &[
                        ("y".into(), y.clone(), y_ok),
                        ("state".into(), s.clone(), s_ok),
                    ],
                );
                // The mutant: the reference with the decay replaced by 1 (no decay).
                let no_decay = Array::ones::<f32>(x.g.shape()).unwrap();
                let (y_mut, s_mut) = gated_delta_recurrence_ops(
                    &x.q,
                    &x.k,
                    &x.v,
                    &no_decay,
                    &x.beta,
                    Some(&x.state),
                )
                .unwrap();
                let (bad_y, bad_s) = (errors(&y, &y_mut), errors(&s, &s_mut));
                assert!(
                    bad_s.0 > 1e-3,
                    "{dims:?}: dropping the decay must move the state far from the kernel: {bad_s:?}"
                );
                // `y` at T = 1 reads the decayed carried state, so it too must separate.
                assert!(
                    bad_y.0 > 1e-3,
                    "{dims:?}: dropping the decay must move y: {bad_y:?}"
                );
            }
        });
    }

    /// SW-6139 mutation check 2 ("restore the wrong prefix state"): a speculative verify that
    /// accepted `n` tokens resumes from row `n - 1` of the checkpoint states. Restoring the
    /// neighbouring row (an off-by-one prefix) lands outside the budget every correct row meets,
    /// and the next decode step seeded from it emits different outputs — so the MTP equivalence
    /// tests, which compare accepted tokens after a rollback, fail for the mutant.
    #[test]
    fn restoring_the_wrong_prefix_state_is_caught() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let x = inputs([1, 5, 2, 4, 128, 128], Dtype::Float32, 0x6139_0005);
            let (_, _, states) = gated_delta_recurrence_checkpointed(
                &x.q,
                &x.k,
                &x.v,
                &x.g,
                &x.beta,
                Some(&x.state),
            )
            .unwrap();
            let next = inputs([1, 1, 2, 4, 128, 128], Dtype::Float32, 0x6139_0006);
            let step = |from: &Array| {
                gated_delta_recurrence(&next.q, &next.k, &next.v, &next.g, &next.beta, Some(from))
                    .unwrap()
                    .0
            };
            for n in 1..5 {
                let head = |a: &Array| slice_axis(a, 1, 0, n).unwrap();
                let (_, prefix) = gated_delta_recurrence_ops(
                    &head(&x.q),
                    &head(&x.k),
                    &head(&x.v),
                    &head(&x.g),
                    &head(&x.beta),
                    Some(&x.state),
                )
                .unwrap();
                let right = row(&states, n - 1);
                assert_eq!(
                    bit_mismatch(&right, &prefix),
                    None,
                    "n={n}: the right prefix row is the reference's prefix state"
                );
                let wrong = row(&states, n);
                let (wrong_rel, _) = errors(&wrong, &prefix);
                assert!(
                    wrong_rel > 1e-3,
                    "n={n}: the wrong prefix row must be rejected: {wrong_rel}"
                );
                // The decode step after the rollback diverges too (what MTP equivalence sees).
                assert_eq!(
                    bit_mismatch(&step(&right), &step(&prefix)),
                    None,
                    "n={n}: the next step from the right row"
                );
                let (y_bad, _) = errors(&step(&wrong), &step(&prefix));
                assert!(y_bad > 1e-3, "n={n}: next step from the wrong row {y_bad}");
            }
        });
    }

    /// The checkpointed entry point's dispatch: the checkpoint kernel on a GPU stream, the op
    /// loop (collecting its per-step states) on a CPU stream — whose row `t` is exactly the final
    /// state of the reference over the first `t + 1` tokens — with `y` in `q`'s dtype and both
    /// state outputs in the carried state's.
    #[test]
    fn checkpointed_recurrence_routes_by_device_and_keeps_dtypes() {
        let x = inputs([1, 5, 2, 4, 32, 16], Dtype::Bfloat16, 51);
        let carried = x.state.as_dtype(Dtype::Float32).unwrap();
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let ((y, last, states), routes) = recording_routes(|| {
                gated_delta_recurrence_checkpointed(&x.q, &x.k, &x.v, &x.g, &x.beta, Some(&carried))
                    .unwrap()
            });
            assert_eq!(routes, [Route::CheckpointKernel]);
            assert_eq!(
                (y.dtype(), last.dtype(), states.dtype()),
                (Dtype::Bfloat16, Dtype::Float32, Dtype::Float32)
            );
            let (_, _, states) =
                gated_delta_recurrence_checkpointed(&x.q, &x.k, &x.v, &x.g, &x.beta, None).unwrap();
            assert_eq!(states.dtype(), Dtype::Bfloat16, "zero start: q's dtype");
        });
        mlx_rs::with_new_default_stream(Stream::cpu(), || {
            let f = |a: &Array| a.as_dtype(Dtype::Float32).unwrap();
            let (q, k, v, g, beta) = (f(&x.q), f(&x.k), f(&x.v), f(&x.g), f(&x.beta));
            let ((_, last, states), routes) = recording_routes(|| {
                gated_delta_recurrence_checkpointed(&q, &k, &v, &g, &beta, Some(&carried)).unwrap()
            });
            assert_eq!(routes, [Route::Ops]);
            assert_eq!(host32(&row(&states, 4)), host32(&last));
            for t in 1..=5 {
                let head = |a: &Array| slice_axis(a, 1, 0, t).unwrap();
                let (_, prefix) = gated_delta_recurrence_ops(
                    &head(&q),
                    &head(&k),
                    &head(&v),
                    &head(&g),
                    &head(&beta),
                    Some(&carried),
                )
                .unwrap();
                assert_eq!(
                    host32(&row(&states, t - 1)),
                    host32(&prefix),
                    "row {}",
                    t - 1
                );
            }
        });
    }

    /// A sequence of `n` tokens to feed a [`DeltaNetCache`] piecewise: recurrence inputs plus the
    /// conv input `[1, n, C]` and a `[C, K]` conv kernel (C = 6, K = 4).
    struct FeedSeq {
        x: Inputs,
        conv_in: Array,
        conv_w: Array,
    }

    impl FeedSeq {
        fn new(n: i32) -> Self {
            Self {
                x: inputs([1, n, 2, 4, 32, 16], Dtype::Float32, 0x2443_5000 + n as u64),
                conv_in: Array::from_slice(&lcg(n as usize * 6, 77), &[1, n, 6]),
                conv_w: Array::from_slice(&lcg(24, 78), &[6, 4]),
            }
        }

        /// Feed tokens `a..b` to `cache` as one forward.
        fn feed(&self, cache: &mut DeltaNetCache, a: i32, b: i32) {
            self.try_feed(cache, a, b).unwrap();
        }

        /// [`feed`](Self::feed), returning the forward's error.
        fn try_feed(&self, cache: &mut DeltaNetCache, a: i32, b: i32) -> Result<()> {
            let part = |x: &Array| slice_axis(x, 1, a, b).unwrap();
            let seed = cache
                .conv_state
                .clone()
                .unwrap_or_else(|| Array::from_slice(&[0.0f32; 18], &[1, 3, 6]));
            let (_, trace) =
                causal_depthwise_conv_traced(&part(&self.conv_in), &self.conv_w, &seed).unwrap();
            let y = cache.advance(
                trace,
                &part(&self.x.q),
                &part(&self.x.k),
                &part(&self.x.v),
                &part(&self.x.g),
                &part(&self.x.beta),
            )?;
            y.eval().unwrap();
            Ok(())
        }

        /// A cache that saw tokens `0..p` as one forward, then `p..n` one at a time — no window.
        fn reference(&self, p: i32, n: i32) -> DeltaNetCache {
            let mut cache = DeltaNetCache::new();
            self.feed(&mut cache, 0, p);
            for i in p..n {
                self.feed(&mut cache, i, i + 1);
            }
            cache
        }
    }

    fn live(cache: &DeltaNetCache) -> (Vec<f32>, Vec<f32>) {
        let (conv, ssm) = cache.live_state().expect("the cache has run");
        (host32(conv), host32(ssm))
    }

    /// sc-24435 (and the draft-model proposer's use of the seam): one checkpoint window spans
    /// several forwards — a multi-token verify-shaped forward and then single-token draft-shaped
    /// ones — and the cache rolls back to **each** position of the window, from its start to the
    /// current one, restoring exactly the conv and recurrent state of a cache that never saw the
    /// later tokens and continuing from it identically. Successive rollbacks walk back within the
    /// window; a position outside it is refused (typed) with the cache untouched; the multi-token
    /// forward takes the checkpoint kernel while prefill and single-token forwards keep the plain
    /// one; and the window's memory is released by the next forward outside it.
    #[test]
    fn a_checkpoint_window_spans_forwards_and_rolls_back_to_each_position() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let (p, n) = (5, 11);
            let s = FeedSeq::new(n + 1);
            let mut cache = DeltaNetCache::new();
            let ((), routes) = recording_routes(|| {
                s.feed(&mut cache, 0, p);
                // One token of slack past what the window records, so only the close below keeps
                // a later forward out of it.
                cache.arm_checkpoints(n - p + 1);
                s.feed(&mut cache, p, p + 3);
                for i in p + 3..n {
                    s.feed(&mut cache, i, i + 1);
                }
            });
            assert_eq!(
                routes,
                [
                    Route::Kernel,
                    Route::CheckpointKernel,
                    Route::Kernel,
                    Route::Kernel,
                    Route::Kernel
                ]
            );
            assert_eq!(cache.offset(), n);
            assert_eq!(cache.restorable(), p..n);
            assert_eq!(cache.checkpointed_tokens(), n - p);
            let windowed = cache.resident_bytes();

            // Keeping every position (a full acceptance) closes the window too: the next forward
            // records nothing and releases it.
            let mut kept = cache.clone();
            kept.rollback_to(n).unwrap();
            s.feed(&mut kept, n, n + 1);
            assert_eq!(
                kept.checkpointed_tokens(),
                0,
                "a kept window stopped recording"
            );
            assert!(kept.restorable().is_empty());

            for j in p..=n {
                let mut rolled = cache.clone();
                rolled.rollback_to(j).unwrap();
                assert_eq!(rolled.offset(), j);
                let mut reference = s.reference(p, j);
                assert_eq!(live(&rolled), live(&reference), "restored state at {j}");
                // Continuing from the restored state is continuing from the reference.
                s.feed(&mut rolled, j, j + 1);
                s.feed(&mut reference, j, j + 1);
                assert_eq!(live(&rolled), live(&reference), "one token past {j}");
            }

            // Walking back within the window, one rollback after another.
            let mut walked = cache.clone();
            for j in [n - 2, p + 1, p] {
                walked.rollback_to(j).unwrap();
                assert_eq!(
                    live(&walked),
                    live(&s.reference(p, j)),
                    "walked back to {j}"
                );
                assert_eq!(walked.restorable(), p..j);
            }

            // Outside the window: refused, typed, untouched.
            let before = live(&cache);
            let err = cache.rollback_to(p - 1).unwrap_err();
            assert!(matches!(err, Error::Unsupported(_)), "{err}");
            assert_eq!((cache.offset(), live(&cache)), (n, before));

            // A rollback closes the window; the next forward runs outside it and drops it.
            cache.rollback_to(n - 1).unwrap();
            let ((), routes) = recording_routes(|| s.feed(&mut cache, n - 1, n + 1));
            assert_eq!(routes, [Route::Kernel], "a closed window records nothing");
            assert_eq!(cache.restorable(), n + 1..n + 1);
            assert_eq!(cache.checkpointed_tokens(), 0);
            assert!(cache.resident_bytes() < windowed);
            assert_eq!(live(&cache), live(&s.reference(p, n + 1)));

            // `rollback_to(0)` is a reset, the current position a no-op.
            let mut reset = cache.clone();
            reset.rollback_to(reset.offset()).unwrap();
            assert_eq!(reset.offset(), n + 1);
            reset.rollback_to(0).unwrap();
            assert_eq!(reset.offset(), 0);
            assert!(reset.live_state().is_none());
        });
    }

    /// sc-24435: a checkpoint window records at most the tokens it was armed for. A forward that
    /// would take it past that — one forward too wide, or one single-token forward too many — is
    /// refused (typed) before it runs: offset, live state and the window are untouched, and the
    /// window still rolls back to its start.
    #[test]
    fn a_checkpoint_window_refuses_a_forward_past_its_cap() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let p = 4;
            let s = FeedSeq::new(p + 3);
            let mut cache = DeltaNetCache::new();
            s.feed(&mut cache, 0, p);
            cache.arm_checkpoints(2);
            let before = live(&cache);
            let err = s.try_feed(&mut cache, p, p + 3).unwrap_err();
            assert!(
                matches!(
                    err,
                    Error::CheckpointWindowFull {
                        recorded: 0,
                        requested: 3,
                        max_tokens: 2
                    }
                ),
                "{err}"
            );
            assert_eq!((cache.offset(), live(&cache)), (p, before));
            assert_eq!(cache.checkpointed_tokens(), 0);

            s.feed(&mut cache, p, p + 1);
            s.feed(&mut cache, p + 1, p + 2);
            let full = live(&cache);
            let err = s.try_feed(&mut cache, p + 2, p + 3).unwrap_err();
            assert!(
                matches!(err, Error::CheckpointWindowFull { recorded: 2, .. }),
                "{err}"
            );
            assert_eq!((cache.offset(), live(&cache)), (p + 2, full));
            assert_eq!(cache.restorable(), p..p + 2);
            cache.rollback_to(p).unwrap();
            assert_eq!(live(&cache), live(&s.reference(p, p)));
        });
    }

    /// A long prefill must not exhaust the Metal allocator. The op-by-op path builds the whole
    /// `t`-step graph before a single eval, eagerly allocating per-step index buffers; without
    /// periodic flushing a sequence past ~100k steps trips the allocator's resource limit and the
    /// next gather fails with a spurious "expected a non-empty mlx_array". `t = 130_000` clears that
    /// limit (~5 buffers/step > 499_000) and must complete because the op path flushes every
    /// `EVAL_CHUNK` steps; the production dispatch (the fused kernel, split every
    /// [`KERNEL_MAX_STEPS`] tokens) must complete too and agree with it. Marked `ignore` only for
    /// runtime (the loop is long), not flakiness — it is the direct regression guard for the
    /// high-res-image vision crash.
    /// Same multi-boundary recurrence proof on GPU (`Stream::gpu()`) from both offset 0 and a
    /// resumed non-zero prefix offset, verifying outputs, captured states, standalone continuation,
    /// deduplication, out-of-range filtering, and `clear_capture`.
    #[test]
    fn delta_cache_captures_multiple_boundaries_matching_standalone_prefixes() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            let n = 14;
            let s = FeedSeq::new(n);

            // Reference full uncaptured run 0..14
            let mut full_ref = DeltaNetCache::new();
            let part = |x: &Array, a: i32, b: i32| slice_axis(x, 1, a, b).unwrap();
            let run_seg = |cache: &mut DeltaNetCache, a: i32, b: i32| -> Array {
                let seed = cache
                    .conv_state
                    .clone()
                    .unwrap_or_else(|| Array::from_slice(&[0.0f32; 18], &[1, 3, 6]));
                let (_, trace) =
                    causal_depthwise_conv_traced(&part(&s.conv_in, a, b), &s.conv_w, &seed)
                        .unwrap();
                let y = cache
                    .advance(
                        trace,
                        &part(&s.x.q, a, b),
                        &part(&s.x.k, a, b),
                        &part(&s.x.v, a, b),
                        &part(&s.x.g, a, b),
                        &part(&s.x.beta, a, b),
                    )
                    .unwrap();
                y.eval().unwrap();
                y
            };
            let y_ref = run_seg(&mut full_ref, 0, n);

            // Cold run with multiple unsorted, duplicated, and out-of-range boundaries.
            let mut captured = DeltaNetCache::new();
            captured.capture_at_many(&[10, 0, 3, 7, 7, n, n + 4]);
            let y_cap = run_seg(&mut captured, 0, n);
            assert!(errors(&y_cap, &y_ref).0 < 1e-5);
            assert_eq!(live(&captured), live(&full_ref));
            assert!(captured.at_captured(0).is_none());
            assert!(captured.at_captured(n).is_none());

            for b in [3, 7, 10] {
                let mut standalone = DeltaNetCache::new();
                s.feed(&mut standalone, 0, b);
                let mut at_b = captured
                    .at_captured(b)
                    .expect("valid boundary must be captured");
                assert_eq!(at_b.offset(), b);
                assert_eq!(live(&at_b), live(&standalone), "boundary {b}");

                // Resuming from boundary `b` with suffix `b..n` and capturing an inner cut `12`
                if b < 11 {
                    at_b.capture_at_many(&[12, 2]); // `2 <= offset` is filtered
                    let y_suffix = run_seg(&mut at_b, b, n);
                    assert_eq!(at_b.offset(), n);
                    assert_eq!(live(&at_b), live(&full_ref), "resumed from {b}");
                    let _ = y_suffix;

                    let mut ref_12 = DeltaNetCache::new();
                    s.feed(&mut ref_12, 0, 12);
                    let at_12 = at_b.at_captured(12).expect("inner suffix boundary 12");
                    assert_eq!(live(&at_12), live(&ref_12));
                    assert!(at_b.at_captured(b).is_none());
                    assert!(at_b.at_captured(2).is_none());
                }
            }

            // `clear_capture` cancels pending boundaries.
            let mut cleared = DeltaNetCache::new();
            cleared.capture_at_many(&[4, 8]);
            cleared.clear_capture();
            s.feed(&mut cleared, 0, n);
            assert!(cleared.at_captured(4).is_none());
            assert!(cleared.at_captured(8).is_none());
            assert_eq!(live(&cleared), live(&full_ref));
        });
    }

    #[test]
    #[ignore = "slow: 130k-step recurrence; guards the long-prefill Metal buffer-limit regression"]
    fn long_prefill_does_not_exhaust_buffer_limit() {
        let t = 130_000i32;
        let q = Array::from_slice(&vec![0.01f32; t as usize], &[1, t, 1, 1]);
        let k = Array::from_slice(&vec![0.02f32; t as usize], &[1, t, 1, 1]);
        let v = Array::from_slice(&vec![0.03f32; t as usize], &[1, t, 1, 1]);
        let g = Array::from_slice(&vec![0.9f32; t as usize], &[1, t, 1]);
        let beta = Array::from_slice(&vec![0.5f32; t as usize], &[1, t, 1]);
        let (y, state) = gated_delta_recurrence_ops(&q, &k, &v, &g, &beta, None)
            .expect("long recurrence must not exhaust the Metal allocator");
        assert_eq!(y.shape(), &[1, t, 1, 1]);
        assert_eq!(state.shape(), &[1, 1, 1, 1]);
        // Force a final materialization so a deferred allocator failure can't hide behind laziness.
        MlxExecPolicy::new().materialize_all([&y, &state]).unwrap();
        let (y_fast, state_fast) = gated_delta_recurrence(&q, &k, &v, &g, &beta, None).unwrap();
        assert!(errors(&y_fast, &y).0 < 1e-5 && errors(&state_fast, &state).0 < 1e-5);
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn fused_gdn_prep_and_rms_norm_gated_match_unfused_reference() {
        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            for dtype in [Dtype::Bfloat16, Dtype::Float16, Dtype::Float32] {
                for &(b, s, hk, hv, dk, dv) in &[(1, 1, 2, 4, 4, 4), (2, 5, 2, 4, 128, 128)] {
                    let conv_dim = 2 * hk * dk + hv * dv;
                    let total_conv = (b * s * conv_dim) as usize;
                    let total_v = (b * s * hv * dv) as usize;
                    let total_g = (b * s * hv) as usize;
                    let total_w = dv as usize;

                    let conv_raw: Vec<f32> = (0..total_conv)
                        .map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.04)
                        .collect();
                    let a_raw: Vec<f32> = (0..total_g)
                        .map(|i| (((i * 19 + 3) % 41) as f32 - 20.0) * 0.05)
                        .collect();
                    let b_raw: Vec<f32> = (0..total_g)
                        .map(|i| (((i * 23 + 7) % 43) as f32 - 21.0) * 0.06)
                        .collect();
                    let al_raw: Vec<f32> =
                        (0..hv as usize).map(|i| -0.8 + i as f32 * 0.15).collect();
                    let dt_raw: Vec<f32> =
                        (0..hv as usize).map(|i| 0.1 - i as f32 * 0.04).collect();
                    let w_raw: Vec<f32> = (0..total_w)
                        .map(|i| 0.8 + ((i % 13) as f32) * 0.05)
                        .collect();
                    let out_raw: Vec<f32> = (0..total_v)
                        .map(|i| (((i * 29 + 5) % 89) as f32 - 44.0) * 0.03)
                        .collect();
                    let gate_raw: Vec<f32> = (0..total_v)
                        .map(|i| (((i * 31 + 13) % 83) as f32 - 41.0) * 0.04)
                        .collect();

                    let conv_contiguous = Array::from_slice(&conv_raw, &[b, s, conv_dim])
                        .as_dtype(dtype)
                        .unwrap();
                    let a_contiguous = Array::from_slice(&a_raw, &[b, s, hv])
                        .as_dtype(dtype)
                        .unwrap();
                    let b_contiguous = Array::from_slice(&b_raw, &[b, s, hv])
                        .as_dtype(dtype)
                        .unwrap();
                    // Also verify non-contiguous strided slice inputs produced by HorizGroup::forward_split.
                    let packed_proj =
                        concatenate_axis(&[&conv_contiguous, &a_contiguous, &b_contiguous], 2)
                            .unwrap();
                    let split =
                        mlx_rs::ops::split_sections(&packed_proj, &[conv_dim, conv_dim + hv], 2)
                            .unwrap();
                    let a_log_b = Array::from_slice(&al_raw, &[hv]).as_dtype(dtype).unwrap();
                    let dt_bias_b = Array::from_slice(&dt_raw, &[hv]).as_dtype(dtype).unwrap();
                    let a_log_f32 = Array::from_slice(&al_raw, &[hv]);
                    let dt_bias_f32 = Array::from_slice(&dt_raw, &[hv]);

                    for &(norm_f32, scale_f32, round_g_to_a) in
                        &[(true, true, false), (false, false, true)]
                    {
                        let (a_log, dt_bias) = if round_g_to_a {
                            (&a_log_f32, &dt_bias_f32)
                        } else {
                            (&a_log_b, &dt_bias_b)
                        };
                        let fused = prepare_gdn_recurrence_inputs(
                            &split[0],
                            &split[1],
                            &split[2],
                            a_log,
                            dt_bias,
                            b,
                            s,
                            hk,
                            hv,
                            dk,
                            dv,
                            norm_f32,
                            scale_f32,
                            round_g_to_a,
                        )
                        .unwrap();
                        let unfused = with_unfused_prep(|| {
                            prepare_gdn_recurrence_inputs(
                                &conv_contiguous,
                                &a_contiguous,
                                &b_contiguous,
                                a_log,
                                dt_bias,
                                b,
                                s,
                                hk,
                                hv,
                                dk,
                                dv,
                                norm_f32,
                                scale_f32,
                                round_g_to_a,
                            )
                            .unwrap()
                        });
                        let tol = match dtype {
                            Dtype::Float32 => 2e-5,
                            Dtype::Float16 => 2e-3,
                            Dtype::Bfloat16 => 2e-2,
                            _ => 1e-4,
                        };
                        for (idx, (fa, ua)) in [
                            (&fused.0, &unfused.0),
                            (&fused.1, &unfused.1),
                            (&fused.2, &unfused.2),
                            (&fused.3, &unfused.3),
                            (&fused.4, &unfused.4),
                        ]
                        .into_iter()
                        .enumerate()
                        {
                            let (max_e, _) = errors(fa, ua);
                            assert!(
                                max_e < tol,
                                "{dtype:?} (b={b},s={s},dk={dk}) round={round_g_to_a} out[{idx}] diff {max_e} >= {tol}"
                            );
                        }
                    }

                    let out = Array::from_slice(&out_raw, &[b, s, hv, dv])
                        .as_dtype(dtype)
                        .unwrap();
                    let gate = Array::from_slice(&gate_raw, &[b, s, hv, dv])
                        .as_dtype(dtype)
                        .unwrap();
                    let weight = Array::from_slice(&w_raw, &[dv]).as_dtype(dtype).unwrap();
                    let packed_ng = concatenate_axis(&[&out, &gate], 3).unwrap();
                    let ng_split = mlx_rs::ops::split_sections(&packed_ng, &[dv], 3).unwrap();
                    let norm_fused =
                        rms_norm_gated(&ng_split[0], &weight, &ng_split[1], 1e-6).unwrap();
                    let norm_unfused =
                        with_unfused_prep(|| rms_norm_gated(&out, &weight, &gate, 1e-6).unwrap());
                    let tol = if dtype == Dtype::Float32 { 1e-5 } else { 2e-2 };
                    let (max_e, _) = errors(&norm_fused, &norm_unfused);
                    assert!(
                        max_e < tol,
                        "{dtype:?} rms_norm_gated (b={b},s={s},dv={dv}) diff {max_e} >= {tol}"
                    );
                }
            }
            crate::model_inference_device::record_model_inference_device();
            println!("\nMODEL_INFERENCE_BODY_COMPLETED primitives::gated_delta::tests::fused_gdn_prep_and_rms_norm_gated_match_unfused_reference");
        });
    }

    #[test]
    fn tree_verify_capacity_fits_within_metal_threadgroup_limit() {
        for &(dk, dv, rows) in &[
            (4, 8, 17),
            (32, 32, 17),
            (64, 64, 17),
            (128, 128, 17),
            (256, 256, 17),
            (512, 128, 16),
        ] {
            assert!(
                tree_verify_serves(dk, dv, rows),
                "dk={dk} dv={dv} rows={rows} must fit within {METAL_THREADGROUP_SHARED_LIMIT} B limit"
            );
            let (tg_y, r_cap) = tree_verify_geometry(dk, dv);
            let smem = (tg_y as usize) * (r_cap as usize) * (dk as usize) * 4;
            assert!(smem <= METAL_THREADGROUP_SHARED_LIMIT);
        }
        // Dk=512 allows R<=16 within 32 KiB; R=17 spills past 32 KiB and must decline cleanly.
        assert!(!tree_verify_serves(512, 128, 17));
        assert!(!tree_verify_serves(KERNEL_MAX_DK + 1, 128, 8));
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn single_dispatch_gdn_tree_kernel_matches_sequential_branch_replay() {
        use core_llm::DraftTree;

        // 17-row multi-branch tree up to depth 4 (root + 16 candidates across branches).
        let mut tree = DraftTree::new();
        let b1 = tree.push(0, 10, None).unwrap(); // row 1
        let b2 = tree.push(0, 20, None).unwrap(); // row 2
        let c11 = tree.push(b1, 11, None).unwrap(); // row 3
        let c12 = tree.push(b1, 12, None).unwrap(); // row 4
        let c21 = tree.push(b2, 21, None).unwrap(); // row 5
        let c22 = tree.push(b2, 22, None).unwrap(); // row 6
        let d111 = tree.push(c11, 13, None).unwrap(); // row 7
        let _ = tree.push(c11, 14, None).unwrap(); // row 8
        let _ = tree.push(c12, 15, None).unwrap(); // row 9
        let d211 = tree.push(c21, 23, None).unwrap(); // row 10
        let _ = tree.push(c22, 24, None).unwrap(); // row 11
        let e1111 = tree.push(d111, 16, None).unwrap(); // row 12
        let _ = tree.push(d111, 17, None).unwrap(); // row 13
        let _ = tree.push(d211, 25, None).unwrap(); // row 14
        let _ = tree.push(b2, 26, None).unwrap(); // row 15
        let _ = tree.push(b1, 18, None).unwrap(); // row 16
        assert_eq!(tree.rows(), 17);
        let plan = std::sync::Arc::new(TreePlan::new(&tree));
        let k_size = 4;
        let windows = tree_conv_windows(&plan, k_size);

        mlx_rs::with_new_default_stream(Stream::gpu(), || {
            for &(hk, hv, dk, dv) in &[(2, 4, 4, 8), (4, 8, 128, 128)] {
                let rows = plan.rows() as i32;
                let conv_dim = 2 * hk * dk + hv * dv;
                let n_seq = rows;
                let seed_data = inputs([1, n_seq, hk, hv, dk, dv], Dtype::Float32, 0x7354_0100);
                let init_conv: Vec<f32> = (0..((k_size - 1) * conv_dim) as usize)
                    .map(|i| (((i * 19 + 3) % 71) as f32 - 35.0) * 0.02)
                    .collect();
                let tree_conv_x: Vec<f32> = (0..(rows * conv_dim) as usize)
                    .map(|i| (((i * 23 + 7) % 83) as f32 - 41.0) * 0.02)
                    .collect();
                let conv_w_raw: Vec<f32> = (0..(conv_dim * k_size) as usize)
                    .map(|i| (((i * 11 + 5) % 47) as f32 - 23.0) * 0.03)
                    .collect();

                for acc_f32 in [false, true] {
                    let x_bf = Array::from_slice(&tree_conv_x, &[1, rows, conv_dim])
                        .as_dtype(Dtype::Bfloat16)
                        .unwrap();
                    let w_bf = Array::from_slice(&conv_w_raw, &[conv_dim, k_size])
                        .as_dtype(Dtype::Bfloat16)
                        .unwrap();
                    let s_bf = Array::from_slice(&init_conv, &[1, k_size - 1, conv_dim])
                        .as_dtype(Dtype::Bfloat16)
                        .unwrap();
                    let (conv_fused, cat_fused) =
                        tree_depthwise_conv_for_plan(&x_bf, &w_bf, &s_bf, &plan, &windows, acc_f32)
                            .unwrap();
                    let (conv_ref, cat_ref) =
                        tree_depthwise_conv(&x_bf, &w_bf, &s_bf, &windows, acc_f32).unwrap();
                    let (ec, _) = errors(&conv_fused, &conv_ref);
                    assert!(
                        ec < 1e-2,
                        "conv acc_f32={acc_f32} dk={dk} max diff {ec} too large"
                    );
                    assert_eq!(host32(&cat_fused), host32(&cat_ref));
                }

                // Compare single-dispatch tree forward + compact commit replay against fresh linear replay.
                let x_f32 = Array::from_slice(&tree_conv_x, &[1, rows, conv_dim]);
                let w_f32 = Array::from_slice(&conv_w_raw, &[conv_dim, k_size]);
                let s_f32 = Array::from_slice(&init_conv, &[1, k_size - 1, conv_dim]);
                let (_, cat) =
                    tree_depthwise_conv_for_plan(&x_f32, &w_f32, &s_f32, &plan, &windows, false)
                        .unwrap();

                for warm_state in [None, Some(seed_data.state.clone())] {
                    for target_row in [0usize, c21, e1111] {
                        let path = tree.path(target_row);
                        let mut tree_cache = DeltaNetCache::new();
                        tree_cache.conv_state = Some(s_f32.clone());
                        tree_cache.ssm_state = warm_state.clone();
                        tree_cache.arm_tree(plan.clone());

                        let ((y_tree, ()), routes) = recording_routes(|| {
                            let y = tree_cache
                                .advance_tree(
                                    cat.clone(),
                                    windows.clone(),
                                    &seed_data.q,
                                    &seed_data.k,
                                    &seed_data.v,
                                    &seed_data.g,
                                    &seed_data.beta,
                                )
                                .unwrap();
                            MlxExecPolicy::new().materialize(&y).unwrap();
                            // Compact replay metadata stays below full per-row state replication
                            // (and even below a single head state at realistic Dk >= 64).
                            let full_tree_state_bytes = (rows * hv * dv * dk * 4) as usize;
                            assert!(
                                tree_cache.tree_bytes() < full_tree_state_bytes,
                                "compact tree_bytes {} must stay below full state replication {}",
                                tree_cache.tree_bytes(),
                                full_tree_state_bytes
                            );
                            if dk >= 64 {
                                assert!(tree_cache.tree_bytes() < (hv * dv * dk * 4) as usize);
                            }
                            tree_cache.commit_tree(&path).unwrap();
                            let (c_live, s_live) = tree_cache.live_state().unwrap();
                            MlxExecPolicy::new()
                                .materialize_all([c_live, s_live])
                                .unwrap();
                            assert_eq!(tree_cache.tree_bytes(), 0);
                            (y, ())
                        });
                        assert_eq!(
                            routes,
                            [Route::TreeKernel, Route::Kernel],
                            "single dispatch tree forward + single dispatch commit replay"
                        );

                        // Sequential linear reference along `path` from identical initial cache.
                        let mut linear_cache = DeltaNetCache::new();
                        linear_cache.conv_state = Some(s_f32.clone());
                        linear_cache.ssm_state = warm_state.clone();
                        let path_i32: Vec<i32> = path.iter().map(|&r| r as i32).collect();
                        let pidx = Array::from_slice(&path_i32, &[path_i32.len() as i32]);
                        let pick = |a: &Array| a.take_axis(&pidx, 1).unwrap();
                        let x_branch = pick(&x_f32);
                        let (_, trace) =
                            causal_depthwise_conv_traced(&x_branch, &w_f32, &s_f32).unwrap();
                        let y_branch = linear_cache
                            .advance(
                                trace,
                                &pick(&seed_data.q),
                                &pick(&seed_data.k),
                                &pick(&seed_data.v),
                                &pick(&seed_data.g),
                                &pick(&seed_data.beta),
                            )
                            .unwrap();
                        let (lc, ls) = linear_cache.live_state().unwrap();
                        MlxExecPolicy::new()
                            .materialize_all([&y_branch, lc, ls])
                            .unwrap();

                        let y_tree_path = pick(&y_tree);
                        assert_eq!(
                            bit_mismatch(&y_tree_path, &y_branch),
                            None,
                            "bit-exact output mismatch for hk={hk} dk={dk} path={path:?}"
                        );
                        let (tc, ts) = tree_cache.live_state().unwrap();
                        assert_eq!(
                            bit_mismatch(tc, lc),
                            None,
                            "conv tail mismatch for path={path:?}"
                        );
                        assert_eq!(
                            bit_mismatch(ts, ls),
                            None,
                            "committed ssm_state mismatch for path={path:?}"
                        );
                    }
                }
            }
            crate::model_inference_device::record_model_inference_device();
            println!("\nMODEL_INFERENCE_BODY_COMPLETED primitives::gated_delta::tests::single_dispatch_gdn_tree_kernel_matches_sequential_branch_replay");
        });
    }

    #[test]
    fn gdn_1d_threadgroup_clamps_under_release_opt() {
        for &(total, expected_tg) in &[
            (0usize, 1i32),
            (1, 1),
            (48, 48),
            (63, 63),
            (64, 64),
            (128, 64),
            (255, 64),
            (256, 256),
            (4096, 256),
            (10848, 256),
        ] {
            let tg = gdn_1d_threadgroup(std::hint::black_box(total));
            assert_eq!(tg, expected_tg, "total={total}");
            assert!((1..=256).contains(&tg), "total={total} tg={tg}");
        }
    }
}
