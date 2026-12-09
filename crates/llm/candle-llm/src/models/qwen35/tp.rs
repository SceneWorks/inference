//! Tensor-parallel (TP=2) sharded layer construction and execution for [`Qwen35Model`] (`SW-7362`).
//!
//! Each rank holds an ordinary [`DecoderLayer`] with halved attention heads, halved Gated DeltaNet
//! key/value heads and conv channels, and halved dense or MoE FFN intermediate width. Norms,
//! routers, and Qwen4 residual-stream / n-gram / sparse-index metadata are replicated across both
//! ranks so each rank runs identical pre/post-block math, with two `AllReduce(Sum)` collectives
//! per layer (after the mixer output projection and after the FFN down projection).

use std::sync::Arc;

use candle_core::{DType, Device, Tensor};

use super::*;
use crate::tp::{shard_deltanet_qkv_rows, shard_tensor_half, Qwen35Tp2Plan, TpGroup};

/// Resident TP=2 decoder stack: rank 0 on `group.devices()[0]`, rank 1 on `group.devices()[1]`.
pub(super) struct Qwen35Tp2Stack {
    pub(super) group: Arc<TpGroup>,
    pub(super) ranks: [Vec<DecoderLayer>; 2],
    pub(super) rank1_device_rope: DeviceRope,
}

impl Qwen35Tp2Stack {
    pub(super) fn record(&self, census: &mut WeightCensus) {
        for rank_layers in &self.ranks {
            for layer in rank_layers {
                layer.record(census);
            }
        }
    }

    pub(super) fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.group.graph_support()?;
        for rank_layers in &self.ranks {
            if let Some(reason) = rank_layers.iter().find_map(|l| match &l.ffn {
                Ffn::Moe(m) => m.graph_refusal(),
                Ffn::Dense(_) => None,
            }) {
                return Err(reason);
            }
        }
        Ok(())
    }
}

fn require_dense_source(w: &Weights, key: &str, dtype: DType) -> Result<Tensor> {
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    if w.has_native_projection(key)
        || w.contains(&format!("{stem}.scales"))
        || core_llm::modelopt::quantized_stem(key, |k| w.contains(k)).is_some()
    {
        return Err(Error::Unsupported(format!(
            "tensor_parallel=2 requires unquantized dense checkpoint weights; `{key}` is packed"
        )));
    }
    if let Some(raw) = w.plain(key)? {
        if is_ggml_block_tensor(raw) {
            return Err(Error::Unsupported(format!(
                "tensor_parallel=2 requires unquantized dense checkpoint weights; `{key}` is stored as GGML blocks"
            )));
        }
    }
    if let Some(dense) = w.encoded_dense(key, dtype, Some(&Device::Cpu))? {
        return Ok(dense);
    }
    dense_weight(w, key, dtype)
}

fn build_horiz_group_from_tensors<const N: usize>(
    tensors: [Tensor; N],
    widths: [usize; N],
    formats: [Option<ProjectionFormat>; N],
    dev: &Device,
) -> Result<HorizGroup<N>> {
    let all_same_format = formats[1..]
        .iter()
        .all(|f| same_projection_format(formats[0].as_ref(), f.as_ref()));
    let nvfp4_ok = if matches!(formats[0], Some(ProjectionFormat::Nvfp4(_))) {
        let cols = tensors[0].dim(1)?;
        let total_rows: usize = widths.iter().sum();
        widths.iter().all(|&r| nvfp4_shape_refusal(r, cols).is_ok())
            && nvfp4_shape_refusal(total_rows, cols).is_ok()
    } else {
        true
    };
    if !unfused_projections_forced() && all_same_format && nvfp4_ok {
        // Concatenate sharded slices on CPU before uploading to `dev` so CUDA's stream-ordered
        // memory pool never holds duplicate transient copies of each piece alongside the fused
        // weight.
        let refs: Vec<&Tensor> = tensors.iter().collect();
        let fused_cpu = Tensor::cat(&refs, 0)?;
        drop(tensors);
        let fused = fused_cpu.to_device(dev)?;
        drop(fused_cpu);
        let proj = Projection::load_as(fused, None, formats[0].as_ref())?;
        return Ok(HorizGroup::Fused { proj, widths });
    }
    let mut separate = Vec::with_capacity(N);
    for (t, fmt) in tensors.into_iter().zip(formats) {
        separate.push(Projection::load_eligible(
            t.to_device(dev)?,
            None,
            fmt.as_ref(),
        )?);
    }
    Ok(HorizGroup::Separate(
        separate.try_into().unwrap_or_else(|_| unreachable!()),
    ))
}

fn build_tp2_delta_in_proj(
    tensors: [Tensor; 4],
    widths: [usize; 4],
    qkvz_fmt: Option<&ProjectionFormat>,
    dev: &Device,
) -> Result<DeltaInProj> {
    if !unfused_projections_forced() && qkvz_fmt.is_none() {
        let g = build_horiz_group_from_tensors(tensors, widths, [None, None, None, None], dev)?;
        return Ok(DeltaInProj::FusedAll(g));
    }
    let [qkv, z, a, b] = tensors;
    let qkvz = build_horiz_group_from_tensors(
        [qkv, z],
        [widths[0], widths[1]],
        [qkvz_fmt.cloned(), qkvz_fmt.cloned()],
        dev,
    )?;
    let ab = build_horiz_group_from_tensors([a, b], [widths[2], widths[3]], [None, None], dev)?;
    Ok(DeltaInProj::Paired { qkvz, ab })
}

/// Build the sharded rank-0 and rank-1 [`DecoderLayer`] pair for physical layer `i` from `w`.
///
/// Slices every weight before horizontal fusion so neither rank ever materializes the full
/// unfused layer on device.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_tp2_decoder_layer_pair(
    w: &Weights,
    prefix: &str,
    cfg: &Qwen35Config,
    plan: &Qwen35Tp2Plan,
    format: Option<&ProjectionFormat>,
    dtype: DType,
    devices: [&Device; 2],
    i: usize,
) -> Result<[DecoderLayer; 2]> {
    let eps = cfg.rms_norm_eps as f64;
    let join = |s: &str| -> String {
        if prefix.is_empty() {
            s.to_string()
        } else {
            format!("{prefix}.{s}")
        }
    };
    let lp = |s: &str| join(&format!("layers.{i}.{s}"));
    let gate_dtype = if cfg.sensenova_loop.is_some() {
        DType::BF16
    } else {
        dtype
    };
    let norm_w_on = |key: String, dev: &Device| -> Result<Tensor> {
        let weight = if cfg.f32_output_gate().is_some() {
            dense_weight(w, &key, DType::F32)?
        } else {
            dense_weight(w, &key, dtype)?
        };
        checkpoint_norm_weight(weight.to_device(dev)?, false)
    };

    let mixers: [Mixer; 2] = if cfg.is_linear(i) {
        let full_key_dim = (cfg.linear_key_head_dim * cfg.linear_num_key_heads) as usize;
        let full_value_dim = (cfg.linear_value_head_dim * cfg.linear_num_value_heads) as usize;
        let full_conv_dim = 2 * full_key_dim + full_value_dim;
        let conv_kernel = cfg.linear_conv_kernel_dim as usize;

        let conv_full = require_dense_source(w, &lp("linear_attn.conv1d.weight"), dtype)?
            .reshape((full_conv_dim, conv_kernel))?;
        let qkv_key = lp("linear_attn.in_proj_qkv.weight");
        let z_key = lp("linear_attn.in_proj_z.weight");
        let a_key = lp("linear_attn.in_proj_a.weight");
        let b_key = lp("linear_attn.in_proj_b.weight");
        let out_key = lp("linear_attn.out_proj.weight");

        let qkv_full = require_dense_source(w, &qkv_key, dtype)?;
        let z_full = require_dense_source(w, &z_key, dtype)?;
        let a_full = require_dense_source(w, &a_key, dtype)?;
        let b_full = require_dense_source(w, &b_key, dtype)?;
        let out_full = require_dense_source(w, &out_key, dtype)?;
        let a_log_full = dense_weight(w, &lp("linear_attn.A_log"), gate_dtype)?;
        let dt_bias_full = dense_weight(w, &lp("linear_attn.dt_bias"), gate_dtype)?;
        let norm_full = dense_weight(w, &lp("linear_attn.norm.weight"), dtype)?;

        let qkv_fmt = cfg.tensor_format(&qkv_key, format);
        let out_fmt = cfg.tensor_format(&out_key, format);

        let mut built = Vec::with_capacity(2);
        for (rank, dev) in devices.iter().copied().enumerate() {
            let qkv_r = shard_deltanet_qkv_rows(&qkv_full, full_key_dim, full_value_dim, rank)?;
            let z_r = shard_tensor_half(&z_full, 0, rank)?;
            let a_r = shard_tensor_half(&a_full, 0, rank)?;
            let b_r = shard_tensor_half(&b_full, 0, rank)?;
            let conv_r = shard_deltanet_qkv_rows(&conv_full, full_key_dim, full_value_dim, rank)?
                .to_device(dev)?;
            let a_log_r = shard_tensor_half(&a_log_full, 0, rank)?.to_device(dev)?;
            let dt_bias_r = shard_tensor_half(&dt_bias_full, 0, rank)?.to_device(dev)?;
            let norm_r = norm_full.to_device(dev)?;
            let out_r = shard_tensor_half(&out_full, 1, rank)?.to_device(dev)?;

            let in_proj = build_tp2_delta_in_proj(
                [qkv_r, z_r, a_r, b_r],
                [
                    plan.linear_conv_dim_per_rank,
                    plan.linear_value_dim_per_rank,
                    plan.linear_num_value_heads_per_rank,
                    plan.linear_num_value_heads_per_rank,
                ],
                qkv_fmt.as_ref(),
                dev,
            )?;
            let out_proj = Projection::load_eligible(out_r, None, out_fmt.as_ref())?;
            built.push(Mixer::Delta(GatedDeltaNet {
                adapters: Default::default(),
                f32_gate: cfg.f32_output_gate(),
                round_once: cfg.round_once(),
                in_proj,
                conv_weight: conv_r,
                a_log: a_log_r,
                dt_bias: dt_bias_r,
                norm_weight: norm_r,
                out_proj,
                num_k_heads: plan.linear_num_key_heads_per_rank,
                num_v_heads: plan.linear_num_value_heads_per_rank,
                head_k_dim: plan.linear_key_head_dim,
                head_v_dim: plan.linear_value_head_dim,
                key_dim: plan.linear_key_dim_per_rank,
                value_dim: plan.linear_value_dim_per_rank,
                conv_dim: plan.linear_conv_dim_per_rank,
                conv_kernel,
                eps,
            }));
        }
        built.try_into().unwrap_or_else(|_| unreachable!())
    } else {
        let q_key = lp("self_attn.q_proj.weight");
        let k_key = lp("self_attn.k_proj.weight");
        let v_key = lp("self_attn.v_proj.weight");
        let o_key = lp("self_attn.o_proj.weight");

        let q_full = require_dense_source(w, &q_key, dtype)?;
        let k_full = require_dense_source(w, &k_key, dtype)?;
        let v_full = require_dense_source(w, &v_key, dtype)?;
        let o_full = require_dense_source(w, &o_key, dtype)?;
        let q_fmt = cfg.tensor_format(&q_key, format);
        let k_fmt = cfg.tensor_format(&k_key, format);
        let v_fmt = cfg.tensor_format(&v_key, format);
        let o_fmt = cfg.tensor_format(&o_key, format);

        let nh = plan.num_heads_per_rank;
        let nkv = plan.num_kv_heads_per_rank;
        let hd = plan.head_dim;
        let groups = nh / nkv;

        let mut built = Vec::with_capacity(2);
        for (rank, dev) in devices.iter().copied().enumerate() {
            // `q_proj` is laid out head-major `[nh, 2 * hd]`, so halving dim 0 keeps each head's
            // `[query || gate]` pair intact.
            let q_r = shard_tensor_half(&q_full, 0, rank)?;
            let k_r = shard_tensor_half(&k_full, 0, rank)?;
            let v_r = shard_tensor_half(&v_full, 0, rank)?;
            let o_r = shard_tensor_half(&o_full, 1, rank)?.to_device(dev)?;
            let qkv = build_horiz_group_from_tensors(
                [q_r, k_r, v_r],
                [nh * hd * 2, nkv * hd, nkv * hd],
                [q_fmt.clone(), k_fmt.clone(), v_fmt.clone()],
                dev,
            )?;
            let o_proj = Projection::load_eligible(o_r, None, o_fmt.as_ref())?;
            built.push(Mixer::Attn(Qwen35Attention {
                adapters: Default::default(),
                qkv,
                o_proj,
                q_norm: norm_w_on(lp("self_attn.q_norm.weight"), dev)?,
                k_norm: norm_w_on(lp("self_attn.k_norm.weight"), dev)?,
                num_heads: nh,
                num_kv_heads: nkv,
                head_dim: hd,
                groups,
                scale: (cfg.head_dim as f32).powf(-0.5),
                eps,
                round_once: cfg.round_once(),
            }));
        }
        built.try_into().unwrap_or_else(|_| unreachable!())
    };

    let ffns: [Ffn; 2] = build_tp2_ffn_pair(
        w,
        &join(&format!("layers.{i}.")),
        cfg,
        plan,
        format,
        dtype,
        devices,
    )?;

    let residuals: [Residual; 2] = match &cfg.qwen4 {
        Some(qwen4) => {
            let mut built = Vec::with_capacity(2);
            for dev in devices {
                built.push(Residual::Streams(Box::new(qwen4::LayerStreams::load_on(
                    w,
                    &join(&format!("layers.{i}")),
                    qwen4.ngram.layers.contains(&i),
                    !cfg.is_linear(i),
                    cfg,
                    qwen4,
                    dtype,
                    dev,
                )?)));
            }
            built.try_into().unwrap_or_else(|_| unreachable!())
        }
        None => {
            let mut built = Vec::with_capacity(2);
            for dev in devices {
                built.push(Residual::Norms(Norms {
                    routers: None,
                    input_ln: norm_w_on(lp("input_layernorm.weight"), dev)?,
                    post_ln: norm_w_on(lp("post_attention_layernorm.weight"), dev)?,
                }));
            }
            built.try_into().unwrap_or_else(|_| unreachable!())
        }
    };

    let [m0, m1] = mixers;
    let [f0, f1] = ffns;
    let [r0, r1] = residuals;
    Ok([
        DecoderLayer {
            residual: r0,
            mixer: m0,
            ffn: f0,
            eps,
        },
        DecoderLayer {
            residual: r1,
            mixer: m1,
            ffn: f1,
            eps,
        },
    ])
}

#[allow(clippy::too_many_arguments)]
fn build_tp2_ffn_pair(
    w: &Weights,
    layer_prefix: &str,
    cfg: &Qwen35Config,
    plan: &Qwen35Tp2Plan,
    format: Option<&ProjectionFormat>,
    dtype: DType,
    devices: [&Device; 2],
) -> Result<[Ffn; 2]> {
    let lp = |s: &str| format!("{layer_prefix}{s}");
    let Some(moe) = &cfg.moe else {
        let gate_key = lp("mlp.gate_proj.weight");
        let up_key = lp("mlp.up_proj.weight");
        let down_key = lp("mlp.down_proj.weight");
        let gate_full = require_dense_source(w, &gate_key, dtype)?;
        let up_full = require_dense_source(w, &up_key, dtype)?;
        let down_full = require_dense_source(w, &down_key, dtype)?;
        let gate_fmt = cfg.tensor_format(&gate_key, format);
        let up_fmt = cfg.tensor_format(&up_key, format);
        let down_fmt = cfg.tensor_format(&down_key, format);
        let inter = plan.intermediate_size_per_rank;

        let mut built = Vec::with_capacity(2);
        for (rank, dev) in devices.iter().copied().enumerate() {
            let g_r = shard_tensor_half(&gate_full, 0, rank)?;
            let u_r = shard_tensor_half(&up_full, 0, rank)?;
            let d_r = shard_tensor_half(&down_full, 1, rank)?.to_device(dev)?;
            let gate_up = build_horiz_group_from_tensors(
                [g_r, u_r],
                [inter, inter],
                [gate_fmt.clone(), up_fmt.clone()],
                dev,
            )?;
            let down = Projection::load_eligible(d_r, None, down_fmt.as_ref())?;
            built.push(Ffn::Dense(Mlp { gate_up, down }));
        }
        return Ok(built.try_into().unwrap_or_else(|_| unreachable!()));
    };

    // Sparse MoE (Qwen4-35B-A3B and Qwen3.5-35B-A3B MoE):
    // Replicate `router` and `shared_expert_gate`; column-shard `gate`/`up` and row-shard `down`
    // for every routed expert and the shared expert.
    let ne = moe.num_experts as usize;
    let mi = moe.moe_intermediate_size as usize;
    let half_mi = plan
        .moe_intermediate_size_per_rank
        .expect("moe plan has moe_intermediate_size_per_rank");
    let hidden = cfg.hidden_size as usize;

    enum RankExperts {
        PerExpert([Vec<SwiGlu>; 2]),
        DenseStacks([crate::primitives::moe::ExpertBank; 2]),
    }

    let rank_experts = if w.contains(&lp("mlp.experts.0.gate_proj.weight")) {
        let mut per_rank: [Vec<SwiGlu>; 2] = [Vec::with_capacity(ne), Vec::with_capacity(ne)];
        for e in 0..ne {
            let gk = lp(&format!("mlp.experts.{e}.gate_proj.weight"));
            let uk = lp(&format!("mlp.experts.{e}.up_proj.weight"));
            let dk = lp(&format!("mlp.experts.{e}.down_proj.weight"));
            let g_full = require_dense_source(w, &gk, dtype)?;
            let u_full = require_dense_source(w, &uk, dtype)?;
            let d_full = require_dense_source(w, &dk, dtype)?;
            let g_fmt = cfg.tensor_format(&gk, format);
            let u_fmt = cfg.tensor_format(&uk, format);
            let d_fmt = cfg.tensor_format(&dk, format);
            for rank in 0..2 {
                let dev = devices[rank];
                let gate = Projection::load_eligible(
                    shard_tensor_half(&g_full, 0, rank)?.to_device(dev)?,
                    None,
                    g_fmt.as_ref(),
                )?;
                let up = Projection::load_eligible(
                    shard_tensor_half(&u_full, 0, rank)?.to_device(dev)?,
                    None,
                    u_fmt.as_ref(),
                )?;
                let down = Projection::load_eligible(
                    shard_tensor_half(&d_full, 1, rank)?.to_device(dev)?,
                    None,
                    d_fmt.as_ref(),
                )?;
                per_rank[rank].push(SwiGlu { gate, up, down });
            }
        }
        RankExperts::PerExpert(per_rank)
    } else {
        let gu_key = lp("mlp.experts.gate_up_proj");
        let down_key = lp("mlp.experts.down_proj");
        let gu_full = require_dense_source(w, &gu_key, dtype)?;
        let down_full = require_dense_source(w, &down_key, dtype)?;
        if gu_full.dims() != [ne, 2 * mi, hidden] {
            return Err(Error::Config(format!(
                "expert stack `{gu_key}` has shape {:?}, expected [{ne}, {}, {hidden}]",
                gu_full.dims(),
                2 * mi
            )));
        }
        if down_full.dims() != [ne, hidden, mi] {
            return Err(Error::Config(format!(
                "expert stack `{down_key}` has shape {:?}, expected [{ne}, {hidden}, {mi}]",
                down_full.dims(),
            )));
        }
        let gu_fmt = cfg.tensor_format(&gu_key, format);
        let d_fmt = cfg.tensor_format(&down_key, format);
        if gu_fmt.is_none() && d_fmt.is_none() {
            // Slice dense 3D expert stacks on CPU and upload only 3 contiguous stacks per rank,
            // avoiding 3*ne tiny GPU uploads + transient GPU `Tensor::stack` pool bloat.
            let mut banks = Vec::with_capacity(2);
            for (rank, dev) in devices.iter().copied().enumerate() {
                let gate = gu_full
                    .narrow(1, rank * half_mi, half_mi)?
                    .contiguous()?
                    .to_device(dev)?;
                let up = gu_full
                    .narrow(1, mi + rank * half_mi, half_mi)?
                    .contiguous()?
                    .to_device(dev)?;
                let down = down_full
                    .narrow(2, rank * half_mi, half_mi)?
                    .contiguous()?
                    .to_device(dev)?;
                banks.push(crate::primitives::moe::ExpertBank::from_dense_stacks(
                    gate, up, down,
                )?);
            }
            RankExperts::DenseStacks(banks.try_into().unwrap_or_else(|_| unreachable!()))
        } else {
            let mut per_rank: [Vec<SwiGlu>; 2] = [Vec::with_capacity(ne), Vec::with_capacity(ne)];
            for e in 0..ne {
                let gu_e = gu_full.narrow(0, e, 1)?.squeeze(0)?;
                let d_e = down_full.narrow(0, e, 1)?.squeeze(0)?;
                for rank in 0..2 {
                    let dev = devices[rank];
                    let gate_r = gu_e
                        .narrow(0, rank * half_mi, half_mi)?
                        .contiguous()?
                        .to_device(dev)?;
                    let up_r = gu_e
                        .narrow(0, mi + rank * half_mi, half_mi)?
                        .contiguous()?
                        .to_device(dev)?;
                    let down_r = d_e
                        .narrow(1, rank * half_mi, half_mi)?
                        .contiguous()?
                        .to_device(dev)?;
                    per_rank[rank].push(SwiGlu {
                        gate: Projection::load_eligible(gate_r, None, gu_fmt.as_ref())?,
                        up: Projection::load_eligible(up_r, None, gu_fmt.as_ref())?,
                        down: Projection::load_eligible(down_r, None, d_fmt.as_ref())?,
                    });
                }
            }
            RankExperts::PerExpert(per_rank)
        }
    };

    let router_full = require_dense_source(w, &lp("mlp.gate.weight"), dtype)?;
    let shared_gate_full = require_dense_source(w, &lp("mlp.shared_expert_gate.weight"), dtype)?;
    let sh_gk = lp("mlp.shared_expert.gate_proj.weight");
    let sh_uk = lp("mlp.shared_expert.up_proj.weight");
    let sh_dk = lp("mlp.shared_expert.down_proj.weight");
    let sh_g_full = require_dense_source(w, &sh_gk, dtype)?;
    let sh_u_full = require_dense_source(w, &sh_uk, dtype)?;
    let sh_d_full = require_dense_source(w, &sh_dk, dtype)?;
    let sh_g_fmt = cfg.tensor_format(&sh_gk, format);
    let sh_u_fmt = cfg.tensor_format(&sh_uk, format);
    let sh_d_fmt = cfg.tensor_format(&sh_dk, format);

    let mut built = Vec::with_capacity(2);
    let banks: [crate::primitives::moe::ExpertBank; 2] = match rank_experts {
        RankExperts::DenseStacks(b) => b,
        RankExperts::PerExpert([e0, e1]) => [
            crate::primitives::moe::ExpertBank::new(e0)?,
            crate::primitives::moe::ExpertBank::new(e1)?,
        ],
    };
    for (rank, bank) in banks.into_iter().enumerate() {
        let dev = devices[rank];
        let router = Projection::load_as(router_full.to_device(dev)?, None, None)?;
        let shared_gate = Projection::load_as(shared_gate_full.to_device(dev)?, None, None)?;
        let shared = SwiGlu {
            gate: Projection::load_eligible(
                shard_tensor_half(&sh_g_full, 0, rank)?.to_device(dev)?,
                None,
                sh_g_fmt.as_ref(),
            )?,
            up: Projection::load_eligible(
                shard_tensor_half(&sh_u_full, 0, rank)?.to_device(dev)?,
                None,
                sh_u_fmt.as_ref(),
            )?,
            down: Projection::load_eligible(
                shard_tensor_half(&sh_d_full, 1, rank)?.to_device(dev)?,
                None,
                sh_d_fmt.as_ref(),
            )?,
        };
        let block = SparseMoe::from_bank(
            router,
            dtype,
            ne,
            bank,
            shared,
            Some(shared_gate),
            MoeRouting {
                experts_per_tok: moe.experts_per_tok,
                norm_topk_prob: true,
                routed_scaling_factor: 1.0,
            },
        )?
        .with_round_once(cfg.round_once());
        built.push(Ffn::Moe(block));
    }
    Ok(built.try_into().unwrap_or_else(|_| unreachable!()))
}

/// Run one standard (`Residual::Norms`) decoder layer across rank 0 and rank 1 with two
/// `AllReduce(Sum)` collectives (after mixer output projection and after FFN down projection).
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_tp2_norms_layer(
    group: &TpGroup,
    layer0: &DecoderLayer,
    layer1: &DecoderLayer,
    h0: &Tensor,
    h1: &Tensor,
    cos0: &Tensor,
    sin0: &Tensor,
    cos1: &Tensor,
    sin1: &Tensor,
    cache0: &mut Qwen35LayerCache,
    cache1: &mut Qwen35LayerCache,
    formulation: AttnFormulation,
    pos0: Option<&DevicePositions>,
    pos1: Option<&DevicePositions>,
    start0: Option<&Tensor>,
    start1: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    let norms0 = layer0.norms()?;
    let norms1 = layer1.norms()?;
    let run_mixer = |layer: &DecoderLayer,
                     norms: &Norms,
                     h: &Tensor,
                     cos: &Tensor,
                     sin: &Tensor,
                     cache: &mut Qwen35LayerCache,
                     pos: Option<&DevicePositions>,
                     decode_start: Option<&Tensor>|
     -> Result<Tensor> {
        let normed = rms_norm(h, &norms.input_ln, layer.eps)?;
        match (&layer.mixer, cache) {
            (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => d.forward_at(&normed, c, pos),
            (Mixer::Attn(a), Qwen35LayerCache::Attn(c)) => a.forward(
                &normed,
                cos,
                sin,
                KvSlot::Growing(c, decode_start),
                formulation,
            ),
            (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(c)) => {
                let slot = match pos {
                    Some(p) => KvSlot::Indexed(c, p),
                    None => KvSlot::Static(c, decode_start),
                };
                a.forward(&normed, cos, sin, slot, formulation)
            }
            _ => Err(Error::Msg("qwen3_5 TP=2: cache/mixer type mismatch".into())),
        }
    };
    let r0_partial = run_mixer(layer0, norms0, h0, cos0, sin0, cache0, pos0, start0)?;
    let r1_partial = run_mixer(layer1, norms1, h1, cos1, sin1, cache1, pos1, start1)?;
    let (r0, r1) = group.all_reduce_sum(&r0_partial, &r1_partial)?;

    let (mid0, post0) = rms_norm_residual(h0, &r0, &norms0.post_ln, layer0.eps)?;
    let (mid1, post1) = rms_norm_residual(h1, &r1, &norms1.post_ln, layer1.eps)?;
    let m0_partial = layer0.ffn.forward(&post0)?;
    let m1_partial = layer1.ffn.forward(&post1)?;
    let (m0, m1) = group.all_reduce_sum(&m0_partial, &m1_partial)?;

    Ok((mid0.broadcast_add(&m0)?, mid1.broadcast_add(&m1)?))
}

/// Run one Qwen4 (`Residual::Streams`) decoder layer across rank 0 and rank 1 (prefill / eager).
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_tp2_streams_one_layer(
    group: &TpGroup,
    layer0: &DecoderLayer,
    layer1: &DecoderLayer,
    h0: &Tensor,
    h1: &Tensor,
    cos0: &Tensor,
    sin0: &Tensor,
    cos1: &Tensor,
    sin1: &Tensor,
    cache0: &mut Qwen35LayerCache,
    cache1: &mut Qwen35LayerCache,
    step0: &mut qwen4::Step<'_>,
    step1: &mut qwen4::Step<'_>,
    tap: &mut dyn FnMut(&Tensor) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    let (Residual::Streams(s0), Residual::Streams(s1)) = (&layer0.residual, &layer1.residual)
    else {
        return Err(DecoderLayer::mismatch());
    };
    let h0 = match &s0.lookup {
        None => h0.clone(),
        Some(lookup) => (h0 + lookup.forward(h0, step0)?)?,
    };
    let h1 = match &s1.lookup {
        None => h1.clone(),
        Some(lookup) => (h1 + lookup.forward(h1, step1)?)?,
    };

    let (mixed0, inject0) = s0.attention.prepare_around(&h0)?;
    let (mixed1, inject1) = s1.attention.prepare_around(&h1)?;
    tap(&mixed0)?;

    let run_mixer = |layer: &DecoderLayer,
                     streams: &qwen4::LayerStreams,
                     x: &Tensor,
                     cos: &Tensor,
                     sin: &Tensor,
                     cache: &mut Qwen35LayerCache,
                     step: &mut qwen4::Step<'_>|
     -> Result<Tensor> {
        let selections = match &streams.index {
            None => Vec::new(),
            Some(index) => {
                let mut states = step.indexes.next().ok_or_else(DecoderLayer::mismatch)?;
                index.select(x, cos, sin, &mut states, step.keep)?
            }
        };
        let ordinals = step.ordinals.iter_mut().map(|o| &mut **o);
        let mut selected: Selected<'_> = selections.into_iter().zip(ordinals).collect();
        match (&layer.mixer, cache) {
            (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => d.forward_at(x, c, None),
            (Mixer::Attn(a), Qwen35LayerCache::Attn(c)) => {
                let (sel, ord) = selected.first_mut().ok_or_else(DecoderLayer::mismatch)?;
                a.forward_selected(x, cos, sin, KvSlot::Growing(c, None), sel.as_ref(), ord)
            }
            (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(c)) => {
                let (sel, ord) = selected.first_mut().ok_or_else(DecoderLayer::mismatch)?;
                a.forward_selected(x, cos, sin, KvSlot::Static(c, None), sel.as_ref(), ord)
            }
            _ => Err(DecoderLayer::mismatch()),
        }
    };

    let r0_partial = run_mixer(layer0, s0, &mixed0, cos0, sin0, cache0, step0)?;
    let r1_partial = run_mixer(layer1, s1, &mixed1, cos1, sin1, cache1, step1)?;
    let (r0, r1) = group.all_reduce_sum(&r0_partial, &r1_partial)?;

    let h0 = s0.attention.finish_around(&h0, &r0, &inject0)?;
    let h1 = s1.attention.finish_around(&h1, &r1, &inject1)?;

    let (mlp_in0, mlp_inj0) = s0.mlp.prepare_around(&h0)?;
    let (mlp_in1, mlp_inj1) = s1.mlp.prepare_around(&h1)?;
    let m0_partial = layer0.ffn.forward(&mlp_in0)?;
    let m1_partial = layer1.ffn.forward(&mlp_in1)?;
    let (m0, m1) = group.all_reduce_sum(&m0_partial, &m1_partial)?;

    let out0 = s0.mlp.finish_around(&h0, &m0, &mlp_inj0)?;
    let out1 = s1.mlp.finish_around(&h1, &m1, &mlp_inj1)?;
    Ok((out0, out1))
}

/// Run one Qwen4 (`Residual::Streams`) device-positions / CUDA-graph layer across rank 0 and rank 1.
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_tp2_streams_at_layer(
    group: &TpGroup,
    layer0: &DecoderLayer,
    layer1: &DecoderLayer,
    h0: &Tensor,
    h1: &Tensor,
    cos0: &Tensor,
    sin0: &Tensor,
    cos1: &Tensor,
    sin1: &Tensor,
    cache0: &mut Qwen35LayerCache,
    cache1: &mut Qwen35LayerCache,
    pos0: &DevicePositions,
    pos1: &DevicePositions,
    fixed0: &qwen4::Fixed,
    fixed1: &qwen4::Fixed,
    vis0: Option<&qwen4::Visible>,
    vis1: Option<&qwen4::Visible>,
    [lookups, attentions]: &mut [usize; 2],
    tap: &mut dyn FnMut(&Tensor) -> Result<()>,
) -> Result<(Tensor, Tensor)> {
    let (Residual::Streams(s0), Residual::Streams(s1)) = (&layer0.residual, &layer1.residual)
    else {
        return Err(DecoderLayer::mismatch());
    };
    let (h0, h1) = match (&s0.lookup, &s1.lookup) {
        (None, None) => (h0.clone(), h1.clone()),
        (Some(l0), Some(l1)) => {
            let idx = *lookups;
            *lookups += 1;
            let u0 = fixed0.lookup(l0, idx, h0)?;
            let u1 = fixed1.lookup(l1, idx, h1)?;
            ((h0 + u0)?, (h1 + u1)?)
        }
        _ => return Err(DecoderLayer::mismatch()),
    };

    let (mixed0, inject0) = s0.attention.prepare_around(&h0)?;
    let (mixed1, inject1) = s1.attention.prepare_around(&h1)?;
    tap(&mixed0)?;

    let (r0_partial, r1_partial) = match (
        &layer0.mixer,
        &layer1.mixer,
        &s0.index,
        &s1.index,
        cache0,
        cache1,
    ) {
        (
            Mixer::Delta(d0),
            Mixer::Delta(d1),
            _,
            _,
            Qwen35LayerCache::Delta(c0),
            Qwen35LayerCache::Delta(c1),
        ) => (
            d0.forward_at(&mixed0, c0, Some(pos0))?,
            d1.forward_at(&mixed1, c1, Some(pos1))?,
        ),
        (
            Mixer::Attn(a0),
            Mixer::Attn(a1),
            Some(i0),
            Some(i1),
            Qwen35LayerCache::StaticAttn(c0),
            Qwen35LayerCache::StaticAttn(c1),
        ) => {
            let idx = *attentions;
            *attentions += 1;
            let reads0 = fixed0.select(i0, idx, &mixed0, cos0, sin0, vis0)?;
            let reads1 = fixed1.select(i1, idx, &mixed1, cos1, sin1, vis1)?;
            let start0 = pos0.start()?;
            let start1 = pos1.start()?;
            let slot0 = match &reads0 {
                Some(reads) => KvSlot::IndexedReads(c0, &start0, reads),
                None => KvSlot::Indexed(c0, pos0),
            };
            let slot1 = match &reads1 {
                Some(reads) => KvSlot::IndexedReads(c1, &start1, reads),
                None => KvSlot::Indexed(c1, pos1),
            };
            (
                a0.forward(&mixed0, cos0, sin0, slot0, AttnFormulation::Gqa)?,
                a1.forward(&mixed1, cos1, sin1, slot1, AttnFormulation::Gqa)?,
            )
        }
        _ => return Err(DecoderLayer::mismatch()),
    };
    let (r0, r1) = group.all_reduce_sum(&r0_partial, &r1_partial)?;

    let h0 = s0.attention.finish_around(&h0, &r0, &inject0)?;
    let h1 = s1.attention.finish_around(&h1, &r1, &inject1)?;

    let (mlp_in0, mlp_inj0) = s0.mlp.prepare_around(&h0)?;
    let (mlp_in1, mlp_inj1) = s1.mlp.prepare_around(&h1)?;
    let m0_partial = layer0.ffn.forward(&mlp_in0)?;
    let m1_partial = layer1.ffn.forward(&mlp_in1)?;
    let (m0, m1) = group.all_reduce_sum(&m0_partial, &m1_partial)?;

    let out0 = s0.mlp.finish_around(&h0, &m0, &mlp_inj0)?;
    let out1 = s1.mlp.finish_around(&h1, &m1, &mlp_inj1)?;
    Ok((out0, out1))
}

/// Run one eager tree-verify layer across rank 0 and rank 1 (`SW-F328` × `SW-7362`).
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_tp2_tree_layer(
    group: &TpGroup,
    layer0: &DecoderLayer,
    layer1: &DecoderLayer,
    h0: &Tensor,
    h1: &Tensor,
    cos0: &Tensor,
    sin0: &Tensor,
    cos1: &Tensor,
    sin1: &Tensor,
    cache0: &mut Qwen35LayerCache,
    cache1: &mut Qwen35LayerCache,
    plan: &TreePlan,
    mask0: &Tensor,
    mask1: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let norms0 = layer0.norms()?;
    let norms1 = layer1.norms()?;
    let run_mixer = |layer: &DecoderLayer,
                     norms: &Norms,
                     h: &Tensor,
                     cos: &Tensor,
                     sin: &Tensor,
                     cache: &mut Qwen35LayerCache,
                     mask: &Tensor|
     -> Result<Tensor> {
        let normed = rms_norm(h, &norms.input_ln, layer.eps)?;
        match (&layer.mixer, cache) {
            (Mixer::Delta(d), Qwen35LayerCache::Delta(c)) => d.forward_tree(&normed, c, plan),
            (Mixer::Attn(a), Qwen35LayerCache::Attn(c)) => a.forward(
                &normed,
                cos,
                sin,
                KvSlot::GrowingTree(c, mask),
                AttnFormulation::Gqa,
            ),
            (Mixer::Attn(a), Qwen35LayerCache::StaticAttn(c)) => a.forward(
                &normed,
                cos,
                sin,
                KvSlot::StaticTree(c, mask),
                AttnFormulation::Gqa,
            ),
            _ => Err(Error::Msg(
                "qwen3_5 TP=2 tree: cache/mixer type mismatch".into(),
            )),
        }
    };
    let r0_partial = run_mixer(layer0, norms0, h0, cos0, sin0, cache0, mask0)?;
    let r1_partial = run_mixer(layer1, norms1, h1, cos1, sin1, cache1, mask1)?;
    let (r0, r1) = group.all_reduce_sum(&r0_partial, &r1_partial)?;

    let (mid0, post0) = rms_norm_residual(h0, &r0, &norms0.post_ln, layer0.eps)?;
    let (mid1, post1) = rms_norm_residual(h1, &r1, &norms1.post_ln, layer1.eps)?;
    let m0_partial = layer0.ffn.forward(&post0)?;
    let m1_partial = layer1.ffn.forward(&post1)?;
    let (m0, m1) = group.all_reduce_sum(&m0_partial, &m1_partial)?;

    Ok((mid0.broadcast_add(&m0)?, mid1.broadcast_add(&m1)?))
}

/// Run one capture-safe bucketed tree-verify layer across rank 0 and rank 1 (`SW-F391` × `SW-7362`).
#[allow(clippy::too_many_arguments)]
pub(super) fn forward_tp2_tree_bucket_layer(
    group: &TpGroup,
    layer0: &DecoderLayer,
    layer1: &DecoderLayer,
    h0: &Tensor,
    h1: &Tensor,
    cos0: &Tensor,
    sin0: &Tensor,
    cos1: &Tensor,
    sin1: &Tensor,
    cache0: &mut Qwen35LayerCache,
    cache1: &mut Qwen35LayerCache,
    pos0: &DevicePositions,
    pos1: &DevicePositions,
    start0: &Tensor,
    start1: &Tensor,
    parents0: &Tensor,
    parents1: &Tensor,
    mask0: &Tensor,
    mask1: &Tensor,
    dws0: Option<&DeltaTreeWorkspace>,
    dws1: Option<&DeltaTreeWorkspace>,
    padded_rows: usize,
) -> Result<(Tensor, Tensor)> {
    let norms0 = layer0.norms()?;
    let norms1 = layer1.norms()?;
    let normed0 = rms_norm(h0, &norms0.input_ln, layer0.eps)?;
    let normed1 = rms_norm(h1, &norms1.input_ln, layer1.eps)?;

    let (r0_partial, r1_partial) = match (&layer0.mixer, &layer1.mixer, cache0, cache1) {
        (
            Mixer::Delta(d0),
            Mixer::Delta(d1),
            Qwen35LayerCache::Delta(c0),
            Qwen35LayerCache::Delta(c1),
        ) => {
            let dws0 = dws0.ok_or_else(|| {
                Error::Msg("Qwen35Model TP=2 tree bucket: missing rank0 delta workspace".into())
            })?;
            let dws1 = dws1.ok_or_else(|| {
                Error::Msg("Qwen35Model TP=2 tree bucket: missing rank1 delta workspace".into())
            })?;
            (
                d0.forward_tree_bucket(&normed0, c0, pos0, parents0, dws0, padded_rows)?,
                d1.forward_tree_bucket(&normed1, c1, pos1, parents1, dws1, padded_rows)?,
            )
        }
        (
            Mixer::Attn(a0),
            Mixer::Attn(a1),
            Qwen35LayerCache::StaticAttn(s0),
            Qwen35LayerCache::StaticAttn(s1),
        ) => (
            a0.forward(
                &normed0,
                cos0,
                sin0,
                KvSlot::IndexedTree(s0, start0, mask0),
                AttnFormulation::Gqa,
            )?,
            a1.forward(
                &normed1,
                cos1,
                sin1,
                KvSlot::IndexedTree(s1, start1, mask1),
                AttnFormulation::Gqa,
            )?,
        ),
        _ => {
            return Err(Error::Msg(
                "Qwen35Model TP=2 tree bucket: requires static KV and DeltaNet slots".into(),
            ))
        }
    };
    let (r0, r1) = group.all_reduce_sum(&r0_partial, &r1_partial)?;

    let (mid0, post0) = rms_norm_residual(h0, &r0, &norms0.post_ln, layer0.eps)?;
    let (mid1, post1) = rms_norm_residual(h1, &r1, &norms1.post_ln, layer1.eps)?;
    let m0_partial = layer0.ffn.forward(&post0)?;
    let m1_partial = layer1.ffn.forward(&post1)?;
    let (m0, m1) = group.all_reduce_sum(&m0_partial, &m1_partial)?;

    Ok((mid0.broadcast_add(&m0)?, mid1.broadcast_add(&m1)?))
}
