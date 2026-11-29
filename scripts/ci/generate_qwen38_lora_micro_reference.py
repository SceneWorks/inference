#!/usr/bin/env python3
"""Deterministic Qwen3.5 / Qwen3.8 LoRA micro-reference generator and verifier (SW-7290).

Uses only the Python standard library (zero numpy/torch dependency) so CPU-only CI and
developer hosts can verify adapter scaling, linear-attention (Gated DeltaNet), gated full
attention with partial NeoX RoPE, SwiGLU MLP, and base-vs-adapted logits in IEEE-754
double precision.

Usage:
    python3.12 scripts/ci/generate_qwen38_lora_micro_reference.py --output release/qwen38-lora-micro-reference.json
    python3.12 scripts/ci/generate_qwen38_lora_micro_reference.py --verify release/qwen38-lora-micro-reference.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "release" / "qwen38-lora-micro-reference.json"
SEED = 0x5177_3820_7290_0001
MASK64 = (1 << 64) - 1


class SplitMix64:
    """Deterministic integer PRNG matching core-llm-testkit conventions."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E37_79B9_7F4A_7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def uniform(self, low: float, high: float) -> float:
        # 53-bit exact mantissa fraction in [0, 1).
        u = (self.next_u64() >> 11) / float(1 << 53)
        return low + (high - low) * u

    def matrix(self, rows: int, cols: int, scale: float) -> list[list[float]]:
        return [
            [round(self.uniform(-scale, scale), 8) for _ in range(cols)]
            for _ in range(rows)
        ]

    def vector(self, length: int, low: float, high: float) -> list[float]:
        return [round(self.uniform(low, high), 8) for _ in range(length)]


def micro_config() -> dict[str, Any]:
    return {
        "architectures": ["Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_text",
        "dtype": "float32",
        "num_hidden_layers": 2,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 4,
        "attn_output_gate": True,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        "vocab_size": 24,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "partial_rotary_factor": 0.5,
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
        "partial_rotary_factor": 0.5,
        "rope_theta": 10000.0,
        "full_attention_interval": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": False,
    }


def matvec(w: list[list[float]], x: list[float]) -> list[float]:
    return [sum(wi * xi for wi, xi in zip(row, x)) for row in w]


def lora_scale(lora_alpha: float, rank: int, use_rslora: bool) -> float:
    return lora_alpha / math.sqrt(rank) if use_rslora else lora_alpha / float(rank)


def linear_with_optional_lora(
    w: list[list[float]],
    x: list[float],
    lora_pair: tuple[list[list[float]], list[list[float]], float] | None,
) -> list[float]:
    base = matvec(w, x)
    if lora_pair is None:
        return base
    a, b, scale = lora_pair
    hidden_lora = matvec(a, x)
    delta = matvec(b, hidden_lora)
    return [bv + scale * dv for bv, dv in zip(base, delta)]


def rms_norm(x: list[float], weight: list[float], eps: float, zero_centered: bool) -> list[float]:
    mean_sq = sum(v * v for v in x) / float(len(x))
    inv = 1.0 / math.sqrt(mean_sq + eps)
    if zero_centered:
        return [v * inv * (1.0 + w) for v, w in zip(x, weight)]
    return [v * inv * w for v, w in zip(x, weight)]


def l2norm(x: list[float], eps: float) -> list[float]:
    ss = sum(v * v for v in x)
    inv = 1.0 / math.sqrt(ss + eps)
    return [v * inv for v in x]


def sigmoid(v: float) -> float:
    if v >= 0.0:
        z = math.exp(-v)
        return 1.0 / (1.0 + z)
    z = math.exp(v)
    return z / (1.0 + z)


def silu(v: float) -> float:
    return v * sigmoid(v)


def softplus(v: float) -> float:
    if v > 30.0:
        return v
    if v < -30.0:
        return math.exp(v)
    return math.log1p(math.exp(v))


def apply_partial_neox_rope(
    vec: list[float], pos: int, rotary_dim: int, rope_theta: float
) -> list[float]:
    out = list(vec)
    half = rotary_dim // 2
    for i in range(half):
        inv_freq = 1.0 / (rope_theta ** ((2.0 * i) / float(rotary_dim)))
        angle = float(pos) * inv_freq
        c = math.cos(angle)
        s = math.sin(angle)
        x0 = vec[i]
        x1 = vec[i + half]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def build_base_weights(cfg: dict[str, Any]) -> dict[str, Any]:
    rng = SplitMix64(SEED)
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    hk = cfg["linear_num_key_heads"]
    hv = cfg["linear_num_value_heads"]
    dk = cfg["linear_key_head_dim"]
    dv = cfg["linear_value_head_dim"]
    kk = cfg["linear_conv_kernel_dim"]
    vocab = cfg["vocab_size"]
    key_dim = hk * dk
    value_dim = hv * dv
    conv_dim = 2 * key_dim + value_dim

    weights: dict[str, Any] = {
        "model.embed_tokens.weight": rng.matrix(vocab, h, 0.35),
        "model.norm.weight": rng.vector(h, -0.1, 0.1),
        "lm_head.weight": rng.matrix(vocab, h, 0.3),
        # Layer 0: linear_attention + mlp
        "model.layers.0.input_layernorm.weight": rng.vector(h, -0.1, 0.1),
        "model.layers.0.post_attention_layernorm.weight": rng.vector(h, -0.1, 0.1),
        "model.layers.0.linear_attn.in_proj_qkv.weight": rng.matrix(conv_dim, h, 0.25),
        "model.layers.0.linear_attn.in_proj_z.weight": rng.matrix(value_dim, h, 0.25),
        "model.layers.0.linear_attn.in_proj_a.weight": rng.matrix(hv, h, 0.25),
        "model.layers.0.linear_attn.in_proj_b.weight": rng.matrix(hv, h, 0.25),
        "model.layers.0.linear_attn.out_proj.weight": rng.matrix(h, value_dim, 0.25),
        # [conv_dim, 1, K] stored in HF safetensors; we keep [conv_dim, K] directly alongside shape.
        "model.layers.0.linear_attn.conv1d.weight": [
            [round(rng.uniform(-0.3, 0.3), 8) for _ in range(kk)]
            for _ in range(conv_dim)
        ],
        "model.layers.0.linear_attn.A_log": rng.vector(hv, -1.2, -0.2),
        "model.layers.0.linear_attn.dt_bias": rng.vector(hv, -0.2, 0.2),
        "model.layers.0.linear_attn.norm.weight": rng.vector(dv, 0.85, 1.15),
        "model.layers.0.mlp.gate_proj.weight": rng.matrix(inter, h, 0.25),
        "model.layers.0.mlp.up_proj.weight": rng.matrix(inter, h, 0.25),
        "model.layers.0.mlp.down_proj.weight": rng.matrix(h, inter, 0.25),
        # Layer 1: full_attention + mlp
        "model.layers.1.input_layernorm.weight": rng.vector(h, -0.1, 0.1),
        "model.layers.1.post_attention_layernorm.weight": rng.vector(h, -0.1, 0.1),
        "model.layers.1.self_attn.q_proj.weight": rng.matrix(nh * hd * 2, h, 0.25),
        "model.layers.1.self_attn.k_proj.weight": rng.matrix(nkv * hd, h, 0.25),
        "model.layers.1.self_attn.v_proj.weight": rng.matrix(nkv * hd, h, 0.25),
        "model.layers.1.self_attn.o_proj.weight": rng.matrix(h, nh * hd, 0.25),
        "model.layers.1.self_attn.q_norm.weight": rng.vector(hd, -0.1, 0.1),
        "model.layers.1.self_attn.k_norm.weight": rng.vector(hd, -0.1, 0.1),
        "model.layers.1.mlp.gate_proj.weight": rng.matrix(inter, h, 0.25),
        "model.layers.1.mlp.up_proj.weight": rng.matrix(inter, h, 0.25),
        "model.layers.1.mlp.down_proj.weight": rng.matrix(h, inter, 0.25),
    }
    return weights


def projection_dims(cfg: dict[str, Any]) -> dict[str, tuple[int, int]]:
    h = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    q_out = nh * hd * (2 if cfg["attn_output_gate"] else 1)
    kv_out = nkv * hd
    attn_out = nh * hd
    key_dim = cfg["linear_num_key_heads"] * cfg["linear_key_head_dim"]
    val_dim = cfg["linear_num_value_heads"] * cfg["linear_value_head_dim"]
    conv_dim = 2 * key_dim + val_dim
    hv = cfg["linear_num_value_heads"]
    return {
        "self_attn.q_proj": (q_out, h),
        "self_attn.k_proj": (kv_out, h),
        "self_attn.v_proj": (kv_out, h),
        "self_attn.o_proj": (h, attn_out),
        "linear_attn.in_proj_qkv": (conv_dim, h),
        "linear_attn.in_proj_z": (val_dim, h),
        "linear_attn.in_proj_a": (hv, h),
        "linear_attn.in_proj_b": (hv, h),
        "linear_attn.out_proj": (h, val_dim),
        "mlp.gate_proj": (inter, h),
        "mlp.up_proj": (inter, h),
        "mlp.down_proj": (h, inter),
    }


def build_adapter_case(
    cfg: dict[str, Any],
    seed: int,
    target_suffixes: list[tuple[int, str]],
    default_r: int,
    default_alpha: float,
    use_rslora: bool,
    rank_pattern: dict[str, int] | None = None,
    alpha_pattern: dict[str, float] | None = None,
) -> dict[str, Any]:
    rng = SplitMix64(seed)
    dims = projection_dims(cfg)
    rank_pattern = rank_pattern or {}
    alpha_pattern = alpha_pattern or {}
    tensors: dict[str, list[list[float]]] = {}
    resolved: list[dict[str, Any]] = []
    short_targets: list[str] = []

    for layer, suffix in target_suffixes:
        short = suffix.split(".")[-1]
        if short not in short_targets:
            short_targets.append(short)
        out_f, in_f = dims[suffix]
        layer_suffix = f"layers.{layer}.{suffix}"
        r = rank_pattern.get(layer_suffix, rank_pattern.get(suffix, rank_pattern.get(short, default_r)))
        alpha = alpha_pattern.get(layer_suffix, alpha_pattern.get(suffix, alpha_pattern.get(short, default_alpha)))
        scale = lora_scale(alpha, r, use_rslora)
        prefix = f"base_model.model.model.layers.{layer}.{suffix}"
        a_key = f"{prefix}.lora_A.weight"
        b_key = f"{prefix}.lora_B.weight"
        a = rng.matrix(r, in_f, 0.35)
        b = rng.matrix(out_f, r, 0.35)
        tensors[a_key] = a
        tensors[b_key] = b
        resolved.append(
            {
                "layer": layer,
                "suffix": suffix,
                "module_path": layer_suffix,
                "lora_a_key": a_key,
                "lora_b_key": b_key,
                "rank": r,
                "lora_alpha": alpha,
                "scale": scale,
                "in_features": in_f,
                "out_features": out_f,
            }
        )

    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "sceneworks-micro/Qwen3.8-micro",
        "r": default_r,
        "lora_alpha": default_alpha,
        "use_rslora": use_rslora,
        "use_dora": False,
        "use_qalora": False,
        "fan_in_fan_out": False,
        "bias": "none",
        "lora_bias": False,
        "modules_to_save": None,
        "target_modules": short_targets,
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
    }
    return {
        "adapter_config": adapter_cfg,
        "tensors": tensors,
        "resolved": resolved,
    }


def forward_micro_decoder(
    cfg: dict[str, Any],
    base_weights: dict[str, Any],
    adapter_case: dict[str, Any] | None,
    token_ids: list[int],
) -> dict[str, Any]:
    h = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    hk = cfg["linear_num_key_heads"]
    hv = cfg["linear_num_value_heads"]
    dk = cfg["linear_key_head_dim"]
    dv = cfg["linear_value_head_dim"]
    kk = cfg["linear_conv_kernel_dim"]
    eps = cfg["rms_norm_eps"]
    rotary_dim = int(round(hd * cfg["partial_rotary_factor"])) & ~1
    rope_theta = cfg["rope_theta"]
    seq_len = len(token_ids)

    lora_map: dict[str, tuple[list[list[float]], list[list[float]], float]] = {}
    if adapter_case is not None:
        tensors = adapter_case["tensors"]
        for item in adapter_case["resolved"]:
            lora_map[item["module_path"]] = (
                tensors[item["lora_a_key"]],
                tensors[item["lora_b_key"]],
                float(item["scale"]),
            )

    def proj(layer: int, suffix: str, x: list[float]) -> list[float]:
        w = base_weights[f"model.layers.{layer}.{suffix}.weight"]
        lp = lora_map.get(f"layers.{layer}.{suffix}")
        return linear_with_optional_lora(w, x, lp)

    embed = base_weights["model.embed_tokens.weight"]
    hidden_seq = [list(embed[tok]) for tok in token_ids]

    for layer_idx, layer_type in enumerate(cfg["layer_types"]):
        in_ln_w = base_weights[f"model.layers.{layer_idx}.input_layernorm.weight"]
        post_ln_w = base_weights[f"model.layers.{layer_idx}.post_attention_layernorm.weight"]
        normed_seq = [rms_norm(x, in_ln_w, eps, zero_centered=True) for x in hidden_seq]

        if layer_type == "linear_attention":
            key_dim = hk * dk
            val_dim = hv * dv
            conv_dim = 2 * key_dim + val_dim
            mixed_seq = [proj(layer_idx, "linear_attn.in_proj_qkv", x) for x in normed_seq]
            z_seq = [proj(layer_idx, "linear_attn.in_proj_z", x) for x in normed_seq]
            a_seq = [proj(layer_idx, "linear_attn.in_proj_a", x) for x in normed_seq]
            b_seq = [proj(layer_idx, "linear_attn.in_proj_b", x) for x in normed_seq]

            padded = [[0.0] * conv_dim for _ in range(kk - 1)] + mixed_seq
            conv_w = base_weights[f"model.layers.{layer_idx}.linear_attn.conv1d.weight"]
            a_log = base_weights[f"model.layers.{layer_idx}.linear_attn.A_log"]
            dt_bias = base_weights[f"model.layers.{layer_idx}.linear_attn.dt_bias"]
            gd_norm_w = base_weights[f"model.layers.{layer_idx}.linear_attn.norm.weight"]

            # Recurrent state [Hv][Dv][Dk]
            state = [[[0.0] * dk for _ in range(dv)] for _ in range(hv)]
            heads_per_group = hv // hk
            q_scale = dk ** -0.5

            mixer_outs: list[list[float]] = []
            for t in range(seq_len):
                conv_out = [0.0] * conv_dim
                for c in range(conv_dim):
                    acc = 0.0
                    for j in range(kk):
                        acc += padded[t + j][c] * conv_w[c][j]
                    conv_out[c] = silu(acc)

                q_raw = conv_out[:key_dim]
                k_raw = conv_out[key_dim : 2 * key_dim]
                v_raw = conv_out[2 * key_dim :]

                q_heads = [
                    [v * q_scale for v in l2norm(q_raw[kh * dk : (kh + 1) * dk], 1e-6)]
                    for kh in range(hk)
                ]
                k_heads = [
                    l2norm(k_raw[kh * dk : (kh + 1) * dk], 1e-6)
                    for kh in range(hk)
                ]

                y_flat: list[float] = []
                for vh in range(hv):
                    kh = vh // heads_per_group
                    q_v = q_heads[kh]
                    k_v = k_heads[kh]
                    v_v = v_raw[vh * dv : (vh + 1) * dv]
                    z_v = z_seq[t][vh * dv : (vh + 1) * dv]
                    beta_t = sigmoid(b_seq[t][vh])
                    g_t = math.exp(-math.exp(a_log[vh]) * softplus(a_seq[t][vh] + dt_bias[vh]))

                    s_mat = state[vh]
                    # Decay S = S * g
                    for row in range(dv):
                        for col in range(dk):
                            s_mat[row][col] *= g_t
                    # kv_mem = S @ k
                    kv_mem = [
                        sum(s_mat[row][col] * k_v[col] for col in range(dk))
                        for row in range(dv)
                    ]
                    # delta = (v - kv_mem) * beta; S += outer(delta, k)
                    for row in range(dv):
                        delta = (v_v[row] - kv_mem[row]) * beta_t
                        for col in range(dk):
                            s_mat[row][col] += delta * k_v[col]
                    # y = S @ q
                    y_v = [
                        sum(s_mat[row][col] * q_v[col] for col in range(dk))
                        for row in range(dv)
                    ]
                    norm_y = rms_norm(y_v, gd_norm_w, eps, zero_centered=False)
                    y_flat.extend(ny * silu(zv) for ny, zv in zip(norm_y, z_v))

                mixer_outs.append(proj(layer_idx, "linear_attn.out_proj", y_flat))
        else:
            q_norm_w = base_weights[f"model.layers.{layer_idx}.self_attn.q_norm.weight"]
            k_norm_w = base_weights[f"model.layers.{layer_idx}.self_attn.k_norm.weight"]
            heads_per_kv = nh // nkv
            attn_scale = hd ** -0.5

            q_seq: list[list[list[float]]] = []
            k_seq: list[list[list[float]]] = []
            v_seq: list[list[list[float]]] = []
            gate_seq: list[list[float]] = []

            for pos, x in enumerate(normed_seq):
                qg = proj(layer_idx, "self_attn.q_proj", x)
                k_proj_out = proj(layer_idx, "self_attn.k_proj", x)
                v_proj_out = proj(layer_idx, "self_attn.v_proj", x)

                q_heads_t: list[list[float]] = []
                gate_t: list[float] = []
                for head in range(nh):
                    base_off = head * 2 * hd
                    q_slice = qg[base_off : base_off + hd]
                    g_slice = qg[base_off + hd : base_off + 2 * hd]
                    q_normed = rms_norm(q_slice, q_norm_w, eps, zero_centered=True)
                    q_heads_t.append(
                        apply_partial_neox_rope(q_normed, pos, rotary_dim, rope_theta)
                    )
                    gate_t.extend(g_slice)

                k_heads_t: list[list[float]] = []
                v_heads_t: list[list[float]] = []
                for kv_h in range(nkv):
                    k_slice = k_proj_out[kv_h * hd : (kv_h + 1) * hd]
                    v_slice = v_proj_out[kv_h * hd : (kv_h + 1) * hd]
                    k_normed = rms_norm(k_slice, k_norm_w, eps, zero_centered=True)
                    k_heads_t.append(
                        apply_partial_neox_rope(k_normed, pos, rotary_dim, rope_theta)
                    )
                    v_heads_t.append(v_slice)

                q_seq.append(q_heads_t)
                k_seq.append(k_heads_t)
                v_seq.append(v_heads_t)
                gate_seq.append(gate_t)

            mixer_outs = []
            for t in range(seq_len):
                merged: list[float] = []
                for head in range(nh):
                    kv_h = head // heads_per_kv
                    q_vec = q_seq[t][head]
                    scores = [
                        sum(q_vec[d] * k_seq[s][kv_h][d] for d in range(hd)) * attn_scale
                        for s in range(t + 1)
                    ]
                    m = max(scores)
                    exps = [math.exp(sc - m) for sc in scores]
                    denom = sum(exps)
                    weights_attn = [ev / denom for ev in exps]
                    head_out = [
                        sum(weights_attn[s] * v_seq[s][kv_h][d] for s in range(t + 1))
                        for d in range(hd)
                    ]
                    merged.extend(head_out)
                gated = [mv * sigmoid(gv) for mv, gv in zip(merged, gate_seq[t])]
                mixer_outs.append(proj(layer_idx, "self_attn.o_proj", gated))

        # Residual + MLP
        mid_seq = [
            [x_i + m_i for x_i, m_i in zip(x, m)]
            for x, m in zip(hidden_seq, mixer_outs)
        ]
        next_hidden: list[list[float]] = []
        for mid in mid_seq:
            norm_mid = rms_norm(mid, post_ln_w, eps, zero_centered=True)
            g_out = [silu(v) for v in proj(layer_idx, "mlp.gate_proj", norm_mid)]
            u_out = proj(layer_idx, "mlp.up_proj", norm_mid)
            ffn_in = [gi * ui for gi, ui in zip(g_out, u_out)]
            mlp_out = proj(layer_idx, "mlp.down_proj", ffn_in)
            next_hidden.append([mi + oi for mi, oi in zip(mid, mlp_out)])
        hidden_seq = next_hidden

    final_norm_w = base_weights["model.norm.weight"]
    lm_head_w = base_weights["lm_head.weight"]
    normalized_last = rms_norm(hidden_seq[-1], final_norm_w, eps, zero_centered=True)
    last_logits = matvec(lm_head_w, normalized_last)
    argmax_token = max(range(len(last_logits)), key=lambda idx: last_logits[idx])
    return {
        "tokens": token_ids,
        "last_hidden_normalized": normalized_last,
        "last_logits": last_logits,
        "argmax_next_token": argmax_token,
    }


def round_floats(value: Any, digits: int = 9) -> Any:
    if isinstance(value, float):
        rounded = round(value, digits)
        return 0.0 if rounded == 0.0 else rounded
    if isinstance(value, list):
        return [round_floats(item, digits) for item in value]
    if isinstance(value, dict):
        return {k: round_floats(v, digits) for k, v in value.items()}
    return value


def generate_reference() -> dict[str, Any]:
    cfg = micro_config()
    base_weights = build_base_weights(cfg)

    pi_style_targets = [
        (0, "mlp.gate_proj"),
        (0, "mlp.up_proj"),
        (0, "mlp.down_proj"),
        (1, "self_attn.q_proj"),
        (1, "self_attn.k_proj"),
        (1, "self_attn.v_proj"),
        (1, "self_attn.o_proj"),
        (1, "mlp.gate_proj"),
        (1, "mlp.up_proj"),
        (1, "mlp.down_proj"),
    ]
    case_pi_style = build_adapter_case(
        cfg,
        seed=SEED + 101,
        target_suffixes=pi_style_targets,
        default_r=2,
        default_alpha=12.0,
        use_rslora=False,
    )

    all_proj_targets = [
        (0, "linear_attn.in_proj_qkv"),
        (0, "linear_attn.in_proj_z"),
        (0, "linear_attn.in_proj_a"),
        (0, "linear_attn.in_proj_b"),
        (0, "linear_attn.out_proj"),
        (0, "mlp.gate_proj"),
        (0, "mlp.up_proj"),
        (0, "mlp.down_proj"),
        (1, "self_attn.q_proj"),
        (1, "self_attn.k_proj"),
        (1, "self_attn.v_proj"),
        (1, "self_attn.o_proj"),
        (1, "mlp.gate_proj"),
        (1, "mlp.up_proj"),
        (1, "mlp.down_proj"),
    ]
    case_all_rslora = build_adapter_case(
        cfg,
        seed=SEED + 202,
        target_suffixes=all_proj_targets,
        default_r=4,
        default_alpha=6.0,
        use_rslora=True,
        rank_pattern={"layers.0.mlp.down_proj": 2},
        alpha_pattern={"layers.0.mlp.down_proj": 4.0},
    )

    # Single-projection reference checks (isolates linear + LoRA math from full decoder).
    probe_rng = SplitMix64(SEED + 303)
    probe_x = probe_rng.vector(cfg["hidden_size"], -1.0, 1.0)
    proj_checks = []
    for label, case, layer, suffix in [
        ("pi_style_layer1_self_attn_q_proj", case_pi_style, 1, "self_attn.q_proj"),
        ("pi_style_layer0_mlp_gate_proj", case_pi_style, 0, "mlp.gate_proj"),
        ("rslora_layer0_linear_attn_in_proj_qkv", case_all_rslora, 0, "linear_attn.in_proj_qkv"),
    ]:
        w = base_weights[f"model.layers.{layer}.{suffix}.weight"]
        item = next(
            it for it in case["resolved"] if it["layer"] == layer and it["suffix"] == suffix
        )
        a = case["tensors"][item["lora_a_key"]]
        b = case["tensors"][item["lora_b_key"]]
        scale = float(item["scale"])
        proj_checks.append(
            {
                "id": label,
                "layer": layer,
                "suffix": suffix,
                "scale": scale,
                "input": probe_x,
                "base_output": matvec(w, probe_x),
                "adapted_output": linear_with_optional_lora(w, probe_x, (a, b, scale)),
            }
        )

    prompts = [
        {"id": "micro_prompt_a", "tokens": [1, 5, 11, 19]},
        {"id": "micro_prompt_b", "tokens": [2, 7, 13]},
    ]
    prompt_outputs = []
    for p in prompts:
        base_out = forward_micro_decoder(cfg, base_weights, None, p["tokens"])
        pi_out = forward_micro_decoder(cfg, base_weights, case_pi_style, p["tokens"])
        rs_out = forward_micro_decoder(cfg, base_weights, case_all_rslora, p["tokens"])
        # Incremental decode token parity check (prefill + 1 step equals full prompt+token forward).
        pi_next = p["tokens"] + [pi_out["argmax_next_token"]]
        pi_next_out = forward_micro_decoder(cfg, base_weights, case_pi_style, pi_next)
        prompt_outputs.append(
            {
                "id": p["id"],
                "tokens": p["tokens"],
                "base": base_out,
                "pi_style_lora": pi_out,
                "pi_style_next_step": pi_next_out,
                "all_projections_rslora": rs_out,
            }
        )

    body = {
        "schema_version": 1,
        "kind": "qwen38-lora-micro-reference",
        "generator": "scripts/ci/generate_qwen38_lora_micro_reference.py",
        "seed": SEED,
        "config": cfg,
        "base_weights": base_weights,
        "adapters": {
            "pi_style_lora": case_pi_style,
            "all_projections_rslora": case_all_rslora,
        },
        "projection_checks": round_floats(proj_checks, 9),
        "prompt_outputs": round_floats(prompt_outputs, 9),
    }
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    body["reference_sha256"] = hashlib.sha256(canonical).hexdigest()
    return body


def verify_reference(path: Path) -> list[str]:
    errors: list[str] = []
    if not path.is_file():
        return [f"missing micro reference file: {path}"]
    actual = json.loads(path.read_text(encoding="utf-8"))
    expected = generate_reference()
    if actual != expected:
        errors.append(
            f"{path} differs from deterministic generator output "
            f"(actual sha={actual.get('reference_sha256')}, expected sha={expected['reference_sha256']})"
        )
    pi_flipped = False
    rs_flipped = False
    for prompt in expected["prompt_outputs"]:
        base_l = prompt["base"]["last_logits"]
        pi_l = prompt["pi_style_lora"]["last_logits"]
        rs_l = prompt["all_projections_rslora"]["last_logits"]
        diff_pi = max(abs(a - b) for a, b in zip(base_l, pi_l))
        diff_rs = max(abs(a - b) for a, b in zip(base_l, rs_l))
        if diff_pi < 1e-2:
            errors.append(f"{prompt['id']}: pi_style_lora barely changes logits ({diff_pi})")
        if diff_rs < 1e-2:
            errors.append(f"{prompt['id']}: all_projections_rslora barely changes logits ({diff_rs})")
        if prompt["base"]["argmax_next_token"] != prompt["pi_style_lora"]["argmax_next_token"]:
            pi_flipped = True
        if prompt["base"]["argmax_next_token"] != prompt["all_projections_rslora"]["argmax_next_token"]:
            rs_flipped = True
    if not pi_flipped:
        errors.append("pi_style_lora must change argmax next token on at least one prompt")
    if not rs_flipped:
        errors.append("all_projections_rslora must change argmax next token on at least one prompt")
    return errors


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.verify is not None:
        errors = verify_reference(args.verify)
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        data = json.loads(args.verify.read_text(encoding="utf-8"))
        print(f"OK: {args.verify} verified (sha256={data['reference_sha256']})")
        return 0

    doc = generate_reference()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"WROTE: {args.output} (sha256={doc['reference_sha256']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
