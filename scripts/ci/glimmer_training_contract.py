"""Tensor-free, closed input and interchange contract for SW-7630."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[2]
DATA = "crates/llm/testdata/glimmer/"
SCHEMA = "glimmer-training-v1"
ADAPTER = "peft/bf16/adapter_model.safetensors"
# Out-of-band disposable proof authority. These are the immutable synthetic
# arithmetic fixtures. No live rollout, external data or user input is granted.
GRANT = {
    "purpose": "sw-7630-local-disposable-numerical-training-only",
    "inputs": {
        "training/supervised_job.json": "848fa4096dc9c9265b40960e5efe22d9f52ec4ee87aedc7c561a1f2873a79495",
        "training/supervised.json": "7ed3fc1c8774b1be32f379db8d47f0a9c0821bae278d28649fff0fa4ede43e0c",
        "training/grpo_job.json": "1ae129184998549561158f15a5773df37e487f7034de44ef965e942ecfb9a7b3",
        "peft/bf16/adapter_config.json": "4f1804c5d3e9dff4742f4a996a53ff740e4d52ede08bdd716e5e45a19bfb357b",
        ADAPTER: "46128ac1725f11313fca3294189117cbb047ebb4e770960e0d748269ded555fb",
    },
}
# (out, in, rank, alpha), from the publisher layout and PEFT 0.22 overrides.
TARGETS = {
    "0.self_attn.q_proj": (4096, 6656, 1, 2),
    "0.self_attn.k_proj": (256, 6656, 1, 2),
    "0.self_attn.gate_proj": (4096, 6656, 2, 2),
    "51.self_attn.v_proj": (256, 6656, 1, 2),
    "51.self_attn.o_proj": (6656, 4096, 1, 2),
    "51.mlp.gate_proj": (19968, 6656, 1, 3),
    "51.mlp.up_proj": (19968, 6656, 1, 2),
    "51.mlp.down_proj": (6656, 19968, 1, 2),
}
LANG = "model.language_model."
PREFIX = "base_model.model." + LANG + "layers."
VOCAB = 202048
GROUP = 4
ROLES = ("bf16", "fp32")
FIELDS = ("gradient", "m", "v", "updated")
OBJECTIVES = ("sft", "grpo")
CONDITIONS = dict(precision=["bfloat16", "float32"], factors="float32", frozen_base="bfloat16",
                  torch="2.11.0+cu130", tf32=False, reduced_bf16=False, deterministic=True,
                  recompute="one-layer", query_tile=128, depth=52, optimizer_step=1,
                  seed=20260902, top_k=64, top_p=0.95, temperature=4.0, prefix_length=159,
                  rewards=[1, 0, 1, 0], synthetic_ratios=[1.5, 0.5, 1., 1.])
# Same two-path error rule as the frozen BF16 forward proof. Applied per
# independent factor, per logit row and per scalar, before seeing native data.
CALIBRATION = dict(max_abs_factor=2, rmse_factor=2, cosine_distance_factor=4,
                   fp32_floor=32 * 2**-23, require_positive_alignment=True,
                   compare_update="updated-minus-initial")
GRPO_FIELDS = ("logprob", "reference", "ratio", "clamped", "surrogate", "kl")


def f32(v):
    return struct.unpack("<f", struct.pack("<f", v))[0]


def read_input(name, root=ROOT):
    data = (root / DATA / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != GRANT["inputs"][name]:
        raise ValueError(f"not the authorized synthetic input: {name}")
    return data


def factors():
    shapes = {}
    for suffix, (out, width, rank, _) in TARGETS.items():
        shapes[PREFIX + suffix + ".lora_A.weight"] = [rank, width]
        shapes[PREFIX + suffix + ".lora_B.weight"] = [out, rank]
    return dict(sorted(shapes.items()))


def initial_values():
    data = read_input(ADAPTER)
    start = 8 + int.from_bytes(data[:8], "little")
    header = json.loads(data[8:start])
    header.pop("__metadata__", None)
    if set(header) != set(factors()):
        raise ValueError("unexpected initial factor set")
    result = {}
    for key, shape in factors().items():
        entry = header[key]
        a, b = entry["data_offsets"]
        if entry["shape"] != shape or entry["dtype"] != "F32" or b-a != math.prod(shape)*4:
            raise ValueError("wrong initial PEFT layout")
        result[key] = data[start+a:start+b]
    return result


def contract():
    sft, grpo, data, peft = [json.loads(read_input(name)) for name in (
        "training/supervised_job.json", "training/grpo_job.json", "training/supervised.json",
        "peft/bf16/adapter_config.json")]
    example, = data["examples"]
    if (any(sft[k] != grpo[k] for k in ("lora", "optimizer", "seed", "base", "template"))
            or sft["seed"] != CONDITIONS["seed"] or not peft["use_rslora"]
            or sft["lora"]["target_modules"] != [LANG + "layers." + key for key in TARGETS]
            or example["loss_mask"] != [0]*155 + [1]*15 or len(example["token_ids"]) != 170
            or sum(map(len, initial_values().values())) != 136704 * 4):
        raise ValueError("wrong training geometry")
    # Both single-step probes start from the same nonzero A and B, with
    # independently zeroed moments. Force the global clipping branch.
    return dict(schema=SCHEMA, grant=GRANT, conditions=CONDITIONS, calibration=CALIBRATION,
                base=sft["base"], template=sft["template"], lora=sft["lora"], shapes=factors(),
                optimizer=dict(sft["optimizer"], max_grad_norm=1e-4),
                grpo=dict(grpo["grpo"], group_size=GROUP),
                token_ids=example["token_ids"], loss_mask=example["loss_mask"])


def layout():
    """Flat little-endian f32, absolute element offsets. No implied padding."""
    shapes = {"sft.logits": [15, VOCAB], "grpo.logits": [1, VOCAB], "grpo.base": [1, VOCAB]}
    for name in GRPO_FIELDS:
        shapes["grpo." + name] = [GROUP]
    for case in OBJECTIVES:
        for key in ("loss", "norm", "clip_scale"):
            shapes[case + "." + key] = [1]
        for field in FIELDS:
            for key, shape in factors().items():
                shapes[f"{case}.{field}.{key}"] = shape
    offset = 0
    result = {}
    for key, shape in shapes.items():
        result[key] = dict(offset=offset, shape=shape)
        offset += math.prod(shape)
    return result


def support(logits):
    """Temperature, stable top-k then f32 nucleus with f64 weights and ascending-ID ties."""
    import heapq
    if len(logits) != VOCAB or not all(map(math.isfinite, logits)):
        raise ValueError("bad logit row")
    ranked = heapq.nlargest(CONDITIONS["top_k"], range(VOCAB), key=lambda i: (logits[i], -i))
    peak = logits[ranked[0]]
    weights = [math.exp((logits[i] - peak) / CONDITIONS["temperature"]) for i in ranked]
    # Match sequential f64 accumulation even on Python versions with
    # compensated sum(). The nucleus and final normalizer use different orders.
    total = 0.
    for weight in weights:
        total += weight
    threshold = f32(CONDITIONS["top_p"]) * total
    kept = {}
    total = 0.
    for i, w in zip(ranked, weights, strict=True):
        kept[i] = w
        total += w
        if total >= threshold:
            break
    mass = 0.
    for i in sorted(kept):
        mass += kept[i]
    return {i: (logits[i]-peak) / CONDITIONS["temperature"] - math.log(mass) for i in sorted(kept)}


def actions(policies):
    """Teacher-forced off-policy arithmetic cases, never a live GRPO grant.

    Deterministic draws without replacement from the common interior. Cap
    selected probability to leave positive mass for all other behavior IDs.
    """
    seed = CONDITIONS["seed"]
    common = set.intersection(*(set(p) for p in policies))
    interior = [i for i in common if max(p[i] for p in policies) < math.log(0.125)]
    interior.sort(key=lambda i: (-min(p[i] for p in policies), i))
    pool = interior[:16]
    if len(pool) < GROUP:
        raise ValueError("insufficient common positive sampled support")
    ids = sorted(pool, key=lambda i: hashlib.sha256(f"{seed}/{i}".encode()).digest())[:GROUP]
    old = [f32(policies[0][i] - math.log(r))
           for i, r in zip(ids, CONDITIONS["synthetic_ratios"], strict=True)]
    return dict(sampled_ids=ids, behavior_logprobs=old, action_mask=[1]*GROUP)
