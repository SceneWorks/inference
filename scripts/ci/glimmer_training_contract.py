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


# ---------------------------------------------------------------------------
# SW-7705: Independent two-update training audit contract (Glimmer & Qwen4).
# Tensor-free (pure Python + NumPy/safetensors). Uses neither trainer moments
# nor the shared support plan as expected values.
# ---------------------------------------------------------------------------

AUDIT_SCHEMA = "sw-7705-two-update-audit-v1"
GRPO_LOG_RATIO_CLAMP = 20.0
FORBIDDEN_PROVENANCE_SOURCES = frozenset({
    "trainer_moments",
    "shared_support_plan",
    "trainer_state",
    "native_support_plan",
})
ALLOWED_AUDIT_FAMILIES = frozenset({"glimmer", "qwen4"})
AUDIT_MAX_SCALAR_ABS_TOL = 1e-5
AUDIT_MAX_TENSOR_ABS_TOL = 1e-5
AUDIT_MAX_CENTRAL_DIFF_ABS_TOL = 5e-5
AUDIT_MAX_CENTRAL_DIFF_REL_TOL = 5e-3


def splitmix64_at(seed: int, draw_index: int) -> int:
    """Pure-Python splitmix64-v1 draw matching core-llm TrainingRngCursor."""
    mask64 = (1 << 64) - 1
    z = (seed + draw_index * 0x9E3779B97F4A7C15 + 0x9E3779B97F4A7C15) & mask64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
    return (z ^ (z >> 31)) & mask64


class SplitMix64Cursor:
    """Deterministic resumable RNG cursor (splitmix64-v1)."""

    def __init__(self, seed: int, step_cursor: int = 0, draw_counter: int = 0):
        self.seed = int(seed)
        self.step_cursor = int(step_cursor)
        self.draw_counter = int(draw_counter)

    def next_u64(self) -> int:
        idx = self.draw_counter
        self.draw_counter = (self.draw_counter + 1) & ((1 << 64) - 1)
        return splitmix64_at(self.seed, idx)

    def next_usize_bound(self, upper: int) -> int:
        if upper <= 0:
            return 0
        if upper == 1:
            self.next_u64()
            return 0
        u64_max = (1 << 64) - 1
        zone = u64_max - (u64_max % upper)
        while True:
            v = self.next_u64()
            if v < zone:
                return v % upper

    def select_indices(self, dataset_len: int, count: int) -> list[int]:
        if dataset_len <= 0 or count <= 0:
            return []
        return [self.next_usize_bound(dataset_len) for _ in range(count)]

    def set_step_cursor(self, step: int) -> None:
        self.step_cursor = int(step)


def effective_lora_scale(rank: int, alpha: float, use_rslora: bool) -> float:
    if rank <= 0 or not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError(f"invalid LoRA rank={rank} or alpha={alpha}")
    return float(alpha) / math.sqrt(rank) if use_rslora else float(alpha) / float(rank)


def independent_filtered_support(
    logits: list[float] | tuple[float, ...],
    temperature: float,
    top_k: int,
    top_p: float,
) -> tuple[list[int], dict[int, float]]:
    """Independent f64 temperature + top-k + top-p nucleus support.

    Never delegates to any trainer or shared support plan.
    Returns (sorted_kept_ids, {token_id: log_prob}).
    """
    vocab = len(logits)
    if vocab == 0:
        raise ValueError("empty logits row")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"invalid temperature: {temperature}")
    if not math.isfinite(top_p) or top_p <= 0.0 or top_p > 1.0:
        raise ValueError(f"invalid top_p: {top_p}")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError(f"invalid top_k: {top_k}")
    vals = [float(x) for x in logits]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("non-finite logit in row")

    temp_f64 = float(f32(temperature))
    peak = max(vals)
    ranked = sorted(range(vocab), key=lambda i: (-vals[i], i))
    if 0 < top_k < vocab:
        ranked = ranked[:top_k]
    weights = [(i, math.exp((vals[i] - peak) / temp_f64)) for i in ranked]
    if top_p < 1.0:
        total = 0.0
        for _, w in weights:
            total += w
        threshold = float(f32(top_p)) * total
        kept = []
        cum = 0.0
        for item in weights:
            kept.append(item)
            cum += item[1]
            if cum >= threshold:
                break
        weights = kept

    weights = [(i, w) for i, w in weights if w > 0.0 and math.isfinite(w)]
    if not weights:
        raise ValueError("filtered support collapsed to empty set")
    weights.sort(key=lambda item: item[0])
    sum_w = 0.0
    for _, w in weights:
        sum_w += w
    if not (sum_w > 0.0 and math.isfinite(sum_w)):
        raise ValueError(f"invalid filtered normalizer: {sum_w}")
    log_z = math.log(sum_w)
    kept_ids = [i for i, _ in weights]
    logprobs = {}
    for i, _ in weights:
        lp = min(0.0, (vals[i] - peak) / temp_f64 - log_z)
        logprobs[i] = 0.0 if lp == 0.0 else lp
    return kept_ids, logprobs


def independent_group_advantages(rewards: list[float], reward_std_eps: float) -> dict:
    """Independent rescaled population advantage normalization with flat-group detection."""
    if len(rewards) < 2:
        raise ValueError(f"GRPO requires at least 2 rewards, got {len(rewards)}")
    if not math.isfinite(reward_std_eps) or reward_std_eps <= 0.0:
        raise ValueError(f"invalid reward_std_eps: {reward_std_eps}")
    rvals = [float(r) for r in rewards]
    if not all(math.isfinite(r) for r in rvals):
        raise ValueError("non-finite reward")
    scale = max(abs(r) for r in rvals)
    if scale == 0.0:
        return dict(eligible=False, mean_reward=0.0, std_reward=0.0, advantages=[0.0] * len(rvals))
    n = float(len(rvals))
    scaled = [r / scale for r in rvals]
    scaled_mean = sum(scaled) / n
    mean_reward = scaled_mean * scale
    scaled_var = sum((s - scaled_mean) ** 2 for s in scaled) / n
    scaled_std = math.sqrt(scaled_var)
    std_reward = scaled_std * scale
    if std_reward <= reward_std_eps:
        return dict(eligible=False, mean_reward=mean_reward, std_reward=0.0, advantages=[0.0] * len(rvals))
    advantages = [(s - scaled_mean) / scaled_std for s in scaled]
    return dict(eligible=True, mean_reward=mean_reward, std_reward=std_reward, advantages=advantages)


def independent_supervised_ce_terms(
    logits_rows: list[list[float]],
    target_ids: list[int],
    loss_mask: list[float],
) -> dict:
    """Independent per-token log_softmax + masked CE loss supporting interior mask gaps."""
    if len(logits_rows) != len(target_ids) or len(target_ids) != len(loss_mask):
        raise ValueError("supervised logits/target_ids/loss_mask length mismatch")
    per_token_logprob = []
    per_token_nll = []
    weighted_sum = 0.0
    mask_sum = 0.0
    active_tokens = 0
    for row, tid, m in zip(logits_rows, target_ids, loss_mask, strict=True):
        vals = [float(x) for x in row]
        if not all(math.isfinite(x) for x in vals):
            raise ValueError("non-finite supervised logit")
        if tid < 0 or tid >= len(vals):
            raise ValueError(f"target_id {tid} out of range for vocab {len(vals)}")
        peak = max(vals)
        log_z = peak + math.log(sum(math.exp(x - peak) for x in vals))
        lp = vals[tid] - log_z
        nll = -lp
        per_token_logprob.append(lp)
        per_token_nll.append(nll)
        mf = float(m)
        if mf > 0.0:
            active_tokens += 1
            mask_sum += mf
            weighted_sum += nll * mf
    if mask_sum <= 0.0:
        raise ValueError("supervised example has zero active mask weight")
    return dict(
        per_token_logprob=per_token_logprob,
        per_token_nll=per_token_nll,
        active_tokens=active_tokens,
        mask_sum=mask_sum,
        loss=weighted_sum / mask_sum,
    )


def independent_grpo_token_terms(
    cur_logits_row: list[float],
    ref_logits_row: list[float] | None,
    sampled_id: int,
    behavior_logprob: float,
    advantage: float,
    clip_eps_low: float,
    clip_eps_high: float,
    kl_beta: float,
    temperature: float,
    top_k: int,
    top_p: float,
) -> dict:
    """Independent per-token GRPO terms over independently filtered top-k/top-p support."""
    cur_ids, cur_lps = independent_filtered_support(cur_logits_row, temperature, top_k, top_p)
    if sampled_id not in cur_lps:
        raise ValueError(f"sampled_id {sampled_id} outside current filtered support")
    cur_lp = cur_lps[sampled_id]
    old_lp = float(behavior_logprob)
    if not math.isfinite(old_lp) or old_lp > 0.0:
        raise ValueError(f"invalid behavior_logprob: {old_lp}")

    log_ratio = max(-GRPO_LOG_RATIO_CLAMP, min(GRPO_LOG_RATIO_CLAMP, cur_lp - old_lp))
    ratio = math.exp(log_ratio)
    lo = 1.0 - float(clip_eps_low)
    hi = 1.0 + float(clip_eps_high)
    clipped_ratio = max(lo, min(hi, ratio))
    surrogate = min(advantage * ratio, advantage * clipped_ratio)
    was_clipped = (advantage > 0.0 and ratio > hi) or (advantage < 0.0 and ratio < lo)

    ref_lp = None
    kl = 0.0
    ref_ids = None
    common_size = len(cur_ids)
    cutoff_crossed = False
    sym_diff = 0
    if ref_logits_row is not None:
        ref_ids, ref_lps = independent_filtered_support(ref_logits_row, temperature, top_k, top_p)
        if sampled_id not in ref_lps:
            raise ValueError(f"sampled_id {sampled_id} outside reference filtered support")
        ref_lp = ref_lps[sampled_id]
        delta = max(-GRPO_LOG_RATIO_CLAMP, min(GRPO_LOG_RATIO_CLAMP, ref_lp - cur_lp))
        kl = math.expm1(delta) - delta
        cur_set, ref_set = set(cur_ids), set(ref_ids)
        common_size = len(cur_set & ref_set)
        sym_diff = len(cur_set ^ ref_set)
        cutoff_crossed = cur_set != ref_set
    elif kl_beta > 0.0:
        raise ValueError("reference logits required when kl_beta > 0")

    return dict(
        cur_logprob=cur_lp,
        ref_logprob=ref_lp,
        behavior_logprob=old_lp,
        ratio=ratio,
        clipped_ratio=clipped_ratio,
        surrogate=surrogate,
        policy_loss=-surrogate,
        was_clipped=was_clipped,
        kl=kl,
        support_ids=cur_ids,
        ref_support_ids=ref_ids,
        common_support_size=common_size,
        cutoff_crossed=cutoff_crossed,
        support_symmetric_diff_count=sym_diff,
    )


def independent_adamw_step(
    params: dict,
    grads: dict,
    m_prev: dict,
    v_prev: dict,
    step: int,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    max_grad_norm: float,
) -> dict:
    """Independent FP32 decoupled AdamW + global L2 norm clipping (NumPy arrays)."""
    import numpy as np

    if step < 1:
        raise ValueError(f"AdamW step must be >= 1, got {step}")
    keys = sorted(params.keys())
    if set(grads.keys()) != set(keys) or set(m_prev.keys()) != set(keys) or set(v_prev.keys()) != set(keys):
        raise ValueError("AdamW parameter/gradient/moment key set mismatch")

    total_sq = 0.0
    for key in keys:
        g = np.asarray(grads[key], dtype=np.float32)
        p = np.asarray(params[key], dtype=np.float32)
        if g.shape != p.shape:
            raise ValueError(f"shape mismatch for {key}: grad={g.shape} param={p.shape}")
        if not np.all(np.isfinite(g)):
            raise ValueError(f"non-finite gradient for {key}")
        total_sq += float(np.sum(g.astype(np.float64) ** 2))
    grad_norm = math.sqrt(total_sq)
    if not math.isfinite(grad_norm):
        raise ValueError(f"non-finite global grad norm: {grad_norm}")
    clip_scale = (max_grad_norm / grad_norm) if (grad_norm > max_grad_norm and grad_norm > 0.0) else 1.0
    clipped_grad_norm = grad_norm * clip_scale

    bc1 = 1.0 - (beta1 ** step)
    bc2 = 1.0 - (beta2 ** step)
    decay_factor = 1.0 - lr * weight_decay

    next_m, next_v, next_master = {}, {}, {}
    for key in keys:
        p = np.asarray(params[key], dtype=np.float32)
        g = np.asarray(grads[key], dtype=np.float32)
        mp = np.asarray(m_prev[key], dtype=np.float32)
        vp = np.asarray(v_prev[key], dtype=np.float32)
        g_clip = (g * np.float32(clip_scale)) if clip_scale < 1.0 else g
        m_new = (mp * np.float32(beta1) + g_clip * np.float32(1.0 - beta1)).astype(np.float32)
        v_new = (vp * np.float32(beta2) + (g_clip * g_clip) * np.float32(1.0 - beta2)).astype(np.float32)
        m_hat = (m_new / np.float32(bc1)).astype(np.float32)
        v_hat = (v_new / np.float32(bc2)).astype(np.float32)
        update = (m_hat / (np.sqrt(v_hat) + np.float32(eps)) * np.float32(lr)).astype(np.float32)
        p_new = (p * np.float32(decay_factor) - update).astype(np.float32)
        if not (np.all(np.isfinite(m_new)) and np.all(np.isfinite(v_new)) and np.all(np.isfinite(p_new))):
            raise ValueError(f"non-finite AdamW output for {key}")
        if float(np.min(v_new)) < 0.0:
            raise ValueError(f"negative second moment for {key}")
        next_m[key] = m_new
        next_v[key] = v_new
        next_master[key] = p_new

    return dict(
        grad_norm=grad_norm,
        clip_scale=clip_scale,
        clipped_grad_norm=clipped_grad_norm,
        m=next_m,
        v=next_v,
        master=next_master,
    )


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require_close(actual: float, expected: float, tol: float, label: str) -> None:
    if not (math.isfinite(actual) and math.isfinite(expected)):
        raise ValueError(f"{label}: non-finite value ({actual} vs {expected})")
    if abs(actual - expected) > tol:
        raise ValueError(f"{label}: mismatch {actual} vs {expected} (|diff|={abs(actual - expected)} > {tol})")


def _require_tensor_close(actual, expected, tol: float, label: str) -> None:
    import numpy as np

    a = np.asarray(actual, dtype=np.float32)
    b = np.asarray(expected, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"{label}: shape mismatch {a.shape} vs {b.shape}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError(f"{label}: non-finite tensor elements")
    diff = float(np.max(np.abs(a - b))) if a.size else 0.0
    if diff > tol:
        raise ValueError(f"{label}: max abs diff {diff} > {tol}")


def load_safetensors_f32(path: Path) -> dict:
    """Load all tensors from a safetensors file as finite float32 NumPy arrays."""
    import numpy as np
    from safetensors.numpy import load_file

    tensors = load_file(str(path))
    result = {}
    for key, arr in tensors.items():
        if arr.dtype != np.float32:
            raise ValueError(f"{path.name}:{key}: expected float32, got {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{path.name}:{key}: non-finite values")
        result[key] = arr
    return result


def verify_audit_fixture(fixture_dir: Path, root: Path = ROOT) -> dict:
    """Fail-closed verifier for SW-7705 independent two-update audit fixtures.

    Refuses any silent substitution: hash mismatch, missing/extra targets,
    wrong effective LoRA overrides/scaling, trainer-derived moments or shared
    support plan, missing coverage branches, or central-difference disagreement.
    """
    import numpy as np

    manifest_path = fixture_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != AUDIT_SCHEMA:
        raise ValueError(f"unexpected audit schema: {manifest.get('schema')}")
    family = manifest.get("family")
    if family not in ALLOWED_AUDIT_FAMILIES:
        raise ValueError(f"unsupported audit family: {family}")

    # 1. Refuse trainer moments or shared support plan provenance.
    prov = manifest.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError("missing provenance block")
    for field in ("autograd_source", "adamw_source", "support_source"):
        val = prov.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"missing provenance.{field}")
        if val in FORBIDDEN_PROVENANCE_SOURCES or "trainer" in val.lower() or "shared_support" in val.lower():
            raise ValueError(f"refused non-independent provenance.{field}={val}")
    if prov.get("uses_trainer_moments") is not False or prov.get("uses_shared_support_plan") is not False:
        raise ValueError("refused fixture that uses trainer moments or shared support plan")

    # 2. Verify pinned reference dependencies & publisher metadata.
    deps = manifest.get("dependencies")
    pub = manifest.get("publisher")
    if not isinstance(deps, dict) or not {"torch", "safetensors", "numpy"} <= set(deps):
        raise ValueError("missing pinned reference dependencies")
    if family == "qwen4" and not {"transformers", "peft", "transformers_commit"} <= set(deps):
        raise ValueError("Qwen4 fixture missing pinned transformers/peft dependencies")
    if not isinstance(pub, dict) or not {"repo_id", "revision"} <= set(pub):
        raise ValueError("missing pinned publisher repo_id/revision")

    # 3. Verify all pinned file SHA-256 digests (base model, initial adapter, expected tensors).
    pinned_files = manifest.get("pinned_files")
    if not isinstance(pinned_files, dict) or not pinned_files:
        raise ValueError("missing pinned_files digest map")
    for rel_path, expected_hash in pinned_files.items():
        full_path = root / rel_path
        if not full_path.is_file():
            raise ValueError(f"missing pinned file: {rel_path}")
        actual_hash = _sha256_file(full_path)
        if actual_hash != expected_hash:
            raise ValueError(f"pinned file hash mismatch for {rel_path}: {actual_hash} != {expected_hash}")

    # 4. Verify initial PEFT adapter config & effective LoRA settings for EVERY requested target.
    lora_cfg = manifest["lora"]
    adapter_dir = fixture_dir / "initial_adapter"
    adapter_cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    init_weights = load_safetensors_f32(adapter_dir / "adapter_model.safetensors")

    targets = lora_cfg["effective_targets"]
    if not targets:
        raise ValueError("empty effective_targets")
    expected_keys = set()
    saw_rank_override = False
    saw_alpha_override = False
    saw_routed_expert = False
    for t in targets:
        rank = int(t["rank"])
        alpha = float(t["alpha"])
        use_rslora = bool(t["use_rslora"])
        scale = effective_lora_scale(rank, alpha, use_rslora)
        _require_close(float(t["scale"]), scale, 1e-12, f"target {t['target']} scale")
        if rank != int(lora_cfg["rank"]):
            saw_rank_override = True
        if alpha != float(lora_cfg["alpha"]):
            saw_alpha_override = True
        if t.get("kind") == "routed_expert_parameter":
            saw_routed_expert = True
        ka, kb = t["lora_a_key"], t["lora_b_key"]
        expected_keys.add(ka)
        expected_keys.add(kb)
        if ka not in init_weights or kb not in init_weights:
            raise ValueError(f"missing initial adapter factor for {t['target']}")
        if list(init_weights[ka].shape) != list(t["lora_a_shape"]):
            raise ValueError(f"initial lora_A shape mismatch for {ka}")
        if list(init_weights[kb].shape) != list(t["lora_b_shape"]):
            raise ValueError(f"initial lora_B shape mismatch for {kb}")

    if set(init_weights.keys()) != expected_keys:
        raise ValueError(f"initial adapter keys mismatch: {sorted(set(init_weights.keys()) ^ expected_keys)}")
    if not saw_rank_override:
        raise ValueError("fixture must exercise rank_pattern override")
    if not saw_alpha_override:
        raise ValueError("fixture must exercise alpha_pattern override")
    if family == "qwen4" and not saw_routed_expert:
        raise ValueError("Qwen4 fixture must cover routed expert target_parameters")
    if bool(adapter_cfg.get("use_rslora")) != bool(lora_cfg["use_rslora"]):
        raise ValueError("adapter_config.json use_rslora mismatch")
    if not lora_cfg["use_rslora"]:
        raise ValueError("fixture must cover RS-LoRA (use_rslora=True)")

    # 5. Independently verify SFT two-update expectations.
    sft = manifest["supervised"]
    sft_tensors = load_safetensors_f32(fixture_dir / "expected_sft.safetensors")
    sft_opt = sft["optimizer"]
    if int(sft_opt["grad_accum_steps"]) < 2:
        raise ValueError("SFT must cover gradient accumulation (grad_accum_steps >= 2)")
    if float(sft_opt["weight_decay"]) <= 0.0:
        raise ValueError("SFT must cover nonzero weight_decay")

    examples = sft["examples"]
    lengths = {len(ex["token_ids"]) for ex in examples}
    if len(lengths) < 2:
        raise ValueError("SFT must cover unequal sequence lengths")
    saw_sft_gap = False
    for ex in examples:
        mask = ex["loss_mask"]
        ones = [i for i, m in enumerate(mask) if m > 0]
        if ones and any(mask[i] == 0 for i in range(ones[0], ones[-1] + 1)):
            saw_sft_gap = True
    if not saw_sft_gap:
        raise ValueError("SFT must cover interior mask gaps")

    rng = SplitMix64Cursor(int(sft["seed"]))
    cur_params = {k: v.copy() for k, v in init_weights.items()}
    cur_m = {k: np.zeros_like(v) for k, v in init_weights.items()}
    cur_v = {k: np.zeros_like(v) for k, v in init_weights.items()}
    total_sft_tokens = 0
    saw_sft_clip = False

    if len(sft["updates"]) != 2:
        raise ValueError(f"SFT must have exactly 2 updates, got {len(sft['updates'])}")
    for u_idx, upd in enumerate(sft["updates"], start=1):
        accum = int(sft_opt["grad_accum_steps"])
        selected = rng.select_indices(len(examples), accum)
        if upd["selected_example_indices"] != selected:
            raise ValueError(f"SFT update {u_idx} selected_example_indices mismatch")
        if len(upd["microbatches"]) != accum:
            raise ValueError(f"SFT update {u_idx} microbatch count mismatch")
        loss_acc = 0.0
        step_tokens = 0
        for mb_idx, (ex_idx, mb) in enumerate(zip(selected, upd["microbatches"], strict=True)):
            ex = examples[ex_idx]
            logits = sft_tensors[f"u{u_idx}.mb{mb_idx}.logits"]
            target_ids = ex["token_ids"][1:]
            shifted_mask = ex["loss_mask"][1:]
            terms = independent_supervised_ce_terms(logits.tolist(), target_ids, shifted_mask)
            _require_close(mb["loss"], terms["loss"], AUDIT_MAX_SCALAR_ABS_TOL, f"sft u{u_idx} mb{mb_idx} loss")
            if mb["active_tokens"] != terms["active_tokens"]:
                raise ValueError(f"sft u{u_idx} mb{mb_idx} active_tokens mismatch")
            for t_idx, (a, b) in enumerate(zip(mb["per_token_nll"], terms["per_token_nll"], strict=True)):
                _require_close(a, b, AUDIT_MAX_SCALAR_ABS_TOL, f"sft u{u_idx} mb{mb_idx} nll[{t_idx}]")
            loss_acc += terms["loss"] / accum
            step_tokens += terms["active_tokens"]
        _require_close(upd["loss"], loss_acc, AUDIT_MAX_SCALAR_ABS_TOL, f"sft u{u_idx} avg loss")
        total_sft_tokens += step_tokens
        rng.set_step_cursor(u_idx)

        grads = {k: sft_tensors[f"u{u_idx}.grad.{k}"] for k in sorted(expected_keys)}
        step_out = independent_adamw_step(
            cur_params, grads, cur_m, cur_v, u_idx,
            float(sft_opt["lr"]), float(sft_opt["beta1"]), float(sft_opt["beta2"]),
            float(sft_opt["eps"]), float(sft_opt["weight_decay"]), float(sft_opt["max_grad_norm"]),
        )
        _require_close(upd["grad_norm"], step_out["grad_norm"], AUDIT_MAX_SCALAR_ABS_TOL, f"sft u{u_idx} grad_norm")
        _require_close(upd["clip_scale"], step_out["clip_scale"], AUDIT_MAX_SCALAR_ABS_TOL, f"sft u{u_idx} clip_scale")
        _require_close(upd["clipped_grad_norm"], step_out["clipped_grad_norm"], AUDIT_MAX_SCALAR_ABS_TOL, f"sft u{u_idx} clipped_grad_norm")
        if step_out["clip_scale"] < 1.0:
            saw_sft_clip = True
        for k in sorted(expected_keys):
            _require_tensor_close(sft_tensors[f"u{u_idx}.m.{k}"], step_out["m"][k], AUDIT_MAX_TENSOR_ABS_TOL, f"sft u{u_idx} m.{k}")
            _require_tensor_close(sft_tensors[f"u{u_idx}.v.{k}"], step_out["v"][k], AUDIT_MAX_TENSOR_ABS_TOL, f"sft u{u_idx} v.{k}")
            _require_tensor_close(sft_tensors[f"u{u_idx}.master.{k}"], step_out["master"][k], AUDIT_MAX_TENSOR_ABS_TOL, f"sft u{u_idx} master.{k}")
        counters = upd["counters"]
        if (counters["step"] != u_idx or counters["optimizer_step"] != u_idx
                or counters["tokens_processed"] != total_sft_tokens
                or counters["rng_draw_counter"] != rng.draw_counter
                or counters["rng_step_cursor"] != rng.step_cursor):
            raise ValueError(f"sft u{u_idx} counters mismatch: {counters}")
        cur_params, cur_m, cur_v = step_out["master"], step_out["m"], step_out["v"]

    if not saw_sft_clip:
        raise ValueError("SFT must cover gradient norm clipping (clip_scale < 1.0)")

    # 6. Independently verify GRPO two-update expectations (including flat group).
    grpo = manifest["grpo"]
    grpo_tensors = load_safetensors_f32(fixture_dir / "expected_grpo.safetensors")
    grpo_opt = grpo["optimizer"]
    grpo_cfg = grpo["config"]
    if float(grpo_opt["weight_decay"]) <= 0.0:
        raise ValueError("GRPO must cover nonzero weight_decay")
    if float(grpo_cfg["kl_beta"]) <= 0.0:
        raise ValueError("GRPO must cover nonzero kl_beta")

    cur_params = {k: v.copy() for k, v in init_weights.items()}
    cur_m = {k: np.zeros_like(v) for k, v in init_weights.items()}
    cur_v = {k: np.zeros_like(v) for k, v in init_weights.items()}
    opt_step = 0
    accepted_groups = 0
    flat_groups = 0
    total_grpo_tokens = 0
    saw_pos_adv = False
    saw_neg_adv = False
    saw_upper_clip = False
    saw_lower_clip = False
    saw_pos_unclipped = False
    saw_neg_unclipped = False
    saw_nonzero_kl = False
    saw_cutoff_crossing = False
    saw_nonuniform_rewards = False
    saw_multi_token = False
    saw_unequal_grpo_lengths = False
    saw_grpo_gap = False
    saw_grpo_clip = False

    for g_idx, grp in enumerate(grpo["groups"]):
        rewards = [float(ep["reward"]) for ep in grp["episodes"]]
        adv_info = independent_group_advantages(rewards, float(grpo_cfg["reward_std_eps"]))
        if grp["skipped_flat_reward"] != (not adv_info["eligible"]):
            raise ValueError(f"grpo group {g_idx} flat_reward eligibility mismatch")
        if not adv_info["eligible"]:
            flat_groups += 1
            counters = grp["counters"]
            if (counters["optimizer_step"] != opt_step
                    or counters["accepted_groups"] != accepted_groups
                    or counters["flat_reward_groups"] != flat_groups
                    or counters["tokens_processed"] != total_grpo_tokens):
                raise ValueError(f"grpo flat group {g_idx} counters mismatch: {counters}")
            # Flat group must not mutate moments or master weights.
            for k in sorted(expected_keys):
                if f"g{g_idx}.master.{k}" in grpo_tensors:
                    _require_tensor_close(grpo_tensors[f"g{g_idx}.master.{k}"], cur_params[k], 0.0, f"grpo flat g{g_idx} master.{k}")
                if f"g{g_idx}.m.{k}" in grpo_tensors:
                    _require_tensor_close(grpo_tensors[f"g{g_idx}.m.{k}"], cur_m[k], 0.0, f"grpo flat g{g_idx} m.{k}")
                if f"g{g_idx}.v.{k}" in grpo_tensors:
                    _require_tensor_close(grpo_tensors[f"g{g_idx}.v.{k}"], cur_v[k], 0.0, f"grpo flat g{g_idx} v.{k}")
            continue

        distinct_rewards = sorted(set(rewards))
        if len(distinct_rewards) >= 3:
            saw_nonuniform_rewards = True
        ep_lengths = {len(ep["prompt_token_ids"]) + len(ep["sampled_token_ids"]) for ep in grp["episodes"]}
        if len(ep_lengths) >= 2:
            saw_unequal_grpo_lengths = True

        opt_step += 1
        accepted_groups += 1
        for a, b in zip(grp["advantages"], adv_info["advantages"], strict=True):
            _require_close(a, b, AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} advantage")

        denom = 0
        for ep in grp["episodes"]:
            plen = len(ep["prompt_token_ids"])
            sampled_mask = ep["action_mask"][plen:]
            if len(ep["sampled_token_ids"]) >= 2:
                saw_multi_token = True
            ones = [i for i, m in enumerate(sampled_mask) if m > 0]
            if ones and any(sampled_mask[i] == 0 for i in range(ones[0], ones[-1] + 1)):
                saw_grpo_gap = True
            denom += sum(1 for m in sampled_mask if m > 0)
        if denom <= 0:
            raise ValueError(f"grpo g{g_idx} has zero active action tokens")

        policy_loss_sum = 0.0
        kl_sum = 0.0
        clipped_count = 0
        for ep_idx, (ep, adv) in enumerate(zip(grp["episodes"], adv_info["advantages"], strict=True)):
            if adv > 0.0:
                saw_pos_adv = True
            elif adv < 0.0:
                saw_neg_adv = True
            cur_logits = grpo_tensors[f"g{g_idx}.ep{ep_idx}.logits"]
            ref_logits = grpo_tensors[f"g{g_idx}.ep{ep_idx}.base_logits"]
            plen = len(ep["prompt_token_ids"])
            sampled_ids = ep["sampled_token_ids"]
            behavior_lps = ep["behavior_logprobs"]
            sampled_mask = ep["action_mask"][plen:]
            sup = ep["sampling_support"]
            expected_terms = ep["per_token_terms"]
            if len(expected_terms) != len(sampled_ids):
                raise ValueError(f"grpo g{g_idx} ep{ep_idx} per_token_terms length mismatch")
            for t_idx, (sid, old_lp, m_val, rec) in enumerate(
                zip(sampled_ids, behavior_lps, sampled_mask, expected_terms, strict=True)
            ):
                terms = independent_grpo_token_terms(
                    cur_logits[t_idx].tolist(),
                    ref_logits[t_idx].tolist(),
                    int(sid),
                    float(old_lp),
                    float(adv),
                    float(grpo_cfg["clip_eps_low"]),
                    float(grpo_cfg["clip_eps_high"]),
                    float(grpo_cfg["kl_beta"]),
                    float(sup["temperature"]),
                    int(sup["top_k"]),
                    float(sup["top_p"]),
                )
                for field in ("cur_logprob", "ref_logprob", "ratio", "clipped_ratio", "surrogate", "kl"):
                    _require_close(float(rec[field]), float(terms[field]), AUDIT_MAX_SCALAR_ABS_TOL,
                                   f"grpo g{g_idx} ep{ep_idx} t{t_idx} {field}")
                if bool(rec["was_clipped"]) != bool(terms["was_clipped"]):
                    raise ValueError(f"grpo g{g_idx} ep{ep_idx} t{t_idx} was_clipped mismatch")
                if int(m_val) > 0:
                    policy_loss_sum += terms["policy_loss"]
                    kl_sum += terms["kl"]
                    if terms["was_clipped"]:
                        clipped_count += 1
                        if adv > 0.0:
                            saw_upper_clip = True
                        elif adv < 0.0:
                            saw_lower_clip = True
                    else:
                        if adv > 0.0:
                            saw_pos_unclipped = True
                        elif adv < 0.0:
                            saw_neg_unclipped = True
                    if terms["kl"] > 1e-8 and terms["common_support_size"] >= 2:
                        saw_nonzero_kl = True
                    if terms["cutoff_crossed"]:
                        saw_cutoff_crossing = True

        policy_loss = policy_loss_sum / float(denom)
        mean_kl = kl_sum / float(denom)
        total_loss = policy_loss + float(grpo_cfg["kl_beta"]) * mean_kl
        clipped_frac = clipped_count / float(denom)
        _require_close(float(grp["policy_loss"]), policy_loss, AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} policy_loss")
        _require_close(float(grp["mean_kl"]), mean_kl, AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} mean_kl")
        _require_close(float(grp["total_loss"]), total_loss, AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} total_loss")
        _require_close(float(grp["clipped_fraction"]), clipped_frac, AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} clipped_fraction")

        total_grpo_tokens += denom
        grads = {k: grpo_tensors[f"g{g_idx}.grad.{k}"] for k in sorted(expected_keys)}
        step_out = independent_adamw_step(
            cur_params, grads, cur_m, cur_v, opt_step,
            float(grpo_opt["lr"]), float(grpo_opt["beta1"]), float(grpo_opt["beta2"]),
            float(grpo_opt["eps"]), float(grpo_opt["weight_decay"]), float(grpo_opt["max_grad_norm"]),
        )
        _require_close(float(grp["grad_norm"]), step_out["grad_norm"], AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} grad_norm")
        _require_close(float(grp["clip_scale"]), step_out["clip_scale"], AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} clip_scale")
        _require_close(float(grp["clipped_grad_norm"]), step_out["clipped_grad_norm"], AUDIT_MAX_SCALAR_ABS_TOL, f"grpo g{g_idx} clipped_grad_norm")
        if step_out["clip_scale"] < 1.0:
            saw_grpo_clip = True
        for k in sorted(expected_keys):
            _require_tensor_close(grpo_tensors[f"g{g_idx}.m.{k}"], step_out["m"][k], AUDIT_MAX_TENSOR_ABS_TOL, f"grpo g{g_idx} m.{k}")
            _require_tensor_close(grpo_tensors[f"g{g_idx}.v.{k}"], step_out["v"][k], AUDIT_MAX_TENSOR_ABS_TOL, f"grpo g{g_idx} v.{k}")
            _require_tensor_close(grpo_tensors[f"g{g_idx}.master.{k}"], step_out["master"][k], AUDIT_MAX_TENSOR_ABS_TOL, f"grpo g{g_idx} master.{k}")
        counters = grp["counters"]
        if (counters["step"] != opt_step or counters["optimizer_step"] != opt_step
                or counters["accepted_groups"] != accepted_groups
                or counters["flat_reward_groups"] != flat_groups
                or counters["tokens_processed"] != total_grpo_tokens):
            raise ValueError(f"grpo g{g_idx} counters mismatch: {counters}")
        cur_params, cur_m, cur_v = step_out["master"], step_out["m"], step_out["v"]

    if opt_step != 2:
        raise ValueError(f"GRPO must reach exactly 2 optimizer updates, got {opt_step}")
    if flat_groups < 1:
        raise ValueError("GRPO must cover at least one flat reward group")
    for name, flag in (
        ("nonuniform rewards", saw_nonuniform_rewards),
        ("multi-token action masks", saw_multi_token),
        ("unequal GRPO lengths", saw_unequal_grpo_lengths),
        ("interior GRPO mask gaps", saw_grpo_gap),
        ("GRPO gradient clipping", saw_grpo_clip),
        ("positive advantage", saw_pos_adv),
        ("negative advantage", saw_neg_adv),
        ("upper clip branch", saw_upper_clip),
        ("lower clip branch", saw_lower_clip),
        ("positive unclipped branch", saw_pos_unclipped),
        ("negative unclipped branch", saw_neg_unclipped),
        ("nonzero KL with common support", saw_nonzero_kl),
        ("distinct cutoff crossing", saw_cutoff_crossing),
    ):
        if not flag:
            raise ValueError(f"GRPO fixture missing required coverage: {name}")

    # 7. Verify recorded smooth-point central differences vs autograd.
    cd = manifest.get("central_differences")
    if not isinstance(cd, dict):
        raise ValueError("missing central_differences verification table")
    for obj_name in ("supervised", "grpo"):
        probes = cd.get(obj_name)
        if not isinstance(probes, list) or len(probes) < 2:
            raise ValueError(f"central_differences.{obj_name} requires at least 2 smooth-point probes")
        for idx, probe in enumerate(probes):
            h = float(probe["step_size"])
            lp = float(probe["loss_plus"])
            lm = float(probe["loss_minus"])
            fd = (lp - lm) / (2.0 * h)
            _require_close(float(probe["central_diff"]), fd, 1e-10, f"cd.{obj_name}[{idx}] central_diff formula")
            ag = float(probe["autograd_grad"])
            abs_err = abs(fd - ag)
            rel_err = abs_err / max(1.0, abs(ag), abs(fd))
            if abs_err > AUDIT_MAX_CENTRAL_DIFF_ABS_TOL and rel_err > AUDIT_MAX_CENTRAL_DIFF_REL_TOL:
                raise ValueError(
                    f"cd.{obj_name}[{idx}] ({probe['param_key']}) disagreed: "
                    f"fd={fd} ag={ag} abs_err={abs_err} rel_err={rel_err}"
                )

    return dict(
        family=family,
        targets=len(targets),
        sft_updates=len(sft["updates"]),
        grpo_updates=opt_step,
        grpo_flat_groups=flat_groups,
        cd_supervised=len(cd["supervised"]),
        cd_grpo=len(cd["grpo"]),
    )
