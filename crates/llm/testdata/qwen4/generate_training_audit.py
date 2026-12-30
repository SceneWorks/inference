# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "accelerate==1.16.0",
#     "huggingface-hub==2.5.0",
#     "numpy==2.5.5",
#     "peft==0.22.0",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
#     "torchvision==0.29.2",
#     "transformers @ https://github.com/huggingface/transformers/archive/5851118fecbd61de76032e0b50c5e8dd4ba4b16e.tar.gz",
# ]
# ///
"""Generate SW-7705 independent two-update training audit expectations for Qwen4.

Uses the pinned tiny Qwen4 checkpoint (`crates/llm/testdata/qwen4/tiny/`),
pinned publisher Transformers + PEFT 0.22.0 (`target_modules` + routed expert
`target_parameters`, `rank_pattern`, `alpha_pattern`, `use_rslora`), independent
PyTorch autograd, and independent decoupled AdamW. Uses neither trainer moments
nor the shared support plan as expected values.

Run on CPU via:
    uv run crates/llm/testdata/qwen4/generate_training_audit.py
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import peft
from safetensors.numpy import save_file as save_np
from safetensors.torch import load_file as load_pt
import torch
import torch.nn.functional as F
from transformers import Qwen4MoeForConditionalGeneration
from transformers.models.qwen4_moe import modeling_qwen4_moe

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_training_contract as spec

# Deterministic tie-break matching generate_tiny_checkpoint.py
modeling_qwen4_moe.select_topk_indices.__defaults__ = (True,)

TINY_DIR = HERE / "tiny"
OUT_DIR = HERE / "training_audit"
ADAPTER_DIR = OUT_DIR / "initial_adapter"

PUBLISHER_REPO = "Qwen/Qwen4-35B-A3B"
PUBLISHER_REVISION = "849378c8db0d4537b7c6731738147378729d8920"
TRANSFORMERS_COMMIT = "5851118fecbd61de76032e0b50c5e8dd4ba4b16e"

BASE_RANK = 2
BASE_ALPHA = 4.0
USE_RSLORA = True
RANK_PATTERN = {
    "self_attn.q_proj": 3,
    "linear_attn.out_proj": 3,
}
ALPHA_PATTERN = {
    "mlp.shared_expert.gate_proj": 6.0,
}

LAYERS_PREFIX = "model.language_model.layers"
TARGET_MODULES = [
    f"{LAYERS_PREFIX}.0.linear_attn.in_proj_qkv",
    f"{LAYERS_PREFIX}.0.linear_attn.in_proj_z",
    f"{LAYERS_PREFIX}.0.linear_attn.in_proj_a",
    f"{LAYERS_PREFIX}.0.linear_attn.in_proj_b",
    f"{LAYERS_PREFIX}.0.linear_attn.out_proj",
    f"{LAYERS_PREFIX}.0.mlp.shared_expert.gate_proj",
    f"{LAYERS_PREFIX}.0.mlp.shared_expert.up_proj",
    f"{LAYERS_PREFIX}.0.mlp.shared_expert.down_proj",
    f"{LAYERS_PREFIX}.3.self_attn.q_proj",
    f"{LAYERS_PREFIX}.3.self_attn.k_proj",
    f"{LAYERS_PREFIX}.3.self_attn.v_proj",
    f"{LAYERS_PREFIX}.3.self_attn.o_proj",
    f"{LAYERS_PREFIX}.3.mlp.shared_expert.gate_proj",
    f"{LAYERS_PREFIX}.3.mlp.shared_expert.up_proj",
    f"{LAYERS_PREFIX}.3.mlp.shared_expert.down_proj",
]
TARGET_PARAMETERS = [
    f"{LAYERS_PREFIX}.0.mlp.experts.gate_up_proj",
    f"{LAYERS_PREFIX}.0.mlp.experts.down_proj",
    f"{LAYERS_PREFIX}.3.mlp.experts.gate_up_proj",
    f"{LAYERS_PREFIX}.3.mlp.experts.down_proj",
]

SFT_SEED = 770511
GRPO_SEED = 770512
ADAPTER_SEED = 770510

SFT_OPTIMIZER = dict(
    lr=0.05,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.05,
    max_grad_norm=0.05,
    grad_accum_steps=2,
)
GRPO_OPTIMIZER = dict(
    lr=0.05,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.05,
    max_grad_norm=0.05,
    grad_accum_steps=1,
)
GRPO_CONFIG = dict(
    group_size=3,
    clip_eps_low=0.2,
    clip_eps_high=0.15,
    kl_beta=0.1,
    reward_std_eps=1e-8,
    allow_budget_exhausted=False,
)
SAMPLING_SUPPORT = dict(
    support_kind="top_k_top_p_filtered",
    temperature=1.0,
    top_k=32,
    top_p=0.72,
    presence_penalty=0.0,
    presence_penalty_generated_only=False,
    repetition_penalty=1.0,
    repetition_context=0,
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def load_base(dtype=torch.float32):
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
        TINY_DIR,
        dtype=dtype,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise ValueError(f"Transformers did not load tiny Qwen4 cleanly: {info}")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def build_initial_adapter() -> tuple[list[dict], dict[str, np.ndarray]]:
    if ADAPTER_DIR.exists():
        shutil.rmtree(ADAPTER_DIR)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    base = load_base(torch.float32)
    lora_cfg = peft.LoraConfig(
        r=BASE_RANK,
        lora_alpha=BASE_ALPHA,
        use_rslora=USE_RSLORA,
        target_modules=TARGET_MODULES,
        target_parameters=TARGET_PARAMETERS,
        rank_pattern=RANK_PATTERN,
        alpha_pattern=ALPHA_PATTERN,
    )
    adapted = peft.get_peft_model(base, lora_cfg).eval()
    gen = torch.Generator().manual_seed(ADAPTER_SEED)
    factor_count = 0
    for name, param in adapted.named_parameters():
        if {"lora_A", "lora_B"}.intersection(name.split(".")):
            with torch.no_grad():
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * 0.15)
            factor_count += 1
    expected_targets = len(TARGET_MODULES) + len(TARGET_PARAMETERS)
    if factor_count != 2 * expected_targets:
        raise ValueError(f"PEFT created {factor_count} factors for {expected_targets} targets")

    # Inspect live PEFT effective rank, alpha, and scaling for every adapted module/parameter.
    effective_by_prefix = {}
    for mod_name, mod in adapted.named_modules():
        if hasattr(mod, "lora_A") and "default" in mod.lora_A:
            r_eff = int(mod.r["default"])
            a_eff = float(mod.lora_alpha["default"])
            s_eff = float(mod.scaling["default"])
            expected_scale = spec.effective_lora_scale(r_eff, a_eff, USE_RSLORA)
            if abs(s_eff - expected_scale) > 1e-12:
                raise ValueError(f"PEFT scaling mismatch on {mod_name}: {s_eff} != {expected_scale}")
            effective_by_prefix[mod_name] = (r_eff, a_eff, s_eff, getattr(mod, "parameter_name", None))

    adapted.peft_config["default"].base_model_name_or_path = PUBLISHER_REPO
    adapted.peft_config["default"].revision = PUBLISHER_REVISION
    adapted.save_pretrained(ADAPTER_DIR, safe_serialization=True, save_embedding_layers=False)

    # Verify strict PEFT reload roundtrip.
    reloaded = peft.PeftModel.from_pretrained(load_base(torch.float32), ADAPTER_DIR, strict_adapter_check="error").eval()
    saved = load_pt(str(ADAPTER_DIR / "adapter_model.safetensors"))
    reloaded_sd = peft.get_peft_model_state_dict(reloaded, save_embedding_layers=False)
    if saved.keys() != reloaded_sd.keys() or any(not torch.equal(w, reloaded_sd[k]) for k, w in saved.items()):
        raise ValueError("PEFT reload mismatch for initial_adapter")

    np_weights = {k: v.detach().cpu().numpy().astype(np.float32, copy=True) for k, v in saved.items()}
    targets = []
    for k in sorted(saved):
        if not k.endswith(".lora_A.weight"):
            continue
        stem = k[:-len(".lora_A.weight")]
        kb = stem + ".lora_B.weight"
        if kb not in saved:
            raise ValueError(f"missing matching lora_B for {k}")
        if stem not in effective_by_prefix:
            raise ValueError(f"unable to match PEFT module metadata for {stem}")
        r_eff, a_eff, s_eff, param_name = effective_by_prefix[stem]
        is_expert = ".mlp.experts" in stem
        target_name = stem.removeprefix("base_model.model.")
        if param_name is not None:
            base_mod = target_name.removesuffix(".base_layer")
            target_name = f"{base_mod}.{param_name}"
        targets.append(dict(
            target=target_name,
            module_path=stem,
            kind="routed_expert_parameter" if is_expert else "linear_module",
            rank=r_eff,
            alpha=a_eff,
            use_rslora=USE_RSLORA,
            scale=s_eff,
            lora_a_key=k,
            lora_b_key=kb,
            lora_a_shape=list(saved[k].shape),
            lora_b_shape=list(saved[kb].shape),
        ))
    if len(targets) != expected_targets:
        raise ValueError(f"resolved {len(targets)} targets != {expected_targets}")
    return targets, np_weights


def make_peft_model(param_map: dict[str, np.ndarray], dtype=torch.float32):
    base = load_base(torch.float32)
    model = peft.PeftModel.from_pretrained(base, ADAPTER_DIR, strict_adapter_check="error").eval()
    if dtype != torch.float32:
        model = model.to(dtype=dtype)
    lora_params = {}
    for name, p in model.named_parameters():
        if name.endswith(".lora_A.default.weight") or name.endswith(".lora_B.default.weight"):
            peft_key = name.replace(".default.weight", ".weight")
            if peft_key not in param_map:
                raise ValueError(f"unexpected PEFT param {peft_key}")
            with torch.no_grad():
                p.copy_(torch.from_numpy(param_map[peft_key]).to(dtype=dtype))
            p.requires_grad_(True)
            lora_params[peft_key] = p
        else:
            p.requires_grad_(False)
    if set(lora_params.keys()) != set(param_map.keys()):
        raise ValueError(f"PEFT param key mismatch: {sorted(set(lora_params) ^ set(param_map))}")
    return model, lora_params


def forward_logits(model, token_ids: list[int]) -> torch.Tensor:
    ids = torch.tensor([token_ids], dtype=torch.long)
    return model(input_ids=ids, use_cache=False).logits[0]


def torch_supervised_loss(model, token_ids: list[int], loss_mask: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    logits = forward_logits(model, token_ids[:-1])
    targets = torch.tensor(token_ids[1:], dtype=torch.long)
    mask = torch.tensor(loss_mask[1:], dtype=logits.dtype)
    log_probs = F.log_softmax(logits, dim=-1)
    nll = -log_probs.gather(1, targets.view(-1, 1)).squeeze(1)
    loss = (nll * mask).sum() / mask.sum()
    return loss, logits


def torch_grpo_turn_loss(
    cur_logits: torch.Tensor,
    ref_logits: torch.Tensor,
    sampled_ids: list[int],
    behavior_lps: list[float],
    sampled_mask: list[int],
    advantage: float,
    sup: dict,
    cfg: dict,
    denom: float,
) -> torch.Tensor:
    temp = float(spec.f32(sup["temperature"]))
    clamp_lim = spec.GRPO_LOG_RATIO_CLAMP
    lo = 1.0 - float(cfg["clip_eps_low"])
    hi = 1.0 + float(cfg["clip_eps_high"])
    kl_beta = float(cfg["kl_beta"])

    total = torch.zeros((), dtype=cur_logits.dtype)
    for t_idx, (sid, old_lp, m_val) in enumerate(zip(sampled_ids, behavior_lps, sampled_mask, strict=True)):
        if m_val <= 0:
            continue
        cur_row = cur_logits[t_idx]
        ref_row = ref_logits[t_idx]
        cur_ids, _ = spec.independent_filtered_support(
            cur_row.detach().tolist(), sup["temperature"], sup["top_k"], sup["top_p"]
        )
        _, ref_lps = spec.independent_filtered_support(
            ref_row.detach().tolist(), sup["temperature"], sup["top_k"], sup["top_p"]
        )
        if sid not in cur_ids or sid not in ref_lps:
            raise ValueError(f"sampled_id {sid} outside common filtered support")
        cols = torch.tensor(cur_ids, dtype=torch.long)
        pos = cur_ids.index(sid)
        cur_lp = F.log_softmax(cur_row.index_select(0, cols) / temp, dim=0)[pos]
        ref_lp = torch.tensor(ref_lps[sid], dtype=cur_logits.dtype)
        old_t = torch.tensor(float(old_lp), dtype=cur_logits.dtype)

        log_r = torch.clamp(cur_lp - old_t, -clamp_lim, clamp_lim)
        ratio = torch.exp(log_r)
        clipped_r = torch.clamp(ratio, lo, hi)
        surrogate = torch.minimum(advantage * ratio, advantage * clipped_r)
        d = torch.clamp(ref_lp - cur_lp, -clamp_lim, clamp_lim)
        kl = torch.expm1(d) - d
        total = total + (-surrogate + kl_beta * kl) * float(m_val)
    return total / float(denom)


def pick_grpo_episodes(
    ref_model,
    param_map: dict[str, np.ndarray],
    group_id: str,
    rewards: list[float],
    prompts: list[list[int]],
    sampled_masks: list[list[int]],
    desired_ratios: list[list[float]],
    seed_tag: int,
) -> list[dict]:
    episodes = []
    cur_model, _ = make_peft_model(param_map, dtype=torch.float32)
    with torch.no_grad():
        for ep_idx, (reward, prompt, smask, ratios) in enumerate(
            zip(rewards, prompts, sampled_masks, desired_ratios, strict=True)
        ):
            seq = list(prompt)
            sampled_ids = []
            behavior_lps = []
            for t_idx, ratio_target in enumerate(ratios):
                cur_row = forward_logits(cur_model, seq)[-1].tolist()
                ref_row = forward_logits(ref_model, seq)[-1].tolist()
                cur_ids, cur_lps = spec.independent_filtered_support(
                    cur_row, SAMPLING_SUPPORT["temperature"], SAMPLING_SUPPORT["top_k"], SAMPLING_SUPPORT["top_p"]
                )
                ref_ids, ref_lps = spec.independent_filtered_support(
                    ref_row, SAMPLING_SUPPORT["temperature"], SAMPLING_SUPPORT["top_k"], SAMPLING_SUPPORT["top_p"]
                )
                common = sorted(set(cur_ids) & set(ref_ids))
                if not common:
                    raise ValueError("empty common support")
                candidates = [i for i in common if abs(cur_lps[i] - ref_lps[i]) > 1e-4]
                if not candidates:
                    candidates = common
                pick_idx = (seed_tag + ep_idx * 7 + t_idx * 13) % len(candidates)
                sid = candidates[pick_idx]
                old_lp = spec.f32(cur_lps[sid] - math.log(ratio_target))
                if old_lp > 0.0:
                    old_lp = spec.f32(-0.05)
                sampled_ids.append(int(sid))
                behavior_lps.append(float(old_lp))
                seq.append(int(sid))
            episodes.append(dict(
                episode_id=f"{group_id}-ep{ep_idx}",
                reward=float(reward),
                prompt_token_ids=list(prompt),
                sampled_token_ids=sampled_ids,
                behavior_logprobs=behavior_lps,
                action_mask=[0] * len(prompt) + list(smask),
                sampling_support=dict(SAMPLING_SUPPORT),
            ))
    return episodes


def run_supervised(init_weights: dict[str, np.ndarray]):
    examples = [
        dict(
            example_id="qwen4-sft-short",
            token_ids=[2, 17, 41, 68, 95, 13, 52, 108, 141, 27],
            loss_mask=[0, 0, 0, 1, 1, 0, 1, 1, 0, 1],
        ),
        dict(
            example_id="qwen4-sft-mid",
            token_ids=[6, 28, 59, 88, 15, 117, 44, 79, 182, 23, 61, 114, 9],
            loss_mask=[0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1],
        ),
        dict(
            example_id="qwen4-sft-long",
            token_ids=[10, 33, 56, 84, 109, 143, 18, 47, 74, 97, 126, 151, 176, 201, 31],
            loss_mask=[0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1],
        ),
    ]
    rng = spec.SplitMix64Cursor(SFT_SEED)
    cur_params = {k: v.copy() for k, v in init_weights.items()}
    cur_m = {k: np.zeros_like(v) for k, v in init_weights.items()}
    cur_v = {k: np.zeros_like(v) for k, v in init_weights.items()}
    tensors = {}
    updates = []
    total_tokens = 0
    accum = SFT_OPTIMIZER["grad_accum_steps"]

    for u_idx in (1, 2):
        selected = rng.select_indices(len(examples), accum)
        accum_grads = {k: np.zeros_like(v, dtype=np.float32) for k, v in cur_params.items()}
        microbatches = []
        avg_loss = 0.0
        for mb_idx, ex_idx in enumerate(selected):
            ex = examples[ex_idx]
            model, lora_params = make_peft_model(cur_params, dtype=torch.float32)
            loss, logits = torch_supervised_loss(model, ex["token_ids"], ex["loss_mask"])
            (loss / float(accum)).backward()
            for k, p in lora_params.items():
                if p.grad is None:
                    raise ValueError(f"missing Qwen4 SFT grad for {k}")
                accum_grads[k] = (accum_grads[k] + p.grad.detach().numpy().astype(np.float32)).astype(np.float32)
            logits_np = logits.detach().numpy().astype(np.float32)
            tensors[f"u{u_idx}.mb{mb_idx}.logits"] = logits_np
            terms = spec.independent_supervised_ce_terms(
                logits_np.tolist(), ex["token_ids"][1:], ex["loss_mask"][1:]
            )
            microbatches.append(dict(
                example_index=ex_idx,
                example_id=ex["example_id"],
                loss=terms["loss"],
                active_tokens=terms["active_tokens"],
                per_token_logprob=terms["per_token_logprob"],
                per_token_nll=terms["per_token_nll"],
            ))
            avg_loss += terms["loss"] / float(accum)
            total_tokens += terms["active_tokens"]

        rng.set_step_cursor(u_idx)
        step_out = spec.independent_adamw_step(
            cur_params, accum_grads, cur_m, cur_v, u_idx,
            SFT_OPTIMIZER["lr"], SFT_OPTIMIZER["beta1"], SFT_OPTIMIZER["beta2"],
            SFT_OPTIMIZER["eps"], SFT_OPTIMIZER["weight_decay"], SFT_OPTIMIZER["max_grad_norm"],
        )
        for k in sorted(cur_params):
            tensors[f"u{u_idx}.grad.{k}"] = accum_grads[k]
            tensors[f"u{u_idx}.m.{k}"] = step_out["m"][k]
            tensors[f"u{u_idx}.v.{k}"] = step_out["v"][k]
            tensors[f"u{u_idx}.master.{k}"] = step_out["master"][k]
        updates.append(dict(
            update=u_idx,
            selected_example_indices=selected,
            microbatches=microbatches,
            loss=avg_loss,
            grad_norm=step_out["grad_norm"],
            clip_scale=step_out["clip_scale"],
            clipped_grad_norm=step_out["clipped_grad_norm"],
            counters=dict(
                step=u_idx,
                optimizer_step=u_idx,
                tokens_processed=total_tokens,
                rng_draw_counter=rng.draw_counter,
                rng_step_cursor=rng.step_cursor,
            ),
        ))
        cur_params, cur_m, cur_v = step_out["master"], step_out["m"], step_out["v"]

    return dict(seed=SFT_SEED, optimizer=SFT_OPTIMIZER, examples=examples, updates=updates), tensors


def run_grpo(ref_model, init_weights: dict[str, np.ndarray]):
    cur_params = {k: v.copy() for k, v in init_weights.items()}
    cur_m = {k: np.zeros_like(v) for k, v in init_weights.items()}
    cur_v = {k: np.zeros_like(v) for k, v in init_weights.items()}
    tensors = {}
    groups_out = []

    group_specs = [
        (
            "qwen4-grpo-g0",
            [2.0, 0.25, -0.75],
            [[5, 21, 60, 83, 16], [9, 30, 71, 103, 17, 41], [13, 46, 88, 24, 65]],
            [[1, 0, 1, 1], [1, 1, 0, 1, 1], [1, 1, 0, 1, 1, 1]],
            [[1.35, 1.0, 1.05, 1.02], [1.02, 0.98, 1.0, 1.04, 0.96], [0.65, 0.95, 1.0, 0.92, 0.62, 0.97]],
            401,
        ),
        (
            "qwen4-grpo-flat",
            [0.5, 0.5, 0.5],
            [[4, 18, 51, 76, 12], [8, 26, 64, 92, 19], [12, 39, 80, 32, 58]],
            [[1, 1, 1], [1, 0, 1, 1], [1, 1, 1]],
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            502,
        ),
        (
            "qwen4-grpo-g2",
            [1.75, 0.0, -0.5],
            [[6, 24, 63, 87, 18], [10, 33, 74, 108, 20, 45], [15, 49, 91, 27, 69]],
            [[1, 1, 0, 1], [1, 0, 1, 1, 1], [1, 1, 0, 1, 1]],
            [[1.32, 1.04, 1.0, 1.03], [0.99, 1.0, 1.01, 0.98, 1.02], [0.66, 0.94, 1.0, 0.96, 0.64]],
            603,
        ),
    ]

    opt_step = 0
    accepted_groups = 0
    flat_groups = 0
    total_tokens = 0

    for g_idx, (gid, rewards, prompts, smasks, ratios, stag) in enumerate(group_specs):
        episodes = pick_grpo_episodes(ref_model, cur_params, gid, rewards, prompts, smasks, ratios, stag)
        adv_info = spec.independent_group_advantages(rewards, GRPO_CONFIG["reward_std_eps"])
        if not adv_info["eligible"]:
            flat_groups += 1
            for k in sorted(cur_params):
                tensors[f"g{g_idx}.m.{k}"] = cur_m[k].copy()
                tensors[f"g{g_idx}.v.{k}"] = cur_v[k].copy()
                tensors[f"g{g_idx}.master.{k}"] = cur_params[k].copy()
            groups_out.append(dict(
                group_id=gid,
                skipped_flat_reward=True,
                mean_reward=adv_info["mean_reward"],
                std_reward=0.0,
                advantages=adv_info["advantages"],
                episodes=episodes,
                counters=dict(
                    step=opt_step,
                    optimizer_step=opt_step,
                    accepted_groups=accepted_groups,
                    flat_reward_groups=flat_groups,
                    rejected_groups=0,
                    tokens_processed=total_tokens,
                    policy_version=f"qwen4-audit-v1-step-{opt_step}",
                ),
            ))
            continue

        opt_step += 1
        accepted_groups += 1
        denom = sum(sum(ep["action_mask"][len(ep["prompt_token_ids"]):]) for ep in episodes)
        accum_grads = {k: np.zeros_like(v, dtype=np.float32) for k, v in cur_params.items()}
        policy_loss_sum = 0.0
        kl_sum = 0.0
        clipped_tokens = 0

        for ep_idx, (ep, adv) in enumerate(zip(episodes, adv_info["advantages"], strict=True)):
            plen = len(ep["prompt_token_ids"])
            sampled_ids = ep["sampled_token_ids"]
            full_inputs = ep["prompt_token_ids"] + sampled_ids[:-1]
            smask = ep["action_mask"][plen:]

            with torch.no_grad():
                ref_logits = forward_logits(ref_model, full_inputs)[plen - 1:]
            cur_model, lora_params = make_peft_model(cur_params, dtype=torch.float32)
            cur_logits = forward_logits(cur_model, full_inputs)[plen - 1:]

            turn_loss = torch_grpo_turn_loss(
                cur_logits, ref_logits, sampled_ids, ep["behavior_logprobs"],
                smask, adv, ep["sampling_support"], GRPO_CONFIG, float(denom),
            )
            turn_loss.backward()
            for k, p in lora_params.items():
                if p.grad is None:
                    raise ValueError(f"missing Qwen4 GRPO grad for {k}")
                accum_grads[k] = (accum_grads[k] + p.grad.detach().numpy().astype(np.float32)).astype(np.float32)

            cur_np = cur_logits.detach().numpy().astype(np.float32)
            ref_np = ref_logits.detach().numpy().astype(np.float32)
            tensors[f"g{g_idx}.ep{ep_idx}.logits"] = cur_np
            tensors[f"g{g_idx}.ep{ep_idx}.base_logits"] = ref_np

            per_token_terms = []
            for t_idx, (sid, old_lp, m_val) in enumerate(
                zip(sampled_ids, ep["behavior_logprobs"], smask, strict=True)
            ):
                terms = spec.independent_grpo_token_terms(
                    cur_np[t_idx].tolist(), ref_np[t_idx].tolist(), sid, old_lp, adv,
                    GRPO_CONFIG["clip_eps_low"], GRPO_CONFIG["clip_eps_high"], GRPO_CONFIG["kl_beta"],
                    ep["sampling_support"]["temperature"], ep["sampling_support"]["top_k"], ep["sampling_support"]["top_p"],
                )
                per_token_terms.append(dict(
                    token_id=sid,
                    action_mask=int(m_val),
                    cur_logprob=terms["cur_logprob"],
                    ref_logprob=terms["ref_logprob"],
                    behavior_logprob=terms["behavior_logprob"],
                    ratio=terms["ratio"],
                    clipped_ratio=terms["clipped_ratio"],
                    surrogate=terms["surrogate"],
                    was_clipped=terms["was_clipped"],
                    kl=terms["kl"],
                    common_support_size=terms["common_support_size"],
                    cutoff_crossed=terms["cutoff_crossed"],
                    support_symmetric_diff_count=terms["support_symmetric_diff_count"],
                ))
                if m_val > 0:
                    policy_loss_sum += terms["policy_loss"]
                    kl_sum += terms["kl"]
                    if terms["was_clipped"]:
                        clipped_tokens += 1
            ep["per_token_terms"] = per_token_terms

        policy_loss = policy_loss_sum / float(denom)
        mean_kl = kl_sum / float(denom)
        total_loss = policy_loss + GRPO_CONFIG["kl_beta"] * mean_kl
        clipped_frac = clipped_tokens / float(denom)
        total_tokens += denom

        step_out = spec.independent_adamw_step(
            cur_params, accum_grads, cur_m, cur_v, opt_step,
            GRPO_OPTIMIZER["lr"], GRPO_OPTIMIZER["beta1"], GRPO_OPTIMIZER["beta2"],
            GRPO_OPTIMIZER["eps"], GRPO_OPTIMIZER["weight_decay"], GRPO_OPTIMIZER["max_grad_norm"],
        )
        for k in sorted(cur_params):
            tensors[f"g{g_idx}.grad.{k}"] = accum_grads[k]
            tensors[f"g{g_idx}.m.{k}"] = step_out["m"][k]
            tensors[f"g{g_idx}.v.{k}"] = step_out["v"][k]
            tensors[f"g{g_idx}.master.{k}"] = step_out["master"][k]

        groups_out.append(dict(
            group_id=gid,
            skipped_flat_reward=False,
            mean_reward=adv_info["mean_reward"],
            std_reward=adv_info["std_reward"],
            advantages=adv_info["advantages"],
            policy_loss=policy_loss,
            mean_kl=mean_kl,
            total_loss=total_loss,
            clipped_fraction=clipped_frac,
            grad_norm=step_out["grad_norm"],
            clip_scale=step_out["clip_scale"],
            clipped_grad_norm=step_out["clipped_grad_norm"],
            episodes=episodes,
            counters=dict(
                step=opt_step,
                optimizer_step=opt_step,
                accepted_groups=accepted_groups,
                flat_reward_groups=flat_groups,
                rejected_groups=0,
                tokens_processed=total_tokens,
                policy_version=f"qwen4-audit-v1-step-{opt_step}",
            ),
        ))
        cur_params, cur_m, cur_v = step_out["master"], step_out["m"], step_out["v"]

    return dict(seed=GRPO_SEED, optimizer=GRPO_OPTIMIZER, config=GRPO_CONFIG, groups=groups_out), tensors


def central_difference_probes(init_weights: dict[str, np.ndarray], sft_info: dict, grpo_info: dict) -> dict:
    """Verify autograd against central differences at smooth points (including routed experts).

    Qwen4's publisher RMSNorm and gated-delta-rule cast intermediates to float32
    internally, so h = 1e-3 sits at the optimal float32 central-difference sweet spot
    (eps_f32^(1/3) ~ 5e-3) away from both float32 roundoff and routing/clip kinks.
    """
    h = 1e-3
    probe_specs = [
        ("base_model.model.model.language_model.layers.0.linear_attn.out_proj.lora_A.weight", [1, 3]),
        ("base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_B.weight", [4, 2]),
        ("base_model.model.model.language_model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", [0, 5]),
        ("base_model.model.model.language_model.layers.0.mlp.experts.base_layer.lora_A.weight", [1, 4]),
        ("base_model.model.model.language_model.layers.3.mlp.experts.lora_B.weight", [3, 2]),
    ]

    # 1. Supervised smooth-point probes
    ex = sft_info["examples"][0]
    p_init_f64 = {k: v.astype(np.float64, copy=True) for k, v in init_weights.items()}
    model, lora_params = make_peft_model(p_init_f64, dtype=torch.float64)
    loss, _ = torch_supervised_loss(model, ex["token_ids"], ex["loss_mask"])
    loss.backward()
    sft_probes = []
    for key, coord in probe_specs:
        ag = float(lora_params[key].grad[coord[0], coord[1]].item())
        losses = []
        for sign in (+1.0, -1.0):
            with torch.no_grad():
                orig = lora_params[key].data[coord[0], coord[1]].item()
                lora_params[key].data[coord[0], coord[1]] = orig + sign * h
                l2, _ = torch_supervised_loss(model, ex["token_ids"], ex["loss_mask"])
                losses.append(float(l2.item()))
                lora_params[key].data[coord[0], coord[1]] = orig
        fd = (losses[0] - losses[1]) / (2.0 * h)
        sft_probes.append(dict(
            param_key=key, coord=coord, step_size=h,
            loss_plus=losses[0], loss_minus=losses[1],
            central_diff=fd, autograd_grad=ag, abs_err=abs(fd - ag),
        ))

    # 2. GRPO smooth-point probes (use episode 1 where KL curvature is moderate and smooth)
    g0 = grpo_info["groups"][0]
    ep0 = g0["episodes"][1]
    adv0 = g0["advantages"][1]
    plen = len(ep0["prompt_token_ids"])
    sids = ep0["sampled_token_ids"]
    full_inputs = ep0["prompt_token_ids"] + sids[:-1]
    smask = ep0["action_mask"][plen:]
    denom = float(sum(smask))
    sup = ep0["sampling_support"]
    temp = float(spec.f32(sup["temperature"]))

    ref_f64 = load_base(torch.float64)
    gmodel, glora = make_peft_model(p_init_f64, dtype=torch.float64)
    with torch.no_grad():
        ref_logits = forward_logits(ref_f64, full_inputs)[plen - 1:]
        cur_logits0 = forward_logits(gmodel, full_inputs)[plen - 1:]
    fixed_supports = []
    fixed_refs = []
    for t_idx, sid in enumerate(sids):
        c_ids, _ = spec.independent_filtered_support(cur_logits0[t_idx].tolist(), sup["temperature"], sup["top_k"], sup["top_p"])
        _, r_lps = spec.independent_filtered_support(ref_logits[t_idx].tolist(), sup["temperature"], sup["top_k"], sup["top_p"])
        fixed_supports.append(c_ids)
        fixed_refs.append(r_lps[sid])

    def eval_grpo_smooth():
        logits = forward_logits(gmodel, full_inputs)[plen - 1:]
        total = torch.zeros((), dtype=torch.float64)
        lo = 1.0 - GRPO_CONFIG["clip_eps_low"]
        hi = 1.0 + GRPO_CONFIG["clip_eps_high"]
        for t_idx, (sid, old_lp, m_val) in enumerate(zip(sids, ep0["behavior_logprobs"], smask, strict=True)):
            if m_val <= 0:
                continue
            cols = torch.tensor(fixed_supports[t_idx], dtype=torch.long)
            pos = fixed_supports[t_idx].index(sid)
            cur_lp = F.log_softmax(logits[t_idx].index_select(0, cols) / temp, dim=0)[pos]
            ref_lp = torch.tensor(fixed_refs[t_idx], dtype=torch.float64)
            old_t = torch.tensor(float(old_lp), dtype=torch.float64)
            ratio = torch.exp(torch.clamp(cur_lp - old_t, -spec.GRPO_LOG_RATIO_CLAMP, spec.GRPO_LOG_RATIO_CLAMP))
            clipped_r = torch.clamp(ratio, lo, hi)
            surrogate = torch.minimum(adv0 * ratio, adv0 * clipped_r)
            delta = torch.clamp(ref_lp - cur_lp, -spec.GRPO_LOG_RATIO_CLAMP, spec.GRPO_LOG_RATIO_CLAMP)
            kl = torch.expm1(delta) - delta
            total = total + (-surrogate + GRPO_CONFIG["kl_beta"] * kl) * float(m_val)
        return total / denom

    h_grpo = 5e-4
    gl0 = eval_grpo_smooth()
    gl0.backward()
    grpo_probes = []
    for key, coord in probe_specs:
        ag = float(glora[key].grad[coord[0], coord[1]].item())
        losses = []
        for sign in (+1.0, -1.0):
            with torch.no_grad():
                orig = glora[key].data[coord[0], coord[1]].item()
                glora[key].data[coord[0], coord[1]] = orig + sign * h_grpo
                losses.append(float(eval_grpo_smooth().item()))
                glora[key].data[coord[0], coord[1]] = orig
        fd = (losses[0] - losses[1]) / (2.0 * h_grpo)
        grpo_probes.append(dict(
            param_key=key, coord=coord, step_size=h_grpo,
            loss_plus=losses[0], loss_minus=losses[1],
            central_diff=fd, autograd_grad=ag, abs_err=abs(fd - ag),
        ))

    return dict(supervised=sft_probes, grpo=grpo_probes)


def main() -> None:
    torch.manual_seed(ADAPTER_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets, init_weights = build_initial_adapter()
    ref_model = load_base(torch.float32)

    sft_info, sft_tensors = run_supervised(init_weights)
    grpo_info, grpo_tensors = run_grpo(ref_model, init_weights)
    cd_info = central_difference_probes(init_weights, sft_info, grpo_info)

    save_np(sft_tensors, str(OUT_DIR / "expected_sft.safetensors"), metadata={"format": "pt"})
    save_np(grpo_tensors, str(OUT_DIR / "expected_grpo.safetensors"), metadata={"format": "pt"})

    pinned_paths = [
        TINY_DIR / "config.json",
        TINY_DIR / "model.safetensors.index.json",
        TINY_DIR / "model-00001-of-00003.safetensors",
        TINY_DIR / "model-00002-of-00003.safetensors",
        TINY_DIR / "model-00003-of-00003.safetensors",
        ADAPTER_DIR / "adapter_config.json",
        ADAPTER_DIR / "adapter_model.safetensors",
        OUT_DIR / "expected_sft.safetensors",
        OUT_DIR / "expected_grpo.safetensors",
    ]
    pinned_files = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in pinned_paths}

    manifest = dict(
        schema=spec.AUDIT_SCHEMA,
        family="qwen4",
        provenance=dict(
            autograd_source="independent_pytorch_transformers_peft_qwen4",
            adamw_source="independent_numpy_decoupled_adamw",
            support_source="independent_python_f64_filtered_support",
            uses_trainer_moments=False,
            uses_shared_support_plan=False,
        ),
        publisher=dict(repo_id=PUBLISHER_REPO, revision=PUBLISHER_REVISION),
        dependencies=dict(
            torch=importlib.metadata.version("torch"),
            transformers=importlib.metadata.version("transformers"),
            transformers_commit=TRANSFORMERS_COMMIT,
            peft=importlib.metadata.version("peft"),
            safetensors=importlib.metadata.version("safetensors"),
            numpy=importlib.metadata.version("numpy"),
        ),
        pinned_files=pinned_files,
        lora=dict(
            rank=BASE_RANK,
            alpha=BASE_ALPHA,
            use_rslora=USE_RSLORA,
            rank_pattern=RANK_PATTERN,
            alpha_pattern=ALPHA_PATTERN,
            adapter_seed=ADAPTER_SEED,
            target_modules=TARGET_MODULES,
            target_parameters=TARGET_PARAMETERS,
            effective_targets=targets,
        ),
        supervised=sft_info,
        grpo=grpo_info,
        central_differences=cd_info,
    )
    write_json(OUT_DIR / "manifest.json", manifest)
    summary = spec.verify_audit_fixture(OUT_DIR, root=ROOT)
    print("Qwen4 SW-7705 audit fixture verified:", json.dumps(summary))


if __name__ == "__main__":
    main()
