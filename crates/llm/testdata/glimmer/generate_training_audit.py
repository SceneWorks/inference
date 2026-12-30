# /// script
# requires-python = "==3.12.*"
# dependencies = [
#     "numpy==2.5.5",
#     "safetensors==0.8.0",
#     "torch==2.15.0",
# ]
# ///
"""Generate SW-7705 independent two-update training audit expectations for Muse Glimmer.

Extends the tiny 4-layer publisher-layout Glimmer fixture using independent PyTorch
autograd (`scripts/ci/glimmer_tiny_training_model.py`) and independent decoupled AdamW
(`scripts/ci/training_audit_contract.py`). Uses neither trainer moments nor the
shared support plan as expected values.

Run on CPU via:
    uv run crates/llm/testdata/glimmer/generate_training_audit.py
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
from safetensors.numpy import save_file as save_np
from safetensors.torch import load_file as load_pt, save_file as save_pt
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_reference_model as ref_model
from scripts.ci import training_audit_contract as spec
from scripts.ci.glimmer_tiny_training_model import TinyGlimmerDecoder

TINY_DIR = HERE / "tiny"
OUT_DIR = HERE / "training_audit"
ADAPTER_DIR = OUT_DIR / "initial_adapter"

PUBLISHER_REPO = "meta-models/Muse-Glimmer-1.5-30B"
PUBLISHER_REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"

BASE_RANK = 2
BASE_ALPHA = 4.0
USE_RSLORA = True
RANK_PATTERN = {"self_attn\\.gate_proj": 3}
ALPHA_PATTERN = {"mlp\\.gate_proj": 6.0}

# All 8 Glimmer projection types across sliding (layer 0) and full (layer 3) blocks.
TARGET_SUFFIXES = (
    "0.self_attn.q_proj",
    "0.self_attn.k_proj",
    "0.self_attn.gate_proj",
    "3.self_attn.v_proj",
    "3.self_attn.o_proj",
    "3.mlp.gate_proj",
    "3.mlp.up_proj",
    "3.mlp.down_proj",
)

SFT_SEED = 770501
GRPO_SEED = 770502
ADAPTER_SEED = 770500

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


def materialize_tiny_glimmer() -> tuple[dict, dict[str, torch.Tensor]]:
    if TINY_DIR.exists():
        shutil.rmtree(TINY_DIR)
    pub_cfg = json.loads((ROOT / "crates/contracts/core-llm/src/glimmer/config.json").read_text(encoding="utf-8"))
    ref_model.tiny_checkpoint(TINY_DIR, pub_cfg)
    config = json.loads((TINY_DIR / "config.json").read_text(encoding="utf-8"))
    weights = load_pt(str(TINY_DIR / "model.safetensors"), device="cpu")
    return config, weights


def resolve_targets(weights: dict[str, torch.Tensor]) -> list[dict]:
    targets = []
    for suffix in TARGET_SUFFIXES:
        module_path = spec.GLIMMER_LANG + "layers." + suffix
        w = weights[module_path + ".weight"]
        out_features, in_features = int(w.shape[0]), int(w.shape[1])
        rank = 3 if suffix.endswith("self_attn.gate_proj") else BASE_RANK
        alpha = 6.0 if suffix.endswith("mlp.gate_proj") else BASE_ALPHA
        scale = spec.effective_lora_scale(rank, alpha, USE_RSLORA)
        targets.append(dict(
            target=module_path,
            module_path=module_path,
            kind="linear_module",
            rank=rank,
            alpha=alpha,
            use_rslora=USE_RSLORA,
            scale=scale,
            lora_a_key=spec.GLIMMER_PREFIX + suffix + ".lora_A.weight",
            lora_b_key=spec.GLIMMER_PREFIX + suffix + ".lora_B.weight",
            lora_a_shape=[rank, in_features],
            lora_b_shape=[out_features, rank],
        ))
    return targets


def build_initial_adapter(targets: list[dict]) -> dict[str, np.ndarray]:
    if ADAPTER_DIR.exists():
        shutil.rmtree(ADAPTER_DIR)
    ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(ADAPTER_SEED)
    pt_tensors = {}
    np_tensors = {}
    for t in targets:
        a = (torch.randn(t["lora_a_shape"], generator=gen, dtype=torch.float32) * 0.25).contiguous()
        b = (torch.randn(t["lora_b_shape"], generator=gen, dtype=torch.float32) * 0.25).contiguous()
        pt_tensors[t["lora_a_key"]] = a
        pt_tensors[t["lora_b_key"]] = b
        np_tensors[t["lora_a_key"]] = a.numpy().astype(np.float32, copy=True)
        np_tensors[t["lora_b_key"]] = b.numpy().astype(np.float32, copy=True)
    save_pt(pt_tensors, str(ADAPTER_DIR / "adapter_model.safetensors"), metadata={"format": "pt"})
    adapter_cfg = dict(
        peft_version="0.22.0",
        peft_type="LORA",
        task_type="CAUSAL_LM",
        base_model_name_or_path=PUBLISHER_REPO,
        revision=PUBLISHER_REVISION,
        r=BASE_RANK,
        lora_alpha=BASE_ALPHA,
        use_rslora=USE_RSLORA,
        bias="none",
        inference_mode=True,
        target_modules=[t["target"] for t in targets],
        rank_pattern=RANK_PATTERN,
        alpha_pattern=ALPHA_PATTERN,
    )
    write_json(ADAPTER_DIR / "adapter_config.json", adapter_cfg)
    return np_tensors


def make_decoder(config, weights, targets, param_map: dict[str, np.ndarray] | None, dtype=torch.float32):
    if param_map is None:
        return TinyGlimmerDecoder(config, weights, dtype=dtype, device="cpu", adapters=None)
    adapters = []
    for t in targets:
        adapters.append(dict(
            module_path=t["module_path"],
            lora_a_key=t["lora_a_key"],
            lora_b_key=t["lora_b_key"],
            lora_a=torch.from_numpy(param_map[t["lora_a_key"]]),
            lora_b=torch.from_numpy(param_map[t["lora_b_key"]]),
            scale=t["scale"],
        ))
    return TinyGlimmerDecoder(config, weights, dtype=dtype, device="cpu", adapters=adapters)


def torch_supervised_loss(decoder: TinyGlimmerDecoder, token_ids: list[int], loss_mask: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    logits = decoder.logits(token_ids[:-1])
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
        ref_ids, ref_lps = spec.independent_filtered_support(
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
    config,
    weights,
    targets,
    param_map: dict[str, np.ndarray],
    group_id: str,
    rewards: list[float],
    prompts: list[list[int]],
    sampled_masks: list[list[int]],
    desired_ratios: list[list[float]],
    seed_tag: int,
) -> list[dict]:
    """Construct deterministic multi-token episodes with common support & cutoff crossings."""
    episodes = []
    for ep_idx, (reward, prompt, smask, ratios) in enumerate(
        zip(rewards, prompts, sampled_masks, desired_ratios, strict=True)
    ):
        seq = list(prompt)
        sampled_ids = []
        behavior_lps = []
        # Step token-by-token so each sampled token lies in cur_support ∩ ref_support.
        with torch.no_grad():
            cur_dec = make_decoder(config, weights, targets, param_map, dtype=torch.float32)
            ref_dec = make_decoder(config, weights, targets, None, dtype=torch.float32)
            for t_idx, ratio_target in enumerate(ratios):
                cur_row = cur_dec.logits(seq)[-1].tolist()
                ref_row = ref_dec.logits(seq)[-1].tolist()
                cur_ids, cur_lps = spec.independent_filtered_support(
                    cur_row, SAMPLING_SUPPORT["temperature"], SAMPLING_SUPPORT["top_k"], SAMPLING_SUPPORT["top_p"]
                )
                ref_ids, ref_lps = spec.independent_filtered_support(
                    ref_row, SAMPLING_SUPPORT["temperature"], SAMPLING_SUPPORT["top_k"], SAMPLING_SUPPORT["top_p"]
                )
                common = sorted(set(cur_ids) & set(ref_ids))
                if not common:
                    raise ValueError("empty common support")
                # Pick a deterministic token in common support whose cur_lp != ref_lp.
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


def run_supervised(config, weights, targets, init_weights: dict[str, np.ndarray]):
    examples = [
        dict(
            example_id="glimmer-sft-short",
            token_ids=[3, 19, 44, 71, 88, 12, 55, 102, 134, 21],
            loss_mask=[0, 0, 0, 1, 1, 0, 1, 1, 0, 1],
        ),
        dict(
            example_id="glimmer-sft-mid",
            token_ids=[7, 29, 63, 91, 14, 120, 45, 77, 189, 22, 64, 111, 8],
            loss_mask=[0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1],
        ),
        dict(
            example_id="glimmer-sft-long",
            token_ids=[11, 35, 58, 82, 107, 145, 16, 49, 73, 99, 128, 152, 179, 204, 33],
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
            dec = make_decoder(config, weights, targets, cur_params, dtype=torch.float32)
            loss, logits = torch_supervised_loss(dec, ex["token_ids"], ex["loss_mask"])
            (loss / float(accum)).backward()
            for k, p in dec.params.items():
                if p.grad is None:
                    raise ValueError(f"missing SFT grad for {k}")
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


def run_grpo(config, weights, targets, init_weights: dict[str, np.ndarray]):
    cur_params = {k: v.copy() for k, v in init_weights.items()}
    cur_m = {k: np.zeros_like(v) for k, v in init_weights.items()}
    cur_v = {k: np.zeros_like(v) for k, v in init_weights.items()}
    tensors = {}
    groups_out = []

    group_specs = [
        (
            "glimmer-grpo-g0",
            [2.0, 0.25, -0.75],
            [[5, 22, 61, 84, 17], [9, 31, 72, 104, 18, 42], [13, 47, 89, 25, 66]],
            [[1, 0, 1, 1], [1, 1, 0, 1, 1], [1, 1, 0, 1, 1, 1]],
            [[1.35, 1.0, 1.05, 1.02], [1.02, 0.98, 1.0, 1.04, 0.96], [0.65, 0.95, 1.0, 0.92, 0.62, 0.97]],
            101,
        ),
        (
            "glimmer-grpo-flat",
            [0.5, 0.5, 0.5],
            [[4, 18, 52, 77, 11], [8, 27, 65, 93, 20], [12, 40, 81, 33, 59]],
            [[1, 1, 1], [1, 0, 1, 1], [1, 1, 1]],
            [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            202,
        ),
        (
            "glimmer-grpo-g2",
            [1.75, 0.0, -0.5],
            [[6, 25, 64, 88, 19], [10, 34, 75, 109, 21, 46], [15, 50, 92, 28, 70]],
            [[1, 1, 0, 1], [1, 0, 1, 1, 1], [1, 1, 0, 1, 1]],
            [[1.32, 1.04, 1.0, 1.03], [0.99, 1.0, 1.01, 0.98, 1.02], [0.66, 0.94, 1.0, 0.96, 0.64]],
            303,
        ),
    ]

    opt_step = 0
    accepted_groups = 0
    flat_groups = 0
    total_tokens = 0

    for g_idx, (gid, rewards, prompts, smasks, ratios, stag) in enumerate(group_specs):
        episodes = pick_grpo_episodes(config, weights, targets, cur_params, gid, rewards, prompts, smasks, ratios, stag)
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
                    policy_version=f"glimmer-audit-v1-step-{opt_step}",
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
                ref_dec = make_decoder(config, weights, targets, None, dtype=torch.float32)
                ref_logits = ref_dec.logits(full_inputs)[plen - 1:]
            cur_dec = make_decoder(config, weights, targets, cur_params, dtype=torch.float32)
            cur_logits = cur_dec.logits(full_inputs)[plen - 1:]

            turn_loss = torch_grpo_turn_loss(
                cur_logits, ref_logits, sampled_ids, ep["behavior_logprobs"],
                smask, adv, ep["sampling_support"], GRPO_CONFIG, float(denom),
            )
            turn_loss.backward()
            for k, p in cur_dec.params.items():
                if p.grad is None:
                    raise ValueError(f"missing GRPO grad for {k}")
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
                policy_version=f"glimmer-audit-v1-step-{opt_step}",
            ),
        ))
        cur_params, cur_m, cur_v = step_out["master"], step_out["m"], step_out["v"]

    return dict(seed=GRPO_SEED, optimizer=GRPO_OPTIMIZER, config=GRPO_CONFIG, groups=groups_out), tensors


def central_difference_probes(config, weights, targets, init_weights: dict[str, np.ndarray], sft_info: dict, grpo_info: dict) -> dict:
    """Verify float64 autograd against central differences at smooth points."""
    h = 1e-6
    probe_specs = [
        (spec.GLIMMER_PREFIX + "0.self_attn.gate_proj.lora_A.weight", [0, 3]),
        (spec.GLIMMER_PREFIX + "0.self_attn.gate_proj.lora_B.weight", [5, 1]),
        (spec.GLIMMER_PREFIX + "3.mlp.gate_proj.lora_A.weight", [1, 4]),
        (spec.GLIMMER_PREFIX + "3.mlp.down_proj.lora_B.weight", [7, 0]),
    ]

    # 1. Supervised smooth-point probes
    ex = sft_info["examples"][0]
    dec = make_decoder(config, weights, targets, init_weights, dtype=torch.float64)
    loss, _ = torch_supervised_loss(dec, ex["token_ids"], ex["loss_mask"])
    loss.backward()
    sft_probes = []
    for key, coord in probe_specs:
        ag = float(dec.params[key].grad[coord[0], coord[1]].item())
        losses = []
        for sign in (+1.0, -1.0):
            p2 = {k: v.astype(np.float64, copy=True) for k, v in init_weights.items()}
            p2[key][coord[0], coord[1]] += sign * h
            with torch.no_grad():
                d2 = make_decoder(config, weights, targets, p2, dtype=torch.float64)
                l2, _ = torch_supervised_loss(d2, ex["token_ids"], ex["loss_mask"])
                losses.append(float(l2.item()))
        fd = (losses[0] - losses[1]) / (2.0 * h)
        sft_probes.append(dict(
            param_key=key, coord=coord, step_size=h,
            loss_plus=losses[0], loss_minus=losses[1],
            central_diff=fd, autograd_grad=ag, abs_err=abs(fd - ag),
        ))

    # 2. GRPO smooth-point probes (fixed support from unperturbed logits; smooth away from clip kinks)
    g0 = grpo_info["groups"][0]
    ep0 = g0["episodes"][0]
    adv0 = g0["advantages"][0]
    plen = len(ep0["prompt_token_ids"])
    sids = ep0["sampled_token_ids"]
    full_inputs = ep0["prompt_token_ids"] + sids[:-1]
    smask = ep0["action_mask"][plen:]
    denom = float(sum(smask))
    sup = ep0["sampling_support"]
    temp = float(spec.f32(sup["temperature"]))

    with torch.no_grad():
        ref_dec = make_decoder(config, weights, targets, None, dtype=torch.float64)
        ref_logits = ref_dec.logits(full_inputs)[plen - 1:]
        cur_dec0 = make_decoder(config, weights, targets, init_weights, dtype=torch.float64)
        cur_logits0 = cur_dec0.logits(full_inputs)[plen - 1:]
    fixed_supports = []
    fixed_refs = []
    for t_idx, sid in enumerate(sids):
        c_ids, _ = spec.independent_filtered_support(cur_logits0[t_idx].tolist(), sup["temperature"], sup["top_k"], sup["top_p"])
        _, r_lps = spec.independent_filtered_support(ref_logits[t_idx].tolist(), sup["temperature"], sup["top_k"], sup["top_p"])
        fixed_supports.append(c_ids)
        fixed_refs.append(r_lps[sid])

    def eval_grpo_smooth(param_map_f64):
        d = make_decoder(config, weights, targets, param_map_f64, dtype=torch.float64)
        logits = d.logits(full_inputs)[plen - 1:]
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
        return total / denom, d

    p_init_f64 = {k: v.astype(np.float64, copy=True) for k, v in init_weights.items()}
    gl0, gdec = eval_grpo_smooth(p_init_f64)
    gl0.backward()
    grpo_probes = []
    for key, coord in probe_specs:
        ag = float(gdec.params[key].grad[coord[0], coord[1]].item())
        losses = []
        for sign in (+1.0, -1.0):
            p2 = {k: v.astype(np.float64, copy=True) for k, v in init_weights.items()}
            p2[key][coord[0], coord[1]] += sign * h
            with torch.no_grad():
                l2, _ = eval_grpo_smooth(p2)
                losses.append(float(l2.item()))
        fd = (losses[0] - losses[1]) / (2.0 * h)
        grpo_probes.append(dict(
            param_key=key, coord=coord, step_size=h,
            loss_plus=losses[0], loss_minus=losses[1],
            central_diff=fd, autograd_grad=ag, abs_err=abs(fd - ag),
        ))

    return dict(supervised=sft_probes, grpo=grpo_probes)


def main() -> None:
    torch.manual_seed(ADAPTER_SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    config, weights = materialize_tiny_glimmer()
    frozen_versions = {k: w._version for k, w in weights.items()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    targets = resolve_targets(weights)
    init_weights = build_initial_adapter(targets)

    sft_info, sft_tensors = run_supervised(config, weights, targets, init_weights)
    grpo_info, grpo_tensors = run_grpo(config, weights, targets, init_weights)
    cd_info = central_difference_probes(config, weights, targets, init_weights, sft_info, grpo_info)

    if any(w.requires_grad or w.grad is not None or w._version != frozen_versions[k] for k, w in weights.items()):
        raise ValueError("frozen base weights were mutated")

    save_np(sft_tensors, str(OUT_DIR / "expected_sft.safetensors"), metadata={"format": "pt"})
    save_np(grpo_tensors, str(OUT_DIR / "expected_grpo.safetensors"), metadata={"format": "pt"})

    pinned_paths = [
        TINY_DIR / "config.json",
        TINY_DIR / "model.safetensors",
        ADAPTER_DIR / "adapter_config.json",
        ADAPTER_DIR / "adapter_model.safetensors",
        OUT_DIR / "expected_sft.safetensors",
        OUT_DIR / "expected_grpo.safetensors",
    ]
    pinned_files = {p.relative_to(ROOT).as_posix(): sha256_file(p) for p in pinned_paths}

    manifest = dict(
        schema=spec.AUDIT_SCHEMA,
        family="glimmer",
        provenance=dict(
            autograd_source="independent_pytorch_glimmer_decoder",
            adamw_source="independent_numpy_decoupled_adamw",
            support_source="independent_python_f64_filtered_support",
            uses_trainer_moments=False,
            uses_shared_support_plan=False,
        ),
        publisher=dict(repo_id=PUBLISHER_REPO, revision=PUBLISHER_REVISION),
        dependencies=dict(
            torch=importlib.metadata.version("torch"),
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
            effective_targets=targets,
        ),
        supervised=sft_info,
        grpo=grpo_info,
        central_differences=cd_info,
    )
    write_json(OUT_DIR / "manifest.json", manifest)
    summary = spec.verify_audit_fixture(OUT_DIR, root=ROOT)
    print("Glimmer SW-7705 audit fixture verified:", json.dumps(summary))


if __name__ == "__main__":
    main()
