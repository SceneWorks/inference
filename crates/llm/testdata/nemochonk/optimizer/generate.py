"""Independent scalar receipts. Run with Python 3.10+ from any directory.

The fixed logit rows and local Jacobian describe arithmetic only. There is
no checkpoint, tokenizer, inference, autodiff or learned projection here.
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = HERE.parent / "training"
JOB = json.loads((TRAIN / "job.json").read_bytes())
BUNDLE = json.loads((TRAIN / "rollout.json").read_bytes())
OPT = JOB["optimizer"]
SPEC = JOB["grpo"]
A, B = 0.25, -0.5
SCALE = JOB["lora"]["alpha"] / JOB["lora"]["rank"]
T = 0.5


def receipt(loss, derivatives, inputs):
    # One coordinate in a pilot Q pair. Each supplied logit has tangent
    # d_z / d_A = scale*B*x and d_z / d_B = scale*A*x. Other entries are zero.
    d = SCALE * math.fsum(x * dy for x, dy in zip(inputs, derivatives, strict=True))
    grad = [d * B, d * A]
    norm = math.hypot(*grad)
    clip = min(1.0, OPT["max_grad_norm"] / norm)
    g = [z * clip for z in grad]
    m = [(1 - OPT["beta1"]) * z for z in g]
    v = [(1 - OPT["beta2"]) * z * z for z in g]
    # At t=1 the bias-corrected moments simplify to g and g squared.
    after = [
        x - OPT["lr"] * (z / (abs(z) + OPT["eps"]) + OPT["weight_decay"] * x)
        for x, z in zip([A, B], g, strict=True)
    ]
    return dict(loss=loss, inputs=inputs, gradient=grad, norm=norm, clip=clip,
                m=m, v=v, after=after)


def supervised():
    # Each causal row has a fixed target score and three finite competitors.
    # The remaining vocabulary is at -128, below binary64 rounding of the sum.
    scores = [2., -1., 4., -0.5, 0.25, 3., -0.25, 0.]
    mask = [0, 0, 0, 0, 0, 1, 0, 1, 1]
    inputs = [8, -8, 4, 1, -8, 20, 4, -2]
    p = [math.exp(x) / (math.exp(x) + 1 + math.exp(-1) + math.exp(-2))
         for x in scores]
    n = sum(mask[1:])
    ce = -math.fsum(m * math.log(y) for m, y in zip(mask[1:], p, strict=True)) / n
    grad = [m * (y - 1) / n for m, y in zip(mask[1:], p, strict=True)]
    return dict(receipt(ce, grad, inputs), mask=mask, scores=scores, probabilities=p)


def group():
    # Reuse only token alignment and rewards from the interchange. The three
    # independent score tables below are synthetic numeric inputs for testing
    # clipping, separate from behavior evidence in any submitted rollout.
    rewards = [episode["reward"]["score"] for episode in BUNDLE["episodes"]]
    mean = math.fsum(rewards) / len(rewards)
    std = math.sqrt(math.fsum((r - mean) ** 2 for r in rewards) / len(rewards))
    advantage = [(r - mean) / std for r in rewards]
    behavior = [-0.25, 0.25, 0.875, 0.]
    current = [0.75, 0.125, -0.125, 0.25]
    reference = [0., 0.125, 0.5, 0.]
    inputs = [8, -12, 12, -8]
    # Rows [z, 0, -1, -1.125] at T=.5. After top-k=3 the smallest
    # 87.5%-mass prefix is exactly the target and the zero competitor.
    def lp(z):
        return -math.log1p(math.exp(-z / T))
    policy, kl, slope, clipped = [], [], [], []
    for i, z in enumerate(current):
        a = advantage[i // 2]
        logp = lp(z)
        ratio = math.exp(logp - lp(behavior[i]))
        limit = 1 + SPEC["clip_eps_high"] if a > 0 else 1 - SPEC["clip_eps_low"]
        clip = ratio > limit if a > 0 else ratio < limit
        clipped.append(clip)
        policy.append(-a * (limit if clip else ratio))
        delta = lp(reference[i]) - logp
        kl.append(math.expm1(delta) - delta)
        dlp = (0 if clip else -a * ratio) - SPEC["kl_beta"] * math.expm1(delta)
        slope.append(dlp * (1 - math.exp(logp)) / T / len(current))
    policy_mean = math.fsum(policy) / len(current)
    kl_mean = math.fsum(kl) / len(current)
    loss = policy_mean + SPEC["kl_beta"] * kl_mean
    return dict(receipt(loss, slope, inputs), advantages=advantage, mean=mean, std=std,
                policy=policy_mean, kl=kl_mean, clipped=clipped, current=current,
                behavior=behavior, reference=reference,
                processed=[[lp(x) for x in seq] for seq in (current, behavior, reference)])


if __name__ == "__main__":
    fixture = dict(factors=[A, B], scale=SCALE, supervised=supervised(), grpo=group())
    (HERE / "expected.json").write_bytes((json.dumps(fixture, indent=2) + "\n").encode())
