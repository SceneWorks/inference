"""Authenticate the training run and independently check the producer and native outputs."""
from __future__ import annotations

from array import array
import hashlib
import io
import json
import math
import re
import subprocess
import sys
import zipfile

from scripts.ci import glimmer_training_contract as spec
from scripts.ci.glimmer_quant_reference_artifact import distances
from scripts.ci.glimmer_reference_artifact import api
from scripts.media_campaign_supervisor import canonical

FILES = {"device.json", "receipt.json", "manifest.json", "bf16.f32le", "fp32.f32le"}
MAX_BYTES = 64 * 1024**2
WIDTH = 4 * sum(math.prod(item["shape"]) for item in spec.layout().values())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def document(data):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("duplicate training field")
        return dict(items)

    def invalid(value):
        raise ValueError("invalid JSON number " + value)
    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def unpack(data):
    values = array("f")
    values.frombytes(data)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite training evidence")
    return values


def decode(data):
    if len(data) != WIDTH:
        raise ValueError("wrong training tensor inventory")
    values = memoryview(unpack(data))
    return {k: values[t["offset"]:t["offset"] + math.prod(t["shape"])] for k, t in spec.layout().items()}


def arithmetic(actual, expected, field, scale=1.):
    # FP32 allowance for two-stage reductions and scalar pointwise math.
    if abs(actual - expected) > spec.CALIBRATION["fp32_floor"] * max(scale, abs(expected)):
        raise ValueError("inconsistent training arithmetic: " + field)


def verify_optimizer(data, case, opt):
    gradients = [data[f"{case}.gradient.{key}"] for key in spec.factors()]
    norm = math.sqrt(math.fsum(x*x for g in gradients for x in g))
    if norm <= opt["max_grad_norm"]:
        raise ValueError("optimizer was not clipped")
    scale = opt["max_grad_norm"] / norm
    arithmetic(data[case + ".norm"][0], norm, "global norm", 0.)
    arithmetic(data[case + ".clip_scale"][0], scale, "clip scale", 0.)
    for key, initial in spec.initial_values().items():
        fields = [data[f"{case}.{field}.{key}"] for field in spec.FIELDS]
        if not any(fields[0]) or not any(fields[1]) or not any(fields[2]) or min(fields[2]) < 0:
            raise ValueError("zero gradient or invalid AdamW moments for " + key)
        if fields[3].tobytes() == initial:
            raise ValueError("no factor update for " + key)
        for start, grad, m, v, new in zip(unpack(initial), *fields, strict=True):
            g = grad * scale
            arithmetic(m, (1-opt["beta1"])*g, "first moment", 2**-126)
            arithmetic(v, (1-opt["beta2"])*g*g, "second moment", 2**-126)
            update = opt["lr"] * g / (abs(g) + opt["eps"])
            arithmetic(new, start*(1-opt["lr"]*opt["weight_decay"]) - update, "AdamW", opt["lr"])


def check_math(data, job, actions):
    rows = data["sft.logits"]
    losses = []
    for i, target in enumerate(job["token_ids"][-15:]):
        row = rows[i*spec.VOCAB:(i+1)*spec.VOCAB]
        peak = max(row)
        losses.append(math.log(math.fsum(math.exp(z-peak) for z in row)) + peak - row[target])
    arithmetic(data["sft.loss"][0], sum(losses)/len(losses), "masked CE")
    current, frozen = [spec.support(data["grpo." + k]) for k in ("logits", "base")]
    rewards = job["conditions"]["rewards"]
    mean = sum(rewards)/len(rewards)
    std = math.sqrt(sum((x-mean)**2 for x in rewards)/len(rewards))
    params = job["grpo"]
    values = []
    for j, token in enumerate(actions["sampled_ids"]):
        if token not in current or token not in frozen:
            raise ValueError("sampled token left filtered support")
        lp, ref = current[token], frozen[token]
        ratio = math.exp(lp - actions["behavior_logprobs"][j])
        clipped = max(1-params["clip_eps_low"], min(1+params["clip_eps_high"], ratio))
        adv = (rewards[j] - mean) / std
        surrogate = min(adv * ratio, adv * clipped)
        kl = math.expm1(ref-lp) - (ref-lp)
        values.append(-surrogate + params["kl_beta"] * kl)
        for key, expected in zip(spec.GRPO_FIELDS, (lp, ref, ratio, clipped, surrogate, kl), strict=True):
            arithmetic(data["grpo." + key][j], expected, key)
    arithmetic(data["grpo.loss"][0], sum(values)/len(values), "GRPO loss")
    for case in spec.OBJECTIVES:
        verify_optimizer(data, case, job["optimizer"])


def compare_rows(primary, shadow, actual, name):
    # Every logit row and each factor gets its own bound. An unchanged
    # factor must never pass by hiding its update under the initial value.
    reference = distances(primary, shadow)[0]
    observed = distances(primary, actual)[0]
    floor = spec.CALIBRATION["fp32_floor"]
    rounding = floor * max(map(abs, primary))
    limits = [max(rounding, reference[0] * spec.CALIBRATION["max_abs_factor"]),
              max(rounding, reference[1] * spec.CALIBRATION["rmse_factor"]),
              max(floor**2, reference[2] * spec.CALIBRATION["cosine_distance_factor"])]
    if observed[2] >= 1 or any(x > limit for x, limit in zip(observed, limits, strict=True)):
        raise ValueError(f"{name}: max abs, RMSE, cosine distance {observed} exceed {limits}")
    return dict(observed=observed, limits=limits)


def compare(primary, shadow, actual):
    evidence = {}
    initial = spec.initial_values()
    for key in spec.layout():
        parts = [d[key] for d in (primary, shadow, actual)]
        if key.endswith((".logits", ".base")):
            evidence[key] = [compare_rows(*(row[i:i+spec.VOCAB] for row in parts), key)
                             for i in range(0, len(parts[0]), spec.VOCAB)]
        elif len(parts[0]) <= spec.GROUP:
            values = []
            for a, b, x in zip(*parts, strict=True):
                bound = max(spec.CALIBRATION["fp32_floor"]*max(1, abs(a)),
                            spec.CALIBRATION["max_abs_factor"]*abs(a-b))
                if abs(x-a) > bound:
                    raise ValueError(f"{key}: scalar error {abs(x-a)} exceeds {bound}")
                values.append(dict(observed=abs(x-a), limit=bound))
            evidence[key] = values
        else:
            if ".updated." in key:
                old = unpack(initial[key.split(".updated.")[1]])
                parts = [[v-start for v, start in zip(row, old, strict=True)] for row in parts]
            evidence[key] = compare_rows(*parts, key)
    return evidence


def checked_result(root, source, run_id, attempt, gpu, native=None):
    from scripts.ci import glimmer_training_reference as ctrl

    if (not re.fullmatch("[0-9a-f]{40}", source) or type(gpu) is not int or gpu not in (0, 1)
            or any(type(n) is not int or n < 1 for n in (run_id, attempt))
            or root.is_symlink() or getattr(root, "is_junction", lambda: False)()):
        raise ValueError("bad training coordinates")
    paths = list(root.iterdir())
    if ({p.name for p in paths} != FILES or any(
            p.is_symlink() or getattr(p, "is_junction", lambda: False)() or not p.is_file()
            or p.stat().st_nlink != 1 for p in paths) or sum(p.stat().st_size for p in paths) > MAX_BYTES):
        raise ValueError("unexpected training inventory")
    records = [(root / name).read_bytes() for name in ("receipt.json", "manifest.json", "device.json")]
    receipt, manifest, device = map(document, records)
    request = receipt["plan"]["request"]
    policy = ctrl.exact_request(request, source)
    if request["gpu"] != gpu:
        raise ValueError("training receipt opened the wrong GPU")
    files, model = ctrl.closure()
    files = ctrl.replay.receipt_files("training", files, source, run_id, attempt, request)
    job = spec.contract()
    tree = subprocess.check_output(["git", "rev-parse", source + "^{tree}"], cwd=spec.ROOT, text=True).strip()
    plan = dict(request=request, source=dict(revision=source, tree=tree), model=model,
                reference_files=files, policy=policy, contract=job, runner=ctrl.RUNNERS["candle-cuda"])
    expected = dict(plan=plan, plan_sha256=ctrl.plan_sha256(plan), run_id=run_id, run_attempt=attempt,
                    supervision=receipt["supervision"], device=device, manifest_sha256=sha(records[1]))
    if canonical(receipt) != canonical(expected):
        raise ValueError("changed training source, request, plan or manifest")
    ctrl.verify_execution(device, receipt["supervision"], policy)
    raw = {role: (root / (role + ".f32le")).read_bytes() for role in spec.ROLES}
    primary, shadow = [decode(raw[r]) for r in spec.ROLES]
    policies = [spec.support(d["grpo." + key]) for d in (primary, shadow) for key in ("logits", "base")]
    actions = spec.actions(policies)
    expected = dict(contract=job, actions=actions, layout=spec.layout(), sha256={k: sha(v) for k, v in raw.items()})
    if canonical(manifest) != canonical(expected):
        raise ValueError("wrong arithmetic case, layout, factors, calibration or tensor digest")
    for data in (primary, shadow):
        check_math(data, job, actions)
    if (not primary["grpo.ratio"][0] > primary["grpo.clamped"][0]
            or not primary["grpo.ratio"][1] < primary["grpo.clamped"][1]
            or not any(v > 0 for v in primary["grpo.kl"])):
        raise ValueError("primary probe lacks both clipping branches or a positive KL penalty")
    report = {"receipt_sha256": sha(records[0])}
    if native is not None:
        actual = decode(native)
        check_math(actual, job, actions)
        report.update(native_sha256=sha(native), comparisons=compare(primary, shadow, actual))
    return report


def verify_directory(root, source, run_id, attempt, gpu):
    return checked_result(root, source, run_id, attempt, gpu)["receipt_sha256"]


def fetch(ref, root, native_sha):
    """Native proof preparation. Require exact successful Actions ancestry, run and archive."""
    from scripts.ci import glimmer_training_reference as ctrl
    if (not isinstance(ref, dict) or set(ref) != {"source_sha", "run_id", "run_attempt", "artifact_id",
                                                "artifact_sha256", "gpu"}
            or type(ref["gpu"]) is not int or ref["gpu"] not in (0, 1)
            or any(type(ref[k]) is not int or not 0 < ref[k] < 2**63 for k in ("run_id", "run_attempt", "artifact_id"))
            or not re.fullmatch("[0-9a-f]{64}", ref["artifact_sha256"])
            or not all(re.fullmatch("[0-9a-f]{40}", x) for x in (ref["source_sha"], native_sha))):
        raise ValueError("missing immutable training run coordinate")
    source, run_id, attempt, aid = [ref[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id")]
    ctrl.repository_identity(native_sha)
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native_sha], cwd=spec.ROOT, check=True)
    run = api(f"runs/{run_id}/attempts/{attempt}")
    item = api(f"artifacts/{aid}")
    if ((run["id"], run["run_attempt"], run["head_sha"], run["event"], run["path"],
         run["status"], run["conclusion"]) != (run_id, attempt, source, "workflow_dispatch", ctrl.CALLER,
                                             "completed", "success")
            or run["head_repository"]["full_name"].lower() != "sceneworks/inference"
            or item["id"] != aid or item["expired"] is not False or item["workflow_run"]["id"] != run_id
            or item["workflow_run"]["head_sha"] != source or item["digest"] != "sha256:" + ref["artifact_sha256"]
            or item["name"] != f"{ctrl.NAME}-{source}-{run_id}-{attempt}"):
        raise ValueError("wrong training reference provenance")
    archive = api(f"artifacts/{aid}/zip", archive=True)
    if sha(archive) != ref["artifact_sha256"]:
        raise ValueError("training archive digest mismatch")
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        if (len(z.infolist()) != len(FILES) or set(z.namelist()) != FILES
                or sum(e.file_size for e in z.infolist()) > MAX_BYTES):
            raise ValueError("unsafe training archive")
        root.mkdir()
        for name in FILES:
            (root / name).write_bytes(z.read(name))
    return verify_directory(root, source, run_id, attempt, ref["gpu"])
