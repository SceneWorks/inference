"""Rehearse one v3 pass rule campaign without computing a score (SW-7687).

The child runs S, V0, one permuted variant, one structural variant per tile count, one of them with FP32 activations,
and every control. Their seeds are in no table of the document. This module checks that those outputs are complete and
finite. It measures no distance between them. The report, the uploads and the verification then run on synthetic outputs
of the real size: every variant and control is a copy of V0, and S is V0 times 1 + 1/256. So every ratio is 1 by
construction, the toy rule always fails, and nothing is learned about the campaign.
"""
from __future__ import annotations

import json
import os
import shutil

from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_artifact as artifact, glimmer_pass_rules_units as units
from scripts.ci import glimmer_training_contract as training
from scripts.ci.sensenova_loop_assets import write

FACTOR = 1 + 1 / 256
# A control that stops in both objectives leaves no unit. The report must still finish.
STOPPED = "control-gate-detached"


def numbers(path):
    values = units.numpy().frombuffer(path.read_bytes(), "<f4")
    if not len(values) or not units.numpy().isfinite(values).all():
        raise ValueError(f"empty or nonfinite output {path.parent.name}/{path.name}")
    return values


def check(request, raw, child):
    """Every output of the child is there, has its exact size and is finite."""
    kind, wanted = request["kind"], rules.child_roles(request["kind"], request["mode"], request["input"], True)
    if {path.name for path in raw.iterdir()} != set(wanted):
        raise ValueError("the rehearsal lacks outputs or has foreign ones")
    count = 0
    for role in wanted:
        expected = set()
        for head in artifact.heads(request):
            lookup = artifact.locate(raw, kind, role, head)
            for name, size in artifact.output_files(kind).items():
                path = lookup(name)
                expected.add(path)
                if not path.is_file() or size is not None and path.stat().st_size != size:
                    raise ValueError(f"wrong extent of {role}/{name}")
                if name.endswith(".f32le"):
                    numbers(path)
        if {path for path in (raw / role).rglob("*") if path.is_file()} != expected:
            raise ValueError(f"foreign files in {role}")
        count += len(expected)
    stopped = {role for role in child["incomplete"] if rules.role_set(role) != "control"}
    if stopped:
        raise ValueError(f"correct outputs stopped: {', '.join(sorted(stopped))}")
    return count


def project(request, seconds):
    """Seconds of all outputs of the campaign, from the outputs of this rehearsal."""
    permuted = seconds[f"a-{rules.seeds(request['kind'], 'a', rules.REHEARSAL)[0]}"]
    tiled = [value for role, value in seconds.items() if rules.role_set(role) == "d2" and not role.endswith("-fp32")]
    roles = rules.report_roles({key: value for key, value in request.items() if key != "rehearsal"})
    structural = sum(rules.role_set(role) == "d2" for role in roles)
    return round(permuted * (len(roles) - structural) + sum(tiled) / len(tiled) * structural)


def synthesize(request, raw, toy, child):
    """The outputs a report reads, all made from V0. Returns the matching child record."""
    base = [path for path in sorted((raw / "v0").rglob("*")) if path.is_file()]
    for role in rules.report_roles(request):
        for path in base:
            target = toy / role / path.relative_to(raw / "v0")
            target.parent.mkdir(parents=True, exist_ok=True)
            if role == "s" and path.suffix == ".f32le":
                target.write_bytes((numbers(path) * units.numpy().float32(FACTOR)).tobytes())
                continue
            try:
                os.link(path, target)
            except OSError:
                shutil.copyfile(path, target)
    stopped = {STOPPED: dict.fromkeys(training.OBJECTIVES, "stopped on purpose")} if request["kind"] == "training" else {}
    return dict(child, incomplete=stopped)


def summary(out):
    """No score and no limit, because the report behind them is synthetic."""
    text = (out / artifact.REHEARSED).read_text(encoding="utf-8")
    seconds = json.loads(text)["seconds"]
    return "\n".join(["## Rehearsal: every output is complete and finite. No score was computed.", "", "| Output | Seconds |", "|---|---|",
                      *(f"| {role} | {value} |" for role, value in seconds.items()), "", "```json", text, "```", ""])


def run(request, store, out, child, device, supervision, policy):
    """Check the real outputs, then hand synthetic ones to the report. Returns (raw folder, child record)."""
    files, seconds = check(request, store / "raw", child), device["seconds"]
    if set(seconds) != set(rules.child_roles(request["kind"], request["mode"], request["input"], True)):
        raise ValueError("the child did not time every output")
    predicted = project(request, seconds)
    write(out / artifact.REHEARSED, dict(
        roles=list(rules.child_roles(request["kind"], request["mode"], request["input"], True)), files=files, finite=True, passes=device["passes"], tensors=device["tensor_count"],
        peak_allocated_bytes=device["peak_allocated_bytes"], peak_reserved_bytes=device["peak_reserved_bytes"],
        gpu_cap_bytes=policy["childGpuCapBytes"], peak_host_bytes=supervision["process"]["peak_host_bytes"], seconds=seconds,
        campaign_outputs=len(rules.report_roles({key: value for key, value in request.items() if key != "rehearsal"})),
        projected_campaign_seconds=predicted, deadline_seconds=policy["deadlineSeconds"],
        note="Report, limits and rows of this artifact hold synthetic numbers."))
    toy = store / "toy"
    if toy.exists():
        shutil.rmtree(toy)
    return toy, synthesize(request, store / "raw", toy, child), predicted
