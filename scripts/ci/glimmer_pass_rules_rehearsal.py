"""Rehearse one v3 pass rule campaign without computing a score (SW-7687).

The child runs S, V0, one permuted variant, one structural variant per tile count, one of them with FP32 activations,
and every control. Their seeds are in no table of the document. This module checks that those outputs are complete and
finite, and says of every control only whether it changed the output. It publishes no distance. The report, the uploads and
the verification then run on as many synthetic outputs as the campaign has: every variant and control is a copy of V0, and S
is V0 times 1 + 1/256. So every ratio is 1 by construction, the toy rule always fails, and nothing is learned about the campaign.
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


def controls(request, raw, child):
    """{head: {control: did it change the output?}} of the real outputs. No size, count or place of a change leaves this function."""
    return {head: {role: units.differs(request["kind"], role, artifact.locate(raw, request["kind"], role, head),
                                       artifact.locate(raw, request["kind"], units.baseline(role), head),
                                       tuple(child["incomplete"].get(role, ())))
                   for role in sorted(path.name for path in raw.iterdir()) if rules.role_set(role) == "control"}
            for head in artifact.heads(request)}


def findings(request, differ):
    """(required, report only) controls that left a place unchanged. A required one fails the rehearsal, the other is named."""
    equal = sorted({role for flags in differ.values() for role, changed in flags.items() if not changed})
    table = rules.controls(request["kind"], request["mode"])
    return tuple([role for role in equal if (table[units.control_name(role)] is None) is report_only] for report_only in (False, True))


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
    value = json.loads(text)
    seconds, lines = value["seconds"], []
    if value["equal_required_controls"]:
        lines += [f"## REHEARSAL FAILED: these required controls equal V0 or S where they should differ: {', '.join(value['equal_required_controls'])}", ""]
    if value["equal_report_only_controls"]:
        lines += [f"## FINDING: these report-only controls equal V0 or S where they should differ: {', '.join(value['equal_report_only_controls'])}", ""]
    return "\n".join([*lines, "## Rehearsal: every output is complete and finite. No score was computed.", "", "| Output | Seconds |", "|---|---|",
                      *(f"| {role} | {value} |" for role, value in seconds.items()), "", "```json", text, "```", ""])


def judge(out):
    """Raise the reasons why this rehearsal failed. The sealed record gives them, so a repeated upload fails in the same way."""
    value, reasons = json.loads((out / artifact.REHEARSED).read_bytes()), []
    if value["equal_required_controls"]:
        reasons.append(f"required controls that equal V0 or S where they should differ: {', '.join(value['equal_required_controls'])}")
    if value["projected_campaign_seconds"] > value["deadline_seconds"]:
        reasons.append(f"the campaign needs about {value['projected_campaign_seconds']} s, more than its deadline")
    if reasons:
        raise ValueError("; ".join(reasons))


def run(request, store, out, child, device, supervision, policy):
    """Check the real outputs, then hand synthetic ones to the report. Returns (raw folder, child record)."""
    files, seconds = check(request, store / "raw", child), device["seconds"]
    if set(seconds) != set(rules.child_roles(request["kind"], request["mode"], request["input"], True)):
        raise ValueError("the child did not time every output")
    predicted, differ = project(request, seconds), controls(request, store / "raw", child)
    required, optional = findings(request, differ)
    write(out / artifact.REHEARSED, dict(
        roles=list(rules.child_roles(request["kind"], request["mode"], request["input"], True)), files=files, finite=True, passes=device["passes"], tensors=device["tensor_count"],
        peak_allocated_bytes=device["peak_allocated_bytes"], peak_reserved_bytes=device["peak_reserved_bytes"],
        gpu_cap_bytes=policy["childGpuCapBytes"], peak_host_bytes=supervision["process"]["peak_host_bytes"], seconds=seconds,
        campaign_outputs=len(rules.report_roles({key: value for key, value in request.items() if key != "rehearsal"})),
        projected_campaign_seconds=predicted, deadline_seconds=policy["deadlineSeconds"],
        controls_differ=differ, equal_required_controls=required, equal_report_only_controls=optional,
        stopped_controls=sorted(child["incomplete"]),
        note="Report, limits and rows of this artifact hold synthetic numbers. controls_differ comes from the real outputs: true means "
             "that the control changed a value in every objective, draft case, adapter target and separately edited factor or plane it should reach."))
    toy = store / "toy"
    if toy.exists():
        shutil.rmtree(toy)
    return toy, synthesize(request, store / "raw", toy, child)
