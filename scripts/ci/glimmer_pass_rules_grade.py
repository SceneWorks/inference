#!/usr/bin/env python3
"""Grade a committed list of native Glimmer runs with the v3 pass rules (SW-7687). Runs no model.

`describe` prints the list entry of one run without any score. Commit the list, then run `grade` once.
A refused run may add one entry under `confirmations`. The first entries must never change afterwards.
Sections 10.1 and 10.2 of crates/llm/testdata/glimmer/pass_rules_v3.md define the order and the outcomes.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci import glimmer_native as controller, glimmer_native_misses as misses, glimmer_pass_rules as rules
from scripts.ci import glimmer_pass_rules_artifact as sealed, glimmer_pass_rules_native as native
from scripts.ci import glimmer_quant_reference_artifact as quant, glimmer_reference_artifact as bf16
from scripts.ci import glimmer_second_inputs as inputs, glimmer_training_artifact as training
from scripts.ci.sensenova_loop_assets import write

SCHEMA = "glimmer-pass-rules-native-list-v1"
KINDS = ("glimmer-draft-native", "glimmer-adapter-native", native.TRAINING)
FIELDS = {"schema", "source_sha", "second_inputs", "runs", "incomplete", "confirmations"}
ENTRY = {"retained", "executable_sha256", "outputs", "limits"}
# Section 10.2 fixes these. The list repeats them, so they are committed before any grading.
SECOND_INPUTS = dict(training=inputs.TRAINING_SHA256, adapter=inputs.ADAPTER_SHA256,
                     draft=dict(anchors=inputs.ANCHORS, tap=inputs.TAP_FORMULA))
REPEAT = "the FP32 half, the dtype record or the RoPE tables are missing, so the run must be repeated"


# --- The committed list --------------------------------------------------------------------------------------------


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def committed(path, root=bf16.ROOT):
    """The list at HEAD, and the commit that first added it. Its first runs are the ones of that commit."""
    name = path.resolve().relative_to(root.resolve()).as_posix()
    if subprocess.run(["git", "diff", "--quiet", "HEAD", "--", name], cwd=root).returncode or not git(root, "ls-files", "--", name):
        raise ValueError("commit the list of native runs before grading (section 10.1)")
    value = json.loads(path.read_bytes())
    first = git(root, "log", "--diff-filter=A", "--format=%H", "--", name).splitlines()[-1]
    original = json.loads(git(root, "show", f"{first}:{name}"))
    if set(value) != FIELDS or value["schema"] != SCHEMA or value["second_inputs"] != SECOND_INPUTS or not value["runs"]:
        raise ValueError("the list needs its runs and the exact second inputs of section 10.2")
    if original["confirmations"] or any(value[key] != original[key] for key in FIELDS - {"confirmations"}):
        raise ValueError("the first runs of the list changed after its commit")
    entries = [*value["runs"], *value["confirmations"]]
    if any(set(entry) != ENTRY for entry in entries):
        raise ValueError("a list entry needs exactly " + ", ".join(sorted(ENTRY)))
    ids = [entry["retained"]["run_id"] for entry in entries]
    if len(ids) != len(set(ids)):
        raise ValueError("the list names one run twice")
    return value, first


def permission_recorded(first, root=bf16.ROOT):
    """The owner's permission for the second training input, recorded no later than the list itself."""
    try:
        inputs.permission(root)
    except inputs.PermissionMissing:
        return False
    show = subprocess.run(["git", "show", f"{first}:{inputs.PERMISSION}"], cwd=root, capture_output=True)
    return show.returncode == 0 and show.stdout == (root / inputs.PERMISSION).read_bytes()


def native_runs(source):
    """Every completed manual run at one commit that left native draft, adapter or training rows."""
    prefixes = [f"{kind}-diagnostic-{source}-" for kind in KINDS]
    prefixes += [f"{misses.ACCEPTED[kind]}-{source}-" for kind in KINDS if kind in misses.ACCEPTED]
    found, page = set(), 1
    while True:
        listed = bf16.api(f"workflows/real-weights.yml/runs?event=workflow_dispatch&head_sha={source}&per_page=20&page={page}")
        for run in listed["workflow_runs"]:
            artifacts = bf16.api(f"runs/{run['id']}/artifacts?per_page=100")["artifacts"]
            if run["status"] == "completed" and any(item["name"].startswith(tuple(prefixes)) for item in artifacts):
                found.add(run["id"])
        if len(listed["workflow_runs"]) < 20:
            return found
        page += 1


def require_complete(value, found):
    """All complete runs at the chosen commit are listed. A run without usable rows is named with its reason."""
    listed = {entry["retained"]["run_id"] for entry in (*value["runs"], *value["confirmations"])}
    excused = {int(run): reason for run, reason in value["incomplete"].items()}
    if any(not isinstance(reason, str) or not reason.strip() for reason in excused.values()) or set(excused) & listed:
        raise ValueError("an incomplete run needs a reason and cannot be graded")
    missing = sorted(found - listed - set(excused))
    if missing:
        raise ValueError(f"the list omits native runs at the graded commit: {missing}")


# --- One run -------------------------------------------------------------------------------------------------------


def describe(coordinate, limits, work):
    """One list entry. It names no miss and no score."""
    misses.download(coordinate, work / "retained")
    record, document, _ = misses.verify_retained(work / "retained", coordinate)
    if set(limits) != set(native.components(document["request"])):
        raise ValueError("name the limits of exactly these components: " + ", ".join(native.components(document["request"])))
    return dict(retained=coordinate, executable_sha256=record.get("executable_sha256"), outputs=record["files"], limits=limits)


def which_input(request):
    return (request.get(native.FIELD) or dict(input="first"))["input"]


def groups(request, which=None):
    """{component: (backend, label of the limits)}. One refused run refuses its whole group."""
    result = {}
    for name in native.components(request):
        fields, head = native.campaign(name, request, which or which_input(request))
        result[name] = f"{request['backend']} {sealed.label(dict(fields, input='first'), head)}"
    return result


def open_run(entry, root):
    """Download the listed bytes and prove that they are the listed bytes."""
    coordinate = entry["retained"]
    misses.download(coordinate, root)
    record, document, child = misses.verify_retained(root, coordinate)
    if record["files"] != entry["outputs"] or record.get("executable_sha256") != entry["executable_sha256"]:
        raise ValueError("the run differs from its committed output or binary hash")
    if record["kind"] not in KINDS:
        raise ValueError("this proof has no v3 pass rule")
    return record, document, child


def grade_run(entry, work, head, which, draft_snapshot=None):
    """{component: result} of one listed run. Raises when nothing may be graded."""
    root = work / "retained"
    record, document, child = open_run(entry, root)
    request = document["request"]
    if which_input(request) != which:
        raise ValueError("the first runs use the first input, and a confirmation uses the second")
    if set(entry["limits"]) != set(native.components(request)):
        raise ValueError("the list does not name the limits of every graded component")
    rows = root / "rows"
    if record["kind"] == native.TRAINING and {path.name for path in rows.iterdir()} != native.TRAINING_FILES:
        raise ValueError(REPEAT)
    # The run must not predate its own code, and the references must verify at the grading commit.
    subprocess.run(["git", "merge-base", "--is-ancestor", request["source_sha"], head], cwd=bf16.ROOT, check=True)
    (work / "limits").mkdir()
    bound = {name: native.bind(name, request, coordinate, work / "limits" / name, head, which)
             for name, coordinate in entry["limits"].items()}
    if record["kind"] == native.TRAINING:
        reference = work / "reference"
        receipt = training.fetch(request["training_reference"], reference, head)
        if quant.file_digest(reference / "manifest.json") != child["manifest"]:
            raise ValueError("the run used another training reference")
        native.check_coverage("training", bound["training"], reference)
        old = native.old_training_limits(bound["training"], work / "old-limits", request["training_reference"], reference, receipt, head)
        graded = dict(training=native.grade_training(bound["training"], rows, request["backend"], reference, old))
    else:
        current = dict(document, source=dict(document["source"], revision=head))
        roots, bindings = controller.get_references(current, work, head)
        if bindings != child["bindings"]:
            raise ValueError("the run used other references")
        for name in bound:
            native.check_coverage(name, bound[name], roots[name + "_reference"])
        packet = root / misses.PACKET
        archived = packet.exists()
        if "draft" in bound and not archived and draft_snapshot is None:
            raise ValueError("this run kept no selector codebook rows, so pass --draft-snapshot")
        graded = controller.grade_pass_rules(document, rows, roots, bindings, packet if archived else work / misses.PACKET,
                                             None if archived else draft_snapshot, bound)
    native.recheck(bound)
    return dict(request=request, graded=graded, was_accepted=record["accepted"] and not native.requested_limits(request),
                sealed_at={name: item["completed_at"] for name, item in bound.items()})


def started_at(coordinate):
    return bf16.api(f"runs/{coordinate['run_id']}/attempts/{coordinate['run_attempt']}")["run_started_at"]


def instant(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


# --- The outcome of every build ------------------------------------------------------------------------------------


def summarize(first):
    """The status of each build and backend before any confirmation. One refused run refuses it."""
    result = {}
    for run in first:
        for name, group in groups(run["request"], "first").items():
            graded = run["graded"][name]
            item = result.setdefault(group, dict(component=name, status="accepted", runs=[], earlier_passes_now_refused=[]))
            item["runs"].append(dict(run_id=run["run_id"], status=graded["status"]))
            if graded["refused"]:
                item["status"] = "refused"
                if run["was_accepted"]:
                    item["earlier_passes_now_refused"].append(run["run_id"])
            elif graded["status"] == native.ONLY_NEW and item["status"] == "accepted":
                item["status"] = native.ONLY_NEW
    return result


def confirm(group, item, first, second, permission):
    """Section 10.2 (b) for one refused build. second: every listed confirmation run of this build."""
    name, outcomes = item["component"], []
    allowed = permission or name != "training"
    for run in first:
        if groups(run["request"], "first").get(name) != group or not run["graded"][name]["refused"]:
            continue
        if not second:
            outcomes.append(rules.confirm(run["graded"][name], first_binary=run["binary"], permission=allowed))
            continue
        for other in second:
            valid = other["graded"] is not None
            # An invalid second campaign gives no result, and that alone keeps the refusal.
            # A confirmation run counts as a whole: a refusal of its other component is a refusal too.
            result = (next((item for item in other["graded"].values() if item["refused"]), other["graded"][name])
                      if valid else run["graded"][name])
            outcomes.append(rules.confirm(
                run["graded"][name], result, first_binary=run["binary"], second_binary=other["binary"], campaign_valid=valid,
                sealed_before_run=valid and instant(other["sealed_at"][name]) < instant(other["started_at"]),
                attempts=len(second), permission=allowed))
    status = ("refused" if any(outcome["status"] == "refused" for outcome in outcomes) else outcomes[0]["status"])
    return dict(status=status, reasons=sorted({reason for outcome in outcomes for reason in outcome["reasons"]}))


def decide(first, second, permission):
    """The published status of every listed build and backend."""
    result, used = summarize(first), set()
    for group, item in result.items():
        chosen = [run for run in second if groups(run["request"], "first").get(item["component"]) == group]
        if item["status"] == "refused":
            used.update(run["run_id"] for run in chosen)
            item["confirmation"] = confirm(group, item, first, chosen, permission)
            item["status"] = item["confirmation"]["status"]
    if used != {run["run_id"] for run in second}:
        raise ValueError("a confirmation needs a listed build that was refused")
    return result


def grade(path, output, draft_snapshot=None):
    value, first_commit = committed(path)
    head = git(bf16.ROOT, "rev-parse", "HEAD")
    require_complete(value, native_runs(value["source_sha"]))
    output.mkdir()
    results = dict(runs=[], confirmations=[])
    for section, which in (("runs", "first"), ("confirmations", "second")):
        for entry in value[section]:
            coordinate = entry["retained"]
            run = dict(run_id=coordinate["run_id"], retained=coordinate, binary=entry["executable_sha256"], graded=None,
                       started_at=started_at(coordinate))
            with tempfile.TemporaryDirectory() as temporary:
                try:
                    run.update(grade_run(entry, Path(temporary), head, which, draft_snapshot))
                except sealed.InvalidRule as error:
                    # Without a valid first campaign v3 does not apply, so such a run does not belong in the list.
                    if which == "first":
                        raise
                    run["campaign_invalid"] = str(error)
                    run["request"] = quant.read_json(Path(temporary) / "retained/plan.json")["request"]
            results[section].append(run)
    builds = decide(results["runs"], results["confirmations"], permission_recorded(first_commit))
    report = dict(schema="glimmer-pass-rules-native-report-v1", list_commit=first_commit, graded_at=head,
                  list_sha256=quant.file_digest(path), source_sha=value["source_sha"], builds=builds, **results)
    write(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    entry = commands.add_parser("describe", help="print the list entry of one run, without any score")
    entry.add_argument("--retained", required=True, type=json.loads, help="diagnostic or accepted proof artifact coordinate (JSON)")
    entry.add_argument("--limits", required=True, type=json.loads, help="v3 limits coordinates by component (JSON)")
    run = commands.add_parser("grade", help="grade the committed list once")
    run.add_argument("--list", required=True, type=Path)
    run.add_argument("--output", required=True, type=Path, help="new folder for report.json")
    run.add_argument("--draft-snapshot", type=Path, help="original draft snapshot, for runs that kept no selector codebook rows")
    args = parser.parse_args()
    if args.command == "describe":
        with tempfile.TemporaryDirectory() as temporary:
            print(json.dumps(describe(args.retained, args.limits, Path(temporary)), indent=2, sort_keys=True))
    else:
        report = grade(args.list, args.output, args.draft_snapshot)
        for group, item in report["builds"].items():
            print(f"{group}: {item['status']}")


if __name__ == "__main__":
    main()
