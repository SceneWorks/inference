#!/usr/bin/env python3
"""Grade a committed list of native Glimmer runs with the v3 pass rules (SW-7687). Runs no model.

The list has one fixed path, docs/evidence/glimmer/pass_rules_native_runs.json. `describe` prints the entry of one run
without any score. Commit the list, then run `grade` once, and commit its outcomes.json as pass_rules_native_outcomes.json
beside the list. A refused run may add one entry under `confirmations`. The first entries must never change afterwards.
After a fix (section 10.2 a) the same file lists the runs at a later commit, and the report names the earlier list.
Sections 10.1 and 10.2 of crates/llm/testdata/glimmer/pass_rules_v3.md define the order and the outcomes.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci import glimmer_app_build as app_build
from scripts.ci import glimmer_native as controller, glimmer_native_misses as misses, glimmer_pass_rules as rules
from scripts.ci import glimmer_pass_rules_artifact as sealed, glimmer_pass_rules_build as build, glimmer_pass_rules_native as native
from scripts.ci import glimmer_pass_rules_outcomes as outcomes
from scripts.ci import glimmer_quant_reference_artifact as quant, glimmer_reference_artifact as bf16
from scripts.ci import glimmer_second_inputs as inputs, glimmer_training_artifact as training
from scripts.ci.sensenova_loop_assets import write

SCHEMA = "glimmer-pass-rules-native-list-v1"
KINDS = ("glimmer-draft-native", "glimmer-adapter-native", native.TRAINING)
FIELDS = {"schema", "source_sha", "second_inputs", "runs", "incomplete", "confirmations"}
ENTRY = {"retained", "executable_sha256", "outputs", "limits"}
EXCUSE = {"retained", "reason"}
CONFIRM_FACTOR = 1.5
OTHER_KERNELS = "only one of the two runs had the kernels of an older Mac"
# Section 10.2 fixes these. The list repeats them, so they are committed before any grading.
SECOND_INPUTS = dict(training=inputs.TRAINING_SHA256, adapter=inputs.ADAPTER_SHA256,
                     draft=dict(anchors=inputs.ANCHORS, tap=inputs.TAP_FORMULA))
REPEAT = "the FP32 half, the dtype record or the RoPE tables are missing, so the run must be repeated"


# --- The committed list --------------------------------------------------------------------------------------------


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def coordinate_key(entry):
    return entry["retained"]["run_id"], entry["retained"]["run_attempt"]


def committed(root=bf16.ROOT, name=outcomes.LIST):
    """(the list at HEAD, the commit that first listed runs of its source, the sources of all earlier lists)."""
    path = root / name
    if (not path.is_file() or subprocess.run(["git", "diff", "--quiet", "HEAD", "--", name], cwd=root).returncode
            or not git(root, "ls-files", "--", name)):
        raise ValueError(f"commit the list of native runs in {name} before grading (section 10.1)")
    value, original, earlier = json.loads(path.read_bytes()), None, []
    if set(value) != FIELDS or value["schema"] != SCHEMA or value["second_inputs"] != SECOND_INPUTS or not value["runs"]:
        raise ValueError("the list needs its runs and the exact second inputs of section 10.2")
    for commit in git(root, "log", "--full-history", "--topo-order", "--reverse", "--format=%H", "--", name).splitlines():
        shown = subprocess.run(["git", "show", f"{commit}:{name}"], cwd=root, capture_output=True)
        if shown.returncode:
            raise ValueError("somebody deleted the list, so its first runs can no longer be proved")
        old = json.loads(shown.stdout)
        if old["source_sha"] != value["source_sha"]:
            earlier += [old["source_sha"]] if old["source_sha"] not in earlier else []
        elif original is None:
            first, original = commit, old
    if original["confirmations"] or any(value[key] != original[key] for key in FIELDS - {"confirmations"}):
        raise ValueError("the first runs of the list changed after its commit")
    for source in earlier:
        # Only a fix opens a new list (section 10.2 a), so its runs come from a later commit.
        if not outcomes.ancestor(source, value["source_sha"], root):
            raise ValueError("a new list needs runs of a commit after those of every earlier list")
    entries = [*value["runs"], *value["confirmations"]]
    if any(set(entry) != ENTRY for entry in entries) or any(
            not isinstance(entry, dict) or set(entry) != EXCUSE or not str(entry["reason"]).strip() for entry in value["incomplete"]):
        raise ValueError(f"a list entry needs exactly {', '.join(sorted(ENTRY))}, and an excuse needs {', '.join(sorted(EXCUSE))}")
    keys = [coordinate_key(entry) for entry in (*entries, *value["incomplete"])]
    if len(keys) != len(set(keys)):
        raise ValueError("the list names one run twice")
    return value, first, earlier


def permission_recorded(first, root=bf16.ROOT):
    """The owner's permission for the second training input, recorded no later than the list itself."""
    try:
        inputs.permission(root)
    except inputs.PermissionMissing:
        return False
    show = subprocess.run(["git", "show", f"{first}:{inputs.PERMISSION}"], cwd=root, capture_output=True)
    return show.returncode == 0 and show.stdout == (root / inputs.PERMISSION).read_bytes()


def native_runs(source):
    """(run, attempt) of every completed manual run at one commit that left native draft, adapter or training rows."""
    prefixes = [f"{kind}-diagnostic-{source}-" for kind in KINDS]
    prefixes += [f"{misses.ACCEPTED[kind]}-{source}-" for kind in KINDS if kind in misses.ACCEPTED]
    pattern, found, page = re.compile("(?:" + "|".join(map(re.escape, prefixes)) + r")(\d+)-(\d+)"), set(), 1
    while True:
        listed = bf16.api(f"workflows/real-weights.yml/runs?event=workflow_dispatch&head_sha={source}&per_page=20&page={page}")
        for run in listed["workflow_runs"]:
            names = [item["name"] for item in bf16.api(f"runs/{run['id']}/artifacts?per_page=100")["artifacts"]]
            if run["status"] == "completed":
                found |= {tuple(map(int, match.groups())) for match in map(pattern.fullmatch, names) if match}
        if len(listed["workflow_runs"]) < 20:
            return found
        page += 1


def require_complete(value, found):
    """All complete runs at the chosen commit are listed. The others need an excuse, which `excuse` then proves."""
    listed = {coordinate_key(entry) for entry in (*value["runs"], *value["confirmations"], *value["incomplete"])}
    missing = sorted(found - listed)
    if missing:
        raise ValueError(f"the list omits native runs at the graded commit (run, attempt): {missing}")


def excuse(entry, source, work):
    """The published excuse of one run that is not graded. Only rows that fail their own verification excuse it."""
    coordinate, problem = entry["retained"], None
    if coordinate["source_sha"] != source:
        raise ValueError("an excused run belongs to another source")
    # A failed transfer or an expired artifact proves nothing about the rows, so it raises here.
    kind, _, _ = misses.download(coordinate, work / "retained")
    try:
        misses.verify_retained(work / "retained", coordinate)
        if kind == native.TRAINING and {path.name for path in (work / "retained/rows").iterdir()} != native.TRAINING_FILES:
            problem = REPEAT
    except (ValueError, KeyError, TypeError, OSError) as error:
        problem = f"{type(error).__name__}: {error}"
    if problem is None:
        raise ValueError(f"run {coordinate['run_id']} kept complete rows, so it must be graded: {entry['reason']}")
    return dict(retained=coordinate, reason=entry["reason"], observed_failure=problem)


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
    # An invalid first campaign leaves its component ungraded. An invalid second one gives no confirmation at all.
    bind = native.bind_or_name if which == "first" else native.bind
    bound = {name: bind(name, request, coordinate, work / "limits" / name, head, which) for name, coordinate in entry["limits"].items()}
    if record["kind"] == native.TRAINING and native.invalid(bound["training"]):
        # The old rule decided in the job itself or decides there. This list holds no v2 limits for it.
        graded = dict(training=native.not_graded("training", bound["training"], None))
    elif record["kind"] == native.TRAINING:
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
                sealed_at={name: item.get("completed_at") for name, item in bound.items()}, build_inputs=record.get("build_inputs"))


def started_at(coordinate):
    return bf16.api(f"runs/{coordinate['run_id']}/attempts/{coordinate['run_attempt']}")["run_started_at"]


def instant(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def may_confirm(first):
    """Reasons why a refusal cannot go to the second input. An empty list allows one confirmation.

    first: dict(comparison=grade(...), others={check: refused}) where others are the checks without a T.
    """
    comparison = first["comparison"]
    if not comparison["refused"] and not any(first["others"].values()):
        return ["the first result was not refused"]
    blocked = [f"{name} has no T, so sampling cannot explain it" for name, refused in first["others"].items() if refused]
    blocked += [f"refused outright: {reason}" for reason in comparison["reasons"]]
    blocked += [f"exact unit changed: {name}" for name in comparison["exact_units_changed"]]
    for name in comparison["exceeded"]:
        value, limit = comparison["scores"][name]["value"], comparison["limits"][name]
        if value == "infinite" or value > CONFIRM_FACTOR * limit:
            blocked.append(f"{name} is above {CONFIRM_FACTOR} times its limit")
    return blocked


def confirmation(first, second=None, *, first_build, second_build=None, campaign_valid=None, sealed_before_run=None,
                 attempts=1, permission=True):
    """The published status of a refused build after section 10.2. A refusal stands unless every condition holds."""
    blocked = may_confirm(first)
    if not blocked and not permission:
        blocked = ["the owner's permission for the second training input is not recorded"]
    if blocked:
        return dict(status="refused", reasons=blocked)
    if second is None:
        return dict(status="refused, may be confirmed once", reasons=[])
    if attempts != 1:
        blocked.append("a build and backend has one confirmation")
    blocked += build.differences(first_build, second_build)
    if campaign_valid is not True:
        blocked.append("the second campaign failed its own validation")
    if sealed_before_run is not True:
        blocked.append("the second limits were not sealed before the native run")
    if second["comparison"]["refused"] or any(second["others"].values()):
        blocked.append("the second result is refused, which is final")
    return dict(status="refused" if blocked else "refused, then confirmed", reasons=blocked)


# --- The outcome of every build ------------------------------------------------------------------------------------


def summarize(first):
    """The status of each build and backend before any confirmation. One refused run refuses it."""
    rank = {status: index for index, status in enumerate(("accepted", native.ONLY_NEW, native.NOT_GRADED, "refused"))}
    result = {}
    for run in first:
        for name, group in native.groups(run["request"]).items():
            graded = run["graded"][name]
            item = result.setdefault(group, dict(component=name, status="accepted", runs=[], earlier_passes_now_refused=[]))
            item["runs"].append(dict(run_id=run["run_id"], status=graded["status"]))
            item["status"] = max(item["status"], graded["status"], key=rank.__getitem__)
            if graded["refused"] and run["was_accepted"]:
                item["earlier_passes_now_refused"].append(run["run_id"])
    return result


def confirm(group, item, first, second, permission):
    """Section 10.2 (b) for one refused build. second: every listed confirmation run of this build."""
    name, found = item["component"], []
    allowed = permission or name != "training"
    for run in first:
        if native.groups(run["request"]).get(name) != group or not run["graded"][name]["refused"]:
            continue
        if not second:
            found.append(confirmation(run["graded"][name], first_build=run["build_inputs"], permission=allowed))
            continue
        for other in second:
            valid = other["graded"] is not None
            # An invalid second campaign gives no result, and that alone keeps the refusal.
            # A confirmation run counts as a whole: a refusal of its other component is a refusal too.
            result = (next((item for item in other["graded"].values() if item["refused"]), other["graded"][name])
                      if valid else run["graded"][name])
            outcome = confirmation(
                run["graded"][name], result, first_build=run["build_inputs"], second_build=other["build_inputs"], campaign_valid=valid,
                sealed_before_run=valid and instant(other["sealed_at"][name]) < instant(other["started_at"]),
                attempts=len(second), permission=allowed)
            # The build inputs do not name the kernels: both runs start the same binary.
            if app_build.requested(run["request"]) != app_build.requested(other["request"]):
                outcome = dict(status="refused", reasons=[*outcome["reasons"], OTHER_KERNELS])
            found.append(outcome)
    status = ("refused" if any(outcome["status"] == "refused" for outcome in found) else found[0]["status"])
    return dict(status=status, reasons=sorted({reason for outcome in found for reason in outcome["reasons"]}),
                runs=[run["run_id"] for run in second])


def decide(first, second, permission):
    """The published status of every listed build and backend."""
    result, used = summarize(first), set()
    for group, item in result.items():
        chosen = [run for run in second if native.groups(run["request"]).get(item["component"]) == group]
        if item["status"] == "refused":
            used.update(run["run_id"] for run in chosen)
            item["confirmation"] = confirm(group, item, first, chosen, permission)
            item["status"] = item["confirmation"]["status"]
    if used != {run["run_id"] for run in second}:
        raise ValueError("a confirmation needs a listed build that was refused")
    return result


def honor(builds, value, root=bf16.ROOT):
    """Refusals outside this list stand too. Returns every refusal known so far."""
    previous, _ = outcomes.committed(root)
    listed = {entry["retained"]["run_id"] for entry in (*value["runs"], *value["confirmations"])}
    known = previous["refused"] + outcomes.published({entry["run_id"] for entry in previous["refused"]})
    other = [entry for entry in known if entry["run_id"] not in listed]
    for group, item in builds.items():
        try:
            closed = outcomes.standing([group], value["source_sha"], other, previous, root)[group]
        except outcomes.Stands as error:
            item.update(status="refused", earlier_refusal=str(error))
        else:
            if closed and item["status"] in ("accepted", native.ONLY_NEW):
                item["status"] = native.CONFIRMED
    return previous, other


def next_outcomes(builds, value, list_sha256, previous, other, root=bf16.ROOT):
    """The outcomes file to commit after this grading. It keeps every earlier refusal, fix and confirmation."""
    sha, runs = outcomes.code(value["source_sha"], root), {entry["retained"]["run_id"]: entry["retained"] for entry in value["runs"]}
    refused, confirmed, seen = [], list(previous["confirmed"]), set()
    for group, item in builds.items():
        ids = [run["run_id"] for run in item["runs"] if run["status"] == "refused"]
        refused += [dict(group=group, source_sha=value["source_sha"], code_sha256=sha, run_id=run, run_attempt=runs[run]["run_attempt"])
                    for run in ids]
        if ids and item.get("confirmation", {}).get("status") == native.CONFIRMED:
            closing = dict(group=group, runs=ids, confirmation_runs=item["confirmation"]["runs"])
            confirmed += [closing] if closing not in confirmed else []
    unique = [entry for entry in [*other, *refused] if not ((key := (entry["group"], entry["run_id"])) in seen or seen.add(key))]
    return dict(schema=outcomes.SCHEMA, list_sha256=list_sha256, refused=unique, fixed=previous["fixed"], confirmed=confirmed)


def grade(output, draft_snapshot=None):
    value, first_commit, earlier = committed()
    head = git(bf16.ROOT, "rev-parse", "HEAD")
    require_complete(value, native_runs(value["source_sha"]))
    output.mkdir()
    results = dict(runs=[], confirmations=[], incomplete=[])
    for entry in value["incomplete"]:
        with tempfile.TemporaryDirectory() as temporary:
            results["incomplete"].append(excuse(entry, value["source_sha"], Path(temporary)))
    for section, which in (("runs", "first"), ("confirmations", "second")):
        for entry in value[section]:
            coordinate = entry["retained"]
            run = dict(run_id=coordinate["run_id"], retained=coordinate, binary=entry["executable_sha256"], build_inputs=None, graded=None,
                       started_at=started_at(coordinate))
            with tempfile.TemporaryDirectory() as temporary:
                try:
                    run.update(grade_run(entry, Path(temporary), head, which, draft_snapshot))
                except sealed.InvalidRule as error:
                    # Only a second campaign gets here. Its refusal stands.
                    run["campaign_invalid"] = str(error)
                    run["request"] = quant.read_json(Path(temporary) / "retained/plan.json")["request"]
            results[section].append(run)
    builds = decide(results["runs"], results["confirmations"], permission_recorded(first_commit))
    previous, other = honor(builds, value)
    listed = quant.file_digest(bf16.ROOT / outcomes.LIST)
    report = dict(schema="glimmer-pass-rules-native-report-v2", list_commit=first_commit, graded_at=head, list_sha256=listed,
                  source_sha=value["source_sha"], earlier_lists=earlier, builds=builds, **results)
    write(output / "report.json", report)
    write(output / "outcomes.json", next_outcomes(builds, value, listed, previous, other))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    entry = commands.add_parser("describe", help="print the list entry of one run, without any score")
    entry.add_argument("--retained", required=True, type=json.loads, help="diagnostic or accepted proof artifact coordinate (JSON)")
    entry.add_argument("--limits", required=True, type=json.loads, help="v3 limits coordinates by component (JSON)")
    run = commands.add_parser("grade", help="grade the committed list once")
    run.add_argument("--output", required=True, type=Path, help="new folder for report.json and outcomes.json")
    run.add_argument("--draft-snapshot", type=Path, help="original draft snapshot, for runs that kept no selector codebook rows")
    args = parser.parse_args()
    if args.command == "describe":
        with tempfile.TemporaryDirectory() as temporary:
            print(json.dumps(describe(args.retained, args.limits, Path(temporary)), indent=2, sort_keys=True))
    else:
        report = grade(args.output, args.draft_snapshot)
        for group, item in report["builds"].items():
            print(f"{group}: {item['status']}")


if __name__ == "__main__":
    main()
