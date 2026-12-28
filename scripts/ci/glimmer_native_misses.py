#!/usr/bin/env python3
"""List every limit miss of a rejected native proof, keep its raw rows, and regrade them later (SW-7687).

Regrading also reads the raw rows of an accepted proof. Nothing here accepts or rejects a run.
The frozen verifiers decide first; this module only explains or reports. The Candle W4A8 proofs
also refuse the vision entries of its table (glimmer_quant_native.py).
"""
from __future__ import annotations

import argparse
import ast
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.ci import glimmer_draft_reference_artifact as draft, glimmer_quant_reference_artifact as quant
from scripts.ci import glimmer_reference_artifact as bf16, glimmer_training_artifact as training
from scripts.ci import glimmer_variants_artifact as variants
from scripts.ci.sensenova_loop_assets import write
from scripts.media_campaign_supervisor import canonical

SCHEMA = "glimmer-native-misses-v1"
# What the Candle W4A8 proofs grade with.
SOURCES = ("scripts/ci/glimmer_native_misses.py", "scripts/ci/glimmer_variants_artifact.py")
MIB = 1024**2
# Raw rows plus the child receipt of one rejected run.
MAX_BYTES = {"glimmer-quant-native": 64 * MIB, "glimmer-draft-native": 384 * MIB,
             "glimmer-adapter-native": 384 * MIB, "glimmer-native-training": 48 * MIB, "glimmer-bf16-native": 64 * MIB}
MAX_METADATA = 32 * MIB
# The selector codebook rows of a draft proof. Section 5.2 of pass_rules_v3.md recomputes its table from them.
PACKET = "selector-codebooks.json"
# Artifact names of accepted proofs that contain their raw rows. Accepted numerical
# training publishes digests only, so it needs a new run.
ACCEPTED = {"glimmer-quant-native": "glimmer-quant-native", "glimmer-draft-native": "glimmer-draft",
            "glimmer-adapter-native": "glimmer-adapter", "glimmer-bf16-native": "glimmer-bf16-native"}


def miss(case, matrix, row, metric, value, limits, **details):
    """One value beyond at least one version of its limit."""
    return dict(case=case, matrix=matrix, row=row, metric=metric, value=value, limits=limits,
                rejected_by=[version for version, limit in limits.items() if value > limit], **details)


def target(label, observed, primary, shadow, shape, logits, bound):
    """Every row of one target matrix beyond its reference limit."""
    if observed.stat().st_size != 4 * math.prod(shape):
        raise ValueError("wrong native matrix byte length")
    case, _, key = label.rpartition(".")
    table = []
    v1, top, margins, _ = quant.analyze_matrix(primary, shadow, shape, None, [] if logits else None)
    limits = dict(v1=v1)
    if bound is not None:
        limits["v2"] = dict(zip(quant.METRICS, bound["report"]["matrices"][label]["limits"]["v2"], strict=True))
    with primary.open("rb") as reference, observed.open("rb") as native:
        for index in range(shape[0]):
            expected, actual = quant.row(reference, shape[1]), quant.row(native, shape[1])
            for metric, value in zip(quant.METRICS, quant.distances(expected, actual)[0], strict=True):
                bounds = {version: limit[metric] for version, limit in limits.items()}
                if any(value > limit for limit in bounds.values()):
                    table.append(miss(case, key, index, metric, value, bounds))
            if logits:
                best = max(range(shape[1]), key=lambda i: (actual[i], -i))
                # The reference token is fixed only when its margin exceeds twice the limit.
                bounds = {version: 2 * limit["max_abs"] for version, limit in limits.items()}
                if best != top[index] and any(margins[index] > limit for limit in bounds.values()):
                    table.append(miss(case, key, index, "top_id_margin", margins[index], bounds,
                                      observed_id=best, reference_id=top[index]))
    return table


def bf16_rows(output, sealed, bound):
    """Every row of the standalone BF16 cases, synthetic ones included. native.json names missing matrices."""
    table = []
    for label, matrix in variants.matrices(bound["request"]).items():
        observed = output / f"{label}.native.f32le"
        if observed.exists():
            table += target(label, observed, sealed / matrix["primary"], sealed / matrix["shadow"], matrix["shape"],
                            matrix["logits"], bound)
    return table


def forward(output, prefix, sealed, roles, bound, *, taps=True, q8=None):
    """Every row of every target matrix beyond its reference limit. Invalid rows raise at once.

    q8 names the BF16 folder, its file role, and whether hidden-state taps have a BF16 pair.
    """
    table = []
    for case in quant.cases():
        for key, shape in quant.matrix_shapes(case).items():
            tap = key.startswith("tap")
            if tap and not taps:
                continue
            label = f"{case['name']}.{key}"
            observed = output / f"{prefix}{label}.native.f32le"
            primary, shadow = (sealed / f"{label}.{role}.f32le" for role in roles)
            forced = case["forced_ids"] if key == "logits" else None
            table += target(label, observed, primary, shadow, shape, forced is not None, bound)
            if q8 is not None and (q8[2] or not tap):
                values = quant.analyze_matrix(observed, shadow, shape, q8[0] / f"{label}.{q8[1]}.f32le", forced)[3]
                for metric, limit in quant.fmt.Q8_FIDELITY.items():
                    if metric in values and values[metric] > limit:
                        table.append(miss(case["name"], key, None, "bf16_fidelity." + metric, values[metric],
                                          dict.fromkeys(("v1",) if bound is None else ("v1", "v2"), limit)))
    return table


class Row:
    """One matrix row that the frozen whole-matrix comparison can open like a file."""

    def __init__(self, data):
        self.data = data

    def stat(self):
        return SimpleNamespace(st_size=len(self.data))

    def open(self, _mode):
        return io.BytesIO(self.data)


def fixed(case, matrix, reference, observed, shape, key):
    """Rows beyond the fixed draft limits, which v2 does not change."""
    limits, table = draft.fmt.limits_for(key), []
    if any(path.stat().st_size != 4 * math.prod(shape) for path in (reference, observed)):
        raise ValueError("wrong native draft matrix byte length")
    with reference.open("rb") as a, observed.open("rb") as b:
        for index in range(shape[0]):
            try:
                draft.compare_native_matrix(*(Row(stream.read(4 * shape[1])) for stream in (a, b)), [1, shape[1]], key)
            except ValueError as error:
                prefix = f"native DFlash2 {key} exceeds frozen numerical acceptance: "
                if not str(error).startswith(prefix):
                    raise
                table += [miss(case, matrix, index, metric, value, dict(fixed=limits[metric]))
                          for metric, value in ast.literal_eval(str(error)[len(prefix):]).items() if value > limits[metric]]
    return table


def draft_rows(reference, output):
    return [entry for case in draft.fmt.CASES for key, shape in draft.fmt.matrix_shapes(case).items()
            if draft.fmt.limits_for(key) is not None
            for entry in fixed(case["name"], "draft." + key, reference / draft.matrix_file(case, key),
                               output / draft.matrix_file(case, key), shape, key)]


def training_rows(sealed, data, bound):
    """Every rejected logit row, factor and scalar of the numerical training case."""
    primary, shadow = (training.decode((sealed / f"{role}.f32le").read_bytes()) for role in training.spec.ROLES)
    units = measure = variants.measure_training(primary, shadow, {})
    if bound is not None:
        units = bound["report"]["units"]
    versions = ("v1",) if bound is None else ("v1", "v2")
    table = []
    for key, record in variants.grade_training(primary, training.decode(data), units).items():
        if all(record[version]["accepted"] for version in versions):
            continue
        name, _, index = key.partition("[")
        row = int(index[:-1]) if index else 0
        limits = {"v1": measure[key]["limits"]["v1"], **({} if bound is None else {"v2": units[key]["limits"]["v2"]})}
        if record["errors"] is None:
            table.append(dict(case=name.split(".")[0], matrix=name, row=row, metric="undefined_norm", value=None,
                              limits=dict.fromkeys(versions), rejected_by=list(versions)))
            continue
        metrics = quant.METRICS if len(record["errors"]) == 3 else ("scalar_abs",)
        for position, (metric, value) in enumerate(zip(metrics, record["errors"], strict=True)):
            bounds = {version: limit[position] for version, limit in limits.items()}
            if metric == "cosine_distance":
                # The frozen comparison also rejects every distance of one or more.
                bounds = {version: min(limit, math.nextafter(1, 0)) for version, limit in bounds.items()}
            if any(value > limit for limit in bounds.values()):
                table.append(miss(name.split(".")[0], name, row, metric, value, bounds))
    return table


def explain(error, collect):
    """Attach the full table to a rejection. The rejection itself never changes."""
    try:
        error.limit_misses = collect()
    except Exception as problem:
        # Nonfinite or changed rows are invalid evidence. They fail without a table or retained rows.
        error.limit_problem = type(problem).__name__
        error.add_note(f"Limit misses unavailable: {type(problem).__name__}: {problem}")


def files_of(root):
    result = {}
    for path in sorted(root.iterdir()):
        if (path.is_symlink() or getattr(path, "is_junction", lambda: False)() or not path.is_file()
                or path.stat().st_nlink != 1):
            raise ValueError("unsafe native row entry")
        result["rows/" + path.name] = path
    return result


def retain(error, folder, rows, document, run, attempt, *, executable_sha256=None, packet=None, build_inputs=None):
    """Write the miss table and the verified raw rows of one rejected run. Never masks the rejection.

    A run recorded for the v3 pass rules is retained the same way. Its table is empty because nobody graded it.
    """
    table = getattr(error, "limit_misses", None)
    if table is None:
        if hasattr(error, "limit_problem"):
            print(json.dumps(dict(accepted=False, limit_misses_unavailable=error.limit_problem)), file=sys.stderr, flush=True)
        return
    try:
        folder.mkdir(parents=True, exist_ok=True)
        request = document["request"]
        kind = request["selection"]
        entries = files_of(rows)
        size = sum(path.stat().st_size for path in entries.values())
        kept = size <= MAX_BYTES[kind]
        # Timings and draft counts stay readable even when the rows exceed the cap.
        details = {} if kind == "glimmer-native-training" else dict(
            generation=quant.read_json(entries["rows/native.json"])["generation"])
        if executable_sha256 is not None:
            details["executable_sha256"] = executable_sha256
        if build_inputs is not None:
            details["build_inputs"] = build_inputs
        if getattr(error, "recorded_only", False):
            details["recorded_only"] = True
        if hasattr(error, "pass_rules"):
            details["pass_rules"] = error.pass_rules
        (folder / "plan.json").write_bytes(canonical(document))
        files = {"plan.json": quant.file_digest(folder / "plan.json")}
        if kept:
            (folder / "rows").mkdir()
            for name, path in entries.items():
                shutil.copyfile(path, folder / name)
                files[name] = quant.file_digest(folder / name)
            if packet is not None:
                shutil.copyfile(packet, folder / PACKET)
                files[PACKET] = quant.file_digest(folder / PACKET)
            check_rows(kind, folder)
        write(folder / "misses.json", dict(
            schema=SCHEMA, accepted=False, kind=kind, source_sha=request["source_sha"], run_id=run, run_attempt=attempt,
            failure=str(error), misses=table, rows=dict(retained=kept, bytes=size, cap=MAX_BYTES[kind]), files=files, **details))
        print(json.dumps(dict(accepted=False, limit_misses=len(table), rows_retained=kept,
                              matrices=len({(entry["case"], entry["matrix"]) for entry in table}))), file=sys.stderr, flush=True)
    except Exception as problem:
        print(json.dumps(dict(accepted=False, rows_not_retained=type(problem).__name__)), file=sys.stderr, flush=True)
        error.add_note(f"Rejected rows not retained: {type(problem).__name__}: {problem}")


def check_rows(kind, root):
    """The raw rows are exactly those the completed native body sealed in its child receipt."""
    if kind == "glimmer-native-training":
        if (root / "rows/fp32.json").exists():
            from scripts.ci import glimmer_pass_rules_native as pass_rules
            pass_rules.check_training_rows(root / "rows")
            return
        if ({path.name for path in (root / "rows").iterdir()} != {"native.f32le", "receipt.json"}
                or quant.read_json(root / "rows/receipt.json")["details"] != dict(native=quant.file_digest(root / "rows/native.f32le"))):
            raise ValueError("retained training rows differ from their child receipt")
        return
    records = quant.read_json(root / "rows/native.json")["rows"]
    if {path.name for path in (root / "rows").iterdir()} != {*records, "native.json"}:
        raise ValueError("retained native rows are incomplete")
    for name, record in records.items():
        path = root / "rows" / name
        if (quant.file_digest(path) != record["sha256"]
                or name.endswith("32le") and path.stat().st_size != 4 * math.prod(record["shape"])):
            raise ValueError("retained native row hash or shape differs: " + name)


def accepted_record(root):
    """An accepted proof as a retained record. Its receipt seals the same plan and rows.

    A completed proof that still needs its step or layer receipt keeps its misses and is reported as not accepted.
    """
    receipt = quant.read_json(root / "receipt.json")
    kind = receipt["request"]["selection"]
    replaced = "whole_model_limits" in receipt
    result = receipt["result"]["target"] if replaced and kind != "glimmer-quant-native" else receipt.get("result")
    if receipt["accepted"] is not (not replaced) or kind not in ACCEPTED:
        raise ValueError("this receipt is not an accepted native proof with raw rows")
    files = {name: sha for name, sha in receipt["files"].items() if name in ("plan.json", PACKET) or name.startswith("rows/")}
    return dict(schema=SCHEMA, accepted=True, kind=kind, source_sha=receipt["source"]["revision"], run_id=receipt["run_id"],
                run_attempt=receipt["run_attempt"], failure=None,
                misses=result["whole_model_misses"] if replaced else None, rows=dict(retained=True), files=files,
                executable_sha256=receipt.get("executable_sha256"),
                generation=quant.read_json(root / "rows/native.json")["generation"])


def verify_retained(root, coordinate):
    """Bind retained rows to their source, run and row hashes."""
    accepted = not (root / "misses.json").exists()
    record = accepted_record(root) if accepted else quant.read_json(root / "misses.json")
    document = quant.read_json(root / "plan.json")
    kind = record["kind"]
    expected = dict(schema=SCHEMA, accepted=accepted, source_sha=coordinate["source_sha"], run_id=coordinate["run_id"],
                    run_attempt=coordinate["run_attempt"])
    if (any(record[key] != value for key, value in expected.items()) or record["accepted"] is not accepted or kind not in MAX_BYTES
            or document["request"]["selection"] != kind or document["request"]["source_sha"] != coordinate["source_sha"]
            or document["source"]["revision"] != coordinate["source_sha"]):
        raise ValueError("retained rows belong to another source, run or proof")
    if record["rows"]["retained"] is not True:
        raise ValueError("this rejected run kept no raw rows")
    paths = {"plan.json": root / "plan.json", **files_of(root / "rows")}
    if (root / PACKET).exists():
        paths[PACKET] = root / PACKET
    if (record["files"] != {name: quant.file_digest(path) for name, path in paths.items()}
            or sum(path.stat().st_size for name, path in paths.items() if name.startswith("rows/")) > MAX_BYTES[kind]):
        raise ValueError("retained row bytes changed")
    check_rows(kind, root)
    child = quant.read_json(root / "rows" / ("receipt.json" if kind == "glimmer-native-training" else "native.json"))
    if kind == "glimmer-native-training":
        if child["source"] != coordinate["source_sha"] or child["mode"] != "numerical":
            raise ValueError("retained child receipt belongs to another run")
    elif (record["generation"] != child["generation"] or child["plan_sha256"] != record["files"]["plan.json"] or child["request"] != document["request"]
          or child["source"] != document["source"]):
        raise ValueError("retained child receipt belongs to another plan")
    return record, document, child


def rejections(misses):
    """The recorded values and their unchanged limits, without any v2 field."""
    return [dict({key: value for key, value in entry.items() if key not in ("limits", "rejected_by")},
                 limit=entry["limits"][version]) for entry in misses
            for version in ("v1", "fixed") if version in entry["rejected_by"]]


def missed(table, version):
    return sum(bool({version, "fixed"} & set(entry["rejected_by"])) for entry in table)


def pass_rules_decided(document):
    """Sealed v3 limits accepted this proof, so the fixed draft limits did not decide it."""
    return bool((document["request"].get("pass_rules") or {}).get("limits"))


def regrade(root, coordinate, collect, bound):
    """Report a run under v2 limits. Its own acceptance or rejection stays whatever this finds."""
    from scripts.ci import glimmer_adapted_q8 as adapted_q8
    record, document, _ = verify_retained(root, coordinate)
    table = collect()
    pending = record["accepted"] and record["misses"] is not None
    # A pending proof with an adapter waits for the layer check, which replaces the witness comparison too. It lists every miss.
    layered = pending and document["request"].get("adapter_origin") is not None
    if pending or not record["accepted"] and not record.get("recorded_only"):
        # A completed proof lists its whole-model misses. The draft limits decided it like any other.
        found = [entry for entry in table if "fixed" not in entry["limits"]] if pending and not layered else table
        if not quant.equivalent(rejections(record["misses"]), rejections(found)):
            raise ValueError("the recorded misses do not follow from the retained rows")
    # The layer check does not see the draft model, so without v3 limits the fixed draft limits still decide.
    fixed_part = [entry for entry in table if entry["matrix"].startswith("draft.")] if layered else table
    # The MLX Q8 rule with an adapter records the native drift of the logits and taps from BF16 in two metrics, so these never
    # refused the run. A projection beyond them did, whichever whole-model limits the request names.
    adapted = document["request"].get("adapter_origin") is not None and adapted_q8.selected(document["request"])
    drift = {"bf16_fidelity." + name for name in adapted_q8.MOVED} if adapted else ()
    decided = [entry for entry in table if entry["metric"] not in drift or not adapted_q8.moved(entry["matrix"])]
    drifted = any(entry["metric"] in drift for entry in decided)
    if record["accepted"] and (drifted or missed(fixed_part, "fixed") and not pass_rules_decided(document)
                               or not pending and variants.FIELD not in document["request"] and missed(decided, "v1")):
        # Only a proof that named v2 limits can be accepted with a v1 miss.
        raise ValueError("the accepted proof does not follow from its retained rows")
    return dict(schema="glimmer-native-regrade-v1", report_only=True, run_accepted=record["accepted"] and not pending, retained=coordinate,
                original_failure=record["failure"], limits_receipt_sha256=bound["receipt_sha256"],
                missed=dict(v1=missed(table, "v1"), v2=missed(table, "v2")), misses=table)


def download(coordinate, root):
    """Fetch the diagnostic artifact of an exact failed manual run, or the proof of an accepted one."""
    variants.validate_coordinate(coordinate)
    source, run, attempt, aid = (coordinate[key] for key in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    actual, meta = bf16.api(f"runs/{run}/attempts/{attempt}"), bf16.api(f"artifacts/{aid}")
    names = {f"{kind}-diagnostic-{source}-{run}-{attempt}": (kind, "failure") for kind in MAX_BYTES}
    names |= {f"{prefix}-{source}-{run}-{attempt}": (kind, "success") for kind, prefix in ACCEPTED.items()}
    kind, conclusion = names.get(meta["name"], (None, None))
    if (kind is None or (actual["id"], actual["run_attempt"], actual["head_sha"], actual["event"], actual["path"], actual["status"],
                         actual["conclusion"]) != (run, attempt, source, "workflow_dispatch", variants_controller().CALLER,
                                                   "completed", conclusion)
            or actual["head_repository"]["full_name"].lower() != "sceneworks/inference" or meta["id"] != aid
            or meta["expired"] is not False or meta["workflow_run"]["id"] != run or meta["workflow_run"]["head_sha"] != source
            or meta["digest"] != "sha256:" + coordinate["artifact_sha256"]):
        raise ValueError("retained rows do not come from the exact manual run")
    path, cap = root.with_name(root.name + ".zip"), MAX_BYTES[kind] + MAX_METADATA
    if variants.download(aid, path, cap) != coordinate["artifact_sha256"]:
        raise ValueError("retained archive digest mismatch")
    root.mkdir()
    (root / "rows").mkdir()
    record = r"receipt\.json" if conclusion == "success" else r"misses\.json"
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist()
                   if re.fullmatch(record + r"|plan\.json|selector-codebooks\.json|(?:rows|proof|proof/00000)/[A-Za-z0-9_][A-Za-z0-9_.-]*", entry.filename)]
        if len(entries) != len({entry.filename for entry in entries}) or sum(entry.file_size for entry in entries) > cap:
            raise ValueError("unexpected retained archive contents")
        for entry in entries:
            # Only the standalone BF16 proof has the runner's evidence below proof/.
            archive.extract(entry, root)
        foreign = sorted(set(archive.namelist()) - {entry.filename for entry in entries})
    return kind, conclusion == "success", foreign


def variants_controller():
    from scripts.ci import glimmer_variants
    return glimmer_variants


def regrade_artifact(coordinate, limits, work):
    """Regrade one retained artifact with the references its own plan names. Runs no model."""
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=bf16.ROOT, text=True).strip()
    root = work / "retained"
    download(coordinate, root)
    record, document, child = verify_retained(root, coordinate)
    rows, kind = root / "rows", record["kind"]
    subprocess.run(["git", "merge-base", "--is-ancestor", coordinate["source_sha"], head], cwd=bf16.ROOT, check=True)
    # The references must still verify here, and the newer limits may postdate the rejected run.
    current = dict(document, source=dict(document["source"], revision=head),
                   request=document["request"] | {variants.FIELD: limits})
    request = current["request"]
    if kind == "glimmer-quant-native":
        from scripts.ci import glimmer_quant_native as controller
        quant_root, bf16_root = work / "quant-reference", work / "bf16-reference"
        bf16.fetch(request["bf16_reference"], bf16_root)
        quant.fetch(request["quant_reference"], quant_root, bf16_root, request["build"], request["mode"], head)
        found = controller.reference_binding(current, quant_root, bf16_root)
        sealed = {key: child[key] for key in found}
        bound = controller.fetch_limits(current, work / "limits", quant_root, bf16_root)
        collect = lambda: controller.limit_misses(document, rows, quant_root, bf16_root, bound)
    elif kind == "glimmer-native-training":
        reference = work / "reference"
        receipt = training.fetch(request["training_reference"], reference, head)
        found, sealed = quant.file_digest(reference / "manifest.json"), child["manifest"]
        bound = variants.fetch(limits, work / "limits", "training", "bf16", "native-bf16kv",
                               dict(training=(request["training_reference"], reference, receipt)), head)
        collect = lambda: training_rows(reference, (rows / "native.f32le").read_bytes(), bound)
    elif kind == "glimmer-bf16-native":
        reference = work / "bf16-reference"
        found, sealed = bf16.fetch(request["bf16_reference"], reference), child["bf16_receipt_sha256"]
        bound = variants.fetch(limits, work / "limits", "bf16", "bf16", "native-bf16kv",
                               dict(bf16=(request["bf16_reference"], reference, found)), head)
        collect = lambda: bf16_rows(rows, reference, bound)
    else:
        from scripts.ci import glimmer_native as controller
        roots, found = controller.get_references(current, work, head)
        sealed = child["bindings"]
        bound = controller.fetch_limits(current, work, roots, found, head)
        collect = lambda: controller.limit_misses(document, rows, roots, bound)
    if found != sealed:
        raise ValueError("the run used other reference receipts")
    return regrade(root, coordinate, collect, bound)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Regrade the retained rows of a native run with v2 limits. Report only.")
    parser.add_argument("--retained", required=True, type=json.loads, help="diagnostic or accepted proof artifact coordinate (JSON)")
    parser.add_argument("--limits", required=True, type=json.loads, help="v2 limits artifact coordinate (JSON)")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        print(json.dumps(regrade_artifact(args.retained, args.limits, Path(temporary)), allow_nan=False, indent=2))
