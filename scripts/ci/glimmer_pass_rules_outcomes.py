"""Refusals under the v3 pass rules that stand (SW-7687). "A refusal stands", so a new run of the same build cannot undo it.

A build and its backend form one group, such as `candle-cuda draft int4 w4a16`. Refusals come from two places:

- A proof job that refused under v3 publishes one small artifact named ARTIFACT, always under this one name.
- The committed list has its refusals in OUTCOMES. The list grader writes that file, and a person commits it.

A refusal concerns every source with the same native code and every descendant of the refused source. Two entries of
OUTCOMES close it, and each names the refused runs: `fixed` names the commit that repaired the defect (section 10.2 a),
and `confirmed` comes from the list grader (section 10.2 b). Both files live outside crates and scripts, because release
evidence compares those folders.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from scripts.ci import glimmer_reference_artifact as bf16, glimmer_variants_artifact as variants
from scripts.ci.model_inference_proofs import owned_output
from scripts.ci.sensenova_loop_assets import write

LIST = "docs/evidence/glimmer/pass_rules_native_runs.json"
OUTCOMES = "docs/evidence/glimmer/pass_rules_native_outcomes.json"
ARTIFACT = "glimmer-pass-rules-refusal"
FILE = "refusal.json"
SCHEMA = "glimmer-pass-rules-native-outcomes-v1"
REFUSAL_SCHEMA = ARTIFACT + "-v1"
REFUSAL = {"group", "source_sha", "code_sha256", "run_id", "run_attempt"}
FIXED = {"group", "runs", "commit", "defect"}
CONFIRMED = {"group", "runs", "confirmation_runs"}
CODE = ("crates", "vendor", "Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo")
MAX_REFUSAL = 1 << 20


class Stands(ValueError):
    """An earlier refusal of the same build still counts."""


def code(source, root=bf16.ROOT):
    """The digest of everything a native binary is built from."""
    return hashlib.sha256(subprocess.check_output(["git", "ls-tree", source, "--", *CODE], cwd=root)).hexdigest()


def ancestor(old, new, root=bf16.ROOT):
    """A commit that this complete history does not hold cannot be an ancestor."""
    if subprocess.check_output(["git", "rev-parse", "--is-shallow-repository"], cwd=root, text=True).strip() != "false":
        raise ValueError("earlier refusals need the complete history")
    return subprocess.run(["git", "merge-base", "--is-ancestor", old, new], cwd=root, capture_output=True).returncode == 0


def checked(entry):
    if (not isinstance(entry, dict) or set(entry) != REFUSAL or not isinstance(entry["group"], str)
            or not re.fullmatch("[0-9a-f]{40}", str(entry["source_sha"])) or not re.fullmatch("[0-9a-f]{64}", str(entry["code_sha256"]))
            or any(type(entry[key]) is not int or entry[key] < 1 for key in ("run_id", "run_attempt"))):
        raise ValueError("malformed v3 refusal record")
    return entry


def record(document, groups, refused):
    """Called by a proof job. groups: {component: group}. refused: the refused components."""
    if not refused:
        return
    temp = Path(os.environ["RUNNER_TEMP"])
    run, attempt = (int(os.environ[key]) for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT"))
    folder = owned_output(temp / f"{ARTIFACT}-{run}-{attempt}", temp)
    source = document["request"]["source_sha"]
    write(folder / FILE, dict(schema=REFUSAL_SCHEMA, refusals=[
        dict(group=groups[name], source_sha=source, code_sha256=code(source), run_id=run, run_attempt=attempt) for name in refused]))


def committed(root=bf16.ROOT):
    """The committed outcomes. Without a graded list there are none, and an ungraded list blocks every v3 verdict."""
    path, listed = root / OUTCOMES, root / LIST
    if not path.exists():
        value = dict(schema=SCHEMA, list_sha256=None, refused=[], fixed=[], confirmed=[])
    else:
        value = json.loads(path.read_bytes())
    if (set(value) != {"schema", "list_sha256", "refused", "fixed", "confirmed"} or value["schema"] != SCHEMA
            or any(set(entry) != FIXED or not re.fullmatch("[0-9a-f]{40}", entry["commit"]) or not entry["defect"].strip()
                   for entry in value["fixed"])
            or any(set(entry) != CONFIRMED or not entry["confirmation_runs"] for entry in value["confirmed"])):
        raise ValueError(f"malformed {OUTCOMES}")
    for entry in value["refused"]:
        checked(entry)
    return value, hashlib.sha256(listed.read_bytes()).hexdigest() if listed.exists() else None


def published(known=()):
    """Every refusal that a proof job published. known: runs whose refusal is committed already."""
    result, page = [], 1
    while True:
        listed = bf16.api(f"artifacts?name={ARTIFACT}&per_page=100&page={page}")["artifacts"]
        for item in listed:
            run = item["workflow_run"]["id"]
            if item["name"] != ARTIFACT:
                raise ValueError("GitHub listed a foreign artifact")
            if item["expired"]:
                if run not in known:
                    raise Stands(f"the refusal record of run {run} expired. Commit it to {OUTCOMES}")
                continue
            with tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / "refusal.zip"
                if "sha256:" + variants.download(item["id"], path, MAX_REFUSAL) != item["digest"]:
                    raise ValueError("refusal archive digest mismatch")
                with zipfile.ZipFile(path) as archive:
                    if archive.namelist() != [FILE] or archive.getinfo(FILE).file_size > MAX_REFUSAL:
                        raise ValueError("unexpected refusal archive")
                    value = json.loads(archive.read(FILE))
            if value["schema"] != REFUSAL_SCHEMA or not value["refusals"]:
                raise ValueError("malformed v3 refusal record")
            for entry in value["refusals"]:
                if checked(entry)["run_id"] != run or entry["source_sha"] != item["workflow_run"]["head_sha"]:
                    raise ValueError("a v3 refusal record names another run")
                result.append(entry)
        if len(listed) < 100:
            return result
        page += 1


def standing(groups, native_sha, refusals, outcomes, root=bf16.ROOT):
    """{group: closing confirmations} for one native source. Raises Stands while any refusal of these groups is open."""
    result, own = {group: [] for group in groups}, code(native_sha, root)
    for entry in refusals:
        group, source, run = entry["group"], entry["source_sha"], entry["run_id"]
        if group not in result or entry["code_sha256"] != own and not ancestor(source, native_sha, root):
            continue
        if any(item["group"] == group and run in item["runs"] and source != item["commit"] and ancestor(source, item["commit"], root)
               and code(item["commit"], root) != entry["code_sha256"] and ancestor(item["commit"], native_sha, root)
               for item in outcomes["fixed"]):
            continue
        closing = [item for item in outcomes["confirmed"] if item["group"] == group and run in item["runs"]]
        if not closing:
            raise Stands(f"{group} was refused in run {run}, and that refusal stands (section 10.1). Name the fix or the "
                         f"confirmation in {OUTCOMES}")
        result[group] += closing
    return result


def require_open(groups, native_sha, root=bf16.ROOT):
    """What a proof job or a release checks before v3 may decide."""
    outcomes, listed = committed(root)
    if listed != outcomes["list_sha256"]:
        raise Stands("the committed list of native runs and its committed outcomes differ. Grade the list and commit both")
    refusals = outcomes["refused"] + published({entry["run_id"] for entry in outcomes["refused"]})
    return standing(groups, native_sha, refusals, outcomes, root)
