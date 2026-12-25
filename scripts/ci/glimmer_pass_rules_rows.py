"""Keep the raw rows of one v3 pass rule campaign on the runner until their upload is verified (SW-7687).

A crash in the report or the upload must not lose the rows: section 9 forbids repeating a seed once a score exists.
The child writes below the managed dev-host root. manifest.json binds every row to one plan and one source. A later
`report_only` request names the SHA-256 of that manifest and repeats the report without the child. The finished artifacts are
kept beside the rows, so an `upload_only` request can send them again and computes nothing.

A small ledger beside the campaigns names every campaign whose seeds reached a score. No later run may use them again.
Another one names every passed rehearsal with the hash of its code and method. A campaign needs one of the same hash.

This module decides nothing about a rule and reserves no disk space.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import time

from scripts.ci import glimmer_reference_artifact as bf16
from scripts.ci.model_inference_proofs import linked, owned_output
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

NAME = "glimmer-pass-rules"
SCHEMA = NAME + "-rows-v1"
MANIFEST = "manifest.json"
SCORED = "scored"
LEDGER = NAME + "-scored"
REHEARSED = NAME + "-rehearsed"
FINISHED = "finished"
DAY = 86400
KEEP_DAYS, KEEP_NEWEST = 14, 4


class SeedsUsed(ValueError):
    """An earlier run of the same campaign reached a score (section 9)."""


def parent(env=os.environ):
    """Beside the native training runs, which keep their rows on the same host."""
    root = Path(env["DEV_HOST_ROOT"]).resolve(strict=True)
    path = root / "campaigns" / "inference" / "sw-f411"
    path.mkdir(parents=True, exist_ok=True)
    return path


def name(run_id, run_attempt):
    return f"{NAME}-{run_id}-{run_attempt}"


def create(folder, run_id, run_attempt):
    return owned_output(folder / name(run_id, run_attempt), folder)


def prune(folder, now=None):
    """Remove rows that nobody uploaded: after 14 days, or after one day when four newer ones exist.

    Rows with a score stay the full 14 days, because their seeds cannot be used again.
    """
    now, found = now or time.time(), []
    for path in folder.iterdir():
        if re.fullmatch(NAME + r"-\d+-\d+", path.name) and path.is_dir() and not linked(path):
            found.append((path.stat().st_mtime, path))
    removed = []
    for index, (modified, path) in enumerate(sorted(found, reverse=True)):
        age = (now - modified) / DAY
        if age > KEEP_DAYS or age > 1 and index >= KEEP_NEWEST and not (path / SCORED).exists():
            shutil.rmtree(path)
            removed.append(path.name)
    return removed


def entry(folder, request):
    """One file for one campaign: the same kind, build, mode and input use the same seeds at every commit and on both cards."""
    return folder / LEDGER / ("-".join(request[key] for key in ("kind", "build", "mode", "input")) + ".json")


def refuse(folder, request, execution=None):
    """Raise SeedsUsed when another execution of this campaign reached a score. An unreadable entry counts."""
    path = entry(folder, request)
    if not path.exists():
        return
    try:
        found = json.loads(path.read_bytes())["execution"]
    except (ValueError, KeyError, TypeError):
        found = None
    if found is None or found != execution:
        raise SeedsUsed(f"the seeds of this campaign already gave a score in the run {found}. Section 9 forbids to use them again. "
                        "Only its report or its upload may be repeated")


def rehearsed(folder, request, files):
    """The rehearsal of one kind, build and mode with one version of the code, which is the same for both inputs.

    The hash is part of the name, so a late rehearsal of other code cannot replace this one.
    """
    return folder / REHEARSED / ("-".join((request["kind"], request["build"], request["mode"], receipt_sha256(files))) + ".json")


def passed(folder, request, files, execution):
    """Record a rehearsal that found nothing and whose uploads GitHub holds."""
    path = rehearsed(folder, request, files)
    path.parent.mkdir(exist_ok=True)
    path.unlink(missing_ok=True)
    write(path, dict(schema=NAME + "-rehearsed-v1", files_sha256=receipt_sha256(files), execution=execution))


def require_rehearsal(folder, request, files):
    """Amendment 1: no campaign starts before a passed rehearsal of the same code. An unreadable entry does not count."""
    try:
        found = json.loads(rehearsed(folder, request, files).read_bytes())["files_sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        found = None
    if found != receipt_sha256(files):
        raise ValueError("this campaign needs a passed rehearsal of the same kind, build and mode with the same code and method. "
                         "There is none on this host")


class Scored:
    """What the report touches when its first score exists."""

    def __init__(self, folder, store, request, source, execution, marker=SCORED):
        self.folder, self.request, self.marker = folder, request, store / marker
        self.record = dict(schema=NAME + "-scored-v1", source_sha=source, execution=execution)

    def touch(self):
        path = entry(self.folder, self.request)
        path.parent.mkdir(exist_ok=True)
        draft = path.with_name(f"{path.stem}.{self.record['execution']['run_id']}-{self.record['execution']['run_attempt']}.tmp")
        draft.unlink(missing_ok=True)
        write(draft, self.record)
        try:
            os.link(draft, path)  # Complete and exclusive, also when two runs finish together.
        except FileExistsError:
            refuse(self.folder, self.request, self.record["execution"])
        finally:
            draft.unlink()
        self.marker.touch()


def rows(store):
    """{path: file} of everything the report reads. A crashed report may leave folders of hard links behind."""
    result = {}
    for path in sorted((store / "raw").rglob("*")):
        relative = path.relative_to(store)
        if relative.parts[1].startswith("links-"):
            continue
        if linked(path):
            raise ValueError("unsafe raw row entry")
        if path.is_file():
            result[relative.as_posix()] = path
    return result | {file: store / file for file in ("child.json", "device.json")}


def seal(store, plan, run_id, run_attempt, **evidence):
    """Write the manifest after a complete child, before anything reads a row. Returns the resume coordinate."""
    write(store / MANIFEST, dict(schema=SCHEMA, plan=plan, run_id=run_id, run_attempt=run_attempt, **evidence,
                                 files={file: digest(path) for file, path in rows(store).items()}))
    return dict(run_id=run_id, run_attempt=run_attempt, manifest_sha256=digest(store / MANIFEST))


def reopen(folder, coordinate, plan):
    """The rows a report_only request names. Same source, same plan, same bytes."""
    store = folder / name(coordinate["run_id"], coordinate["run_attempt"])
    if linked(store) or not (store / MANIFEST).is_file():
        raise ValueError("this runner no longer holds the named raw rows")
    if digest(store / MANIFEST) != coordinate["manifest_sha256"]:
        raise ValueError("the raw rows have another manifest")
    manifest = json.loads((store / MANIFEST).read_bytes())
    if manifest["schema"] != SCHEMA or manifest["plan"] != plan or any(
            manifest[key] != coordinate[key] for key in ("run_id", "run_attempt")):
        raise ValueError("the raw rows come from another source or campaign")
    for path in (store / "raw").glob("links-*"):
        shutil.rmtree(path)
    if manifest["files"] != {file: digest(path) for file, path in rows(store).items()}:
        raise ValueError("the raw rows changed after the child")
    return store, manifest


def receipt_sha256(receipt):
    """Of the content, because the file has other line ends on another host."""
    return hashlib.sha256(canonical(receipt)).hexdigest()


def keep(store, out, published):
    """Copy both finished artifacts beside the raw rows. Only then may an upload start."""
    target, partial = store / FINISHED, store / (FINISHED + ".partial")
    for path in (partial, target):
        if path.exists():
            shutil.rmtree(path)
    shutil.copytree(out, partial / "main")
    shutil.copytree(published, partial / "rows")
    partial.rename(target)


def finished(folder, coordinate, out, published):
    """Copy the finished artifacts that an upload_only request names. Returns their receipt."""
    # A repeated report is kept beside the raw rows of the run that made them, so every folder is searched.
    for target in folder.glob(f"{NAME}-*/{FINISHED}"):
        if not linked(target) and not linked(target.parent) and holds(target, coordinate):
            break
    else:
        raise ValueError("this runner does not hold the named finished artifacts")
    shutil.copytree(target / "main", out, dirs_exist_ok=True)
    shutil.copytree(target / "rows", published, dirs_exist_ok=True)
    receipt = json.loads((out / "receipt.json").read_bytes())
    found = {path.relative_to(published).as_posix(): digest(path) for path in published.rglob("*") if path.is_file()}
    if found != receipt["rows"]:
        raise ValueError("the finished rows changed after the report")
    return receipt


def holds(target, coordinate):
    receipt = json.loads((target / "main" / "receipt.json").read_bytes())
    return [receipt["run_id"], receipt["run_attempt"], receipt_sha256(receipt)] == [
        coordinate[key] for key in ("run_id", "run_attempt", "receipt_sha256")]


def release(folder, execution, source, run_id, run_attempt, uploads):
    """Remove the rows once GitHub holds both artifacts with the digests that the uploads computed."""
    for prefix, (artifact_id, sha) in uploads.items():
        meta = bf16.api(f"artifacts/{int(artifact_id)}")
        if (meta["name"] != f"{prefix}-{source}-{run_id}-{run_attempt}" or meta["expired"] is not False
                or meta["workflow_run"]["id"] != run_id or not re.fullmatch("[0-9a-f]{64}", sha) or meta["digest"] != "sha256:" + sha):
            raise ValueError(f"the upload of {prefix} is not verified, so the raw rows stay on the runner")
    store = folder / name(execution["run_id"], execution["run_attempt"])
    if linked(store) or digest(store / MANIFEST) != execution["manifest_sha256"]:
        raise ValueError("the uploaded campaign has other raw rows")
    shutil.rmtree(store)
