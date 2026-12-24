"""Keep the raw rows of one v3 pass rule campaign on the runner until their upload is verified (SW-7687).

A crash in the report or the upload must not lose the rows: section 9 forbids repeating a seed once a score exists.
The child writes below the managed dev-host root. manifest.json binds every row to one plan and one source. A later
`report_only` request names the SHA-256 of that manifest and repeats the report without the child.

This module decides nothing about a rule and reserves no disk space.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import time

from scripts.ci import glimmer_reference_artifact as bf16
from scripts.ci.model_inference_proofs import linked, owned_output
from scripts.ci.sensenova_loop_assets import digest, write

NAME = "glimmer-pass-rules"
SCHEMA = NAME + "-rows-v1"
MANIFEST = "manifest.json"
SCORED = "scored"
DAY = 86400
KEEP_DAYS, KEEP_NEWEST = 14, 4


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
    """Remove rows that nobody uploaded: after 14 days, or after one day when four newer ones exist."""
    now, found = now or time.time(), []
    for path in folder.iterdir():
        if re.fullmatch(NAME + r"-\d+-\d+", path.name) and path.is_dir() and not linked(path):
            found.append((path.stat().st_mtime, path))
    removed = []
    for index, (modified, path) in enumerate(sorted(found, reverse=True)):
        age = (now - modified) / DAY
        if age > KEEP_DAYS or age > 1 and index >= KEEP_NEWEST:
            shutil.rmtree(path)
            removed.append(path.name)
    return removed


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
