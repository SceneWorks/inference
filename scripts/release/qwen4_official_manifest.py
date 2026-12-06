#!/usr/bin/env python3
"""Write ``release/qwen4-official-manifest.json``: the official Qwen4-35B-A3B builds (SW-7388).

Three builds per backend: Qwen's own bf16 files, and SceneWorks' q4 and q8 tiers of them (published by
the ``qwen4-tiers-*`` profiles of ``real-weights.yml`` with ``"source": "official"``). For each, the
manifest names the repository, its revision and folder, the license, the source repository and revision,
and every file with its size and SHA-256. The Hub's tree listing gives the SHA-256 of a large-file-storage
file; a small file is downloaded and hashed.

Each build's efforts and capabilities are those its loaded model reported: the ``capabilities`` of the
conversation record of a ``qwen4-cuda`` (Candle) or ``qwen4-mlx`` (MLX) run that loaded it and finished a
reply. ``--run <build>:<backend>=<run id>`` names that run; its artifact is fetched with ``gh``. The run's
``plan.json`` must have loaded exactly that build.

    python3 scripts/release/qwen4_official_manifest.py write \\
        --tier-revision q4:mlx=<sha> --tier-revision q8:mlx=<sha> .. \\
        --run bf16:mlx=<id> --run q4:mlx=<id> .. [--output release/qwen4-official-manifest.json]

The exact command of the current manifest is its ``generated_by``. ``check`` reads a manifest and refuses one without every build, or with a file that has no size or SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release.qwen4_acceptance import OFFICIAL  # noqa: E402
from scripts.release.qwen4_tiers import LICENSE, SOURCES, STORAGE, TIERS  # noqa: E402

MANIFEST = REPOSITORY / "release/qwen4-official-manifest.json"
SOURCE_REPOSITORY, SOURCE_REVISION = OFFICIAL.removeprefix("hub:").split("@")
BUILDS = ("bf16", "q4", "q8")
BACKENDS = ("mlx", "candle")
#: The real-weight profile that loads a build on each backend.
PROFILES = {"mlx": "qwen4-mlx", "candle": "qwen4-cuda"}
HUB = "https://huggingface.co"
GITHUB_REPOSITORY = "SceneWorks/inference"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as response:  # noqa: S310 - fixed Hub host
        return response.read()


def tree(repository: str, revision: str, subfolder: str) -> list[dict[str, Any]]:
    """Every file of `repository` at `revision` under `subfolder` ('' for all), with its size and SHA-256."""
    path = f"/{urllib.parse.quote(subfolder)}" if subfolder else ""
    rows = json.loads(fetch(f"{HUB}/api/models/{repository}/tree/{revision}{path}?recursive=true"))
    files = []
    for row in sorted((row for row in rows if row["type"] == "file"), key=lambda row: row["path"]):
        sha256 = (row.get("lfs") or {}).get("oid")
        if not sha256:
            data = fetch(f"{HUB}/{repository}/resolve/{revision}/{urllib.parse.quote(row['path'])}")
            if len(data) != row["size"]:
                raise SystemExit(f"{repository}@{revision}/{row['path']}: {len(data)} bytes, the Hub says {row['size']}")
            sha256 = hashlib.sha256(data).hexdigest()
        files.append({"path": row["path"], "size": row["size"], "sha256": sha256})
    if not files:
        raise SystemExit(f"{repository}@{revision}/{subfolder} has no files")
    return files


def source_revision(repository: str, revision: str, tier: str) -> dict[str, Any]:
    return json.loads(fetch(f"{HUB}/{repository}/resolve/{revision}/{tier}/SOURCE_REVISION.json"))


def loaded(run: str, build: dict[str, Any]) -> dict[str, Any]:
    """The capabilities of the model run `run` loaded, which must be `build`."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["gh", "run", "download", run, "--repo", GITHUB_REPOSITORY, "--dir", folder],
                       check=True, capture_output=True)
        plans, records = list(Path(folder).rglob("plan.json")), list(Path(folder).rglob("record.json"))
        if len(plans) != 1 or len(records) != 1:
            raise SystemExit(f"run {run}: expected one plan.json and one record.json, found {len(plans)} and {len(records)}")
        plan = json.loads(plans[0].read_text(encoding="utf-8"))
        record = json.loads(records[0].read_text(encoding="utf-8"))
    pin = f"hub:{build['repository']}@{build['revision']}" + (f"/{build['subfolder']}" if build["subfolder"] else "")
    if plan.get("model") != pin or "prepare" in plan:
        raise SystemExit(f"run {run} loaded {plan.get('model')} (prepare {plan.get('prepare')}), not {pin}")
    if record.get("backend") != build["backend"]:
        raise SystemExit(f"run {run} is of {record.get('backend')}, not {build['backend']}")
    capabilities = record.get("capabilities")
    if not capabilities:
        raise SystemExit(f"run {run}: the record has no capabilities")
    finished = [c["id"] for c in record.get("conversations", []) if c.get("error") is None and c.get("replies")]
    if not finished:
        raise SystemExit(f"run {run}: no conversation finished")
    efforts = list(capabilities["reasoning_efforts"]) + (["off"] if capabilities["supports_thinking"] else [])
    return {
        "efforts": efforts,
        "capabilities": capabilities,
        "evidence": {"workflow_run": int(run), "url": f"https://github.com/{GITHUB_REPOSITORY}/actions/runs/{run}",
                     "profile": PROFILES[build["backend"]], "provider": record.get("provider"),
                     "load_seconds": record.get("load_seconds"), "conversations_finished": finished},
    }


def build_entries(tier_revisions: dict[tuple[str, str], str], runs: dict[tuple[str, str], str]) -> list[dict[str, Any]]:
    entries = []
    bf16 = tree(SOURCE_REPOSITORY, SOURCE_REVISION, "")
    for backend in BACKENDS:
        target = SOURCES["official"]["targets"][backend]
        for name in BUILDS:
            if name == "bf16":
                entry = {"build": name, "backend": backend, "repository": SOURCE_REPOSITORY,
                         "revision": SOURCE_REVISION, "subfolder": "", "content": TIERS[name], "storage": "bf16",
                         "files": bf16}
            else:
                revision = tier_revisions[name, backend]
                record = source_revision(target, revision, name)
                if (record["source_repo"], record["source_revision"], record["tier"]) != (
                        SOURCE_REPOSITORY, SOURCE_REVISION, name):
                    raise SystemExit(f"{target}@{revision}/{name}/SOURCE_REVISION.json names another source: {record}")
                entry = {"build": name, "backend": backend, "repository": target, "revision": revision,
                         "subfolder": name, "content": TIERS[name], "storage": STORAGE[backend],
                         "recipe": record["recipe"], "published_by": record["workflow_run"],
                         "files": tree(target, revision, name)}
            entry["license"] = LICENSE
            entry["source"] = {"repository": SOURCE_REPOSITORY, "revision": SOURCE_REVISION}
            entry["total_bytes"] = sum(row["size"] for row in entry["files"])
            entry |= loaded(runs[name, backend], entry)
            entries.append(entry)
    return entries


def check(document: dict[str, Any]) -> None:
    """Refuse a manifest without each build on each backend, or with a file that lacks a size or SHA-256."""
    seen = {(entry["build"], entry["backend"]) for entry in document["builds"]}
    missing = {(name, backend) for name in BUILDS for backend in BACKENDS} - seen
    if missing:
        raise SystemExit(f"the manifest has no {sorted(missing)}")
    for entry in document["builds"]:
        where = f"{entry['build']}:{entry['backend']}"
        for key in ("repository", "revision", "license", "source", "efforts", "capabilities", "evidence"):
            if not entry.get(key):
                raise SystemExit(f"{where} has no {key}")
        if not entry["files"]:
            raise SystemExit(f"{where} lists no file")
        for row in entry["files"]:
            if not (isinstance(row.get("size"), int) and row["size"] >= 0 and isinstance(row.get("sha256"), str)
                    and len(row["sha256"]) == 64 and int(row["sha256"], 16) >= 0 and row.get("path")):
                raise SystemExit(f"{where}: {row} needs a path, a size and a SHA-256")


def pairs(values: list[str], what: str) -> dict[str, str]:
    found = {}
    for value in values:
        key, sep, item = value.partition("=")
        if not sep or not item:
            raise SystemExit(f"--{what} takes <key>=<value>, got {value!r}")
        found[key] = item
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write")
    write.add_argument("--tier-revision", action="append", default=[], help="<q4|q8>:<backend>=<the commit that published it>")
    write.add_argument("--run", action="append", default=[], help="<build>:<backend>=<workflow run id>")
    write.add_argument("--output", type=Path, default=MANIFEST)
    verify = commands.add_parser("check")
    verify.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    if args.command == "check":
        check(json.loads(args.manifest.read_text(encoding="utf-8")))
        print(f"{args.manifest} is whole")
        return 0
    tier_revisions = {tuple(key.split(":")): sha for key, sha in pairs(args.tier_revision, "tier-revision").items()}
    runs = {tuple(key.split(":")): run for key, run in pairs(args.run, "run").items()}
    tiers = {(n, b) for n in BUILDS if n != "bf16" for b in BACKENDS}
    if set(tier_revisions) != tiers or set(runs) != {(n, b) for n in BUILDS for b in BACKENDS}:
        raise SystemExit("give --tier-revision for q4 and q8 on each backend and --run for each build on each backend")
    command = ["python3", "scripts/release/qwen4_official_manifest.py", "write"]
    command += [f"--tier-revision {name}:{backend}={tier_revisions[name, backend]}" for name, backend in sorted(tiers)]
    command += [f"--run {name}:{backend}={runs[name, backend]}" for backend in BACKENDS for name in BUILDS]
    document = {
        "schema_version": 1,
        "kind": "qwen4-official-builds",
        "feature": "SW-F395",
        "item": "SW-7388",
        "downstream_consumer": "DevWorks/DW-468",
        "model": {"repository": SOURCE_REPOSITORY, "revision": SOURCE_REVISION, "license": LICENSE,
                  "model_type": json.loads(fetch(f"{HUB}/{SOURCE_REPOSITORY}/resolve/{SOURCE_REVISION}/config.json"))
                  .get("model_type")},
        "generated_by": " ".join(command),
        "efforts_note": "efforts are the loaded model's reasoning_efforts, and off when it supports thinking",
        "builds": build_entries(tier_revisions, runs),
    }
    check(document)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
