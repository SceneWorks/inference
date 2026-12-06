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
        --tier-revision q4:mlx=<sha> .. --evidence-revision q4:mlx=<sha> .. \\
        --run bf16:mlx=<id> --run q4:mlx=<id> .. [--output release/qwen4-official-manifest.json]

A tier's ``revision`` is the repository's commit the manifest lists; its ``evidence_revision`` is the one
the capability run loaded. They may differ only in README.md and SOURCE_REVISION.json files: the generator,
``loaded`` and ``check --hub`` refuse a pair in which any other file differs in size or digest.

``correct --backend mlx|candle`` commits the q4 and q8 README.md and SOURCE_REVISION.json, and the
repository card, with each tier's storage and the tensor formats its published headers hold, as one commit
(``HF_TOKEN`` must be a write token). It changes no weight file.

The exact command of the current manifest is its ``generated_by``. ``check`` reads a manifest and refuses one without every build, or with a file that has no size or SHA-256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import struct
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
from scripts.release.qwen4_tiers import LICENSE, SOURCES, TIER_STORAGE, TIERS  # noqa: E402

MANIFEST = REPOSITORY / "release/qwen4-official-manifest.json"
SOURCE_REPOSITORY, SOURCE_REVISION = OFFICIAL.removeprefix("hub:").split("@")
BUILDS = ("bf16", "q4", "q8")
BACKENDS = ("mlx", "candle")
#: The real-weight profile that loads a build on each backend.
PROFILES = {"mlx": "qwen4-mlx", "candle": "qwen4-cuda"}
HUB = "https://huggingface.co"
GITHUB_REPOSITORY = "SceneWorks/inference"
#: Where the engine names the effort a Qwen4 request without one gets, and how `ReasoningEffort` spells it.
DEFAULT_EFFORT_SOURCE = "crates/contracts/core-llm/src/qwen4/chat.rs"
EFFORT_SPELLING_SOURCE = "crates/contracts/core-llm/src/request.rs"
SHA256 = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
#: The files a tier's metadata correction may change; every other file must be the same at both revisions.
METADATA = {"README.md", "SOURCE_REVISION.json"}
#: GGML block sizes in bytes, by the values per block: what a U8 tensor's last dimension says it holds.
GGML_BLOCKS = {34: "Q8_0", 18: "Q4_0", 144: "Q4_K"}


def default_effort() -> tuple[str, str]:
    """The `reasoning_effort` a Qwen4 request without one renders (`DEFAULT_REASONING_EFFORT`), and where."""
    chat = (REPOSITORY / DEFAULT_EFFORT_SOURCE).read_text(encoding="utf-8")
    pattern = r"pub const DEFAULT_REASONING_EFFORT: ReasoningEffort = ReasoningEffort::(\w+);"
    found = re.search(pattern, chat)
    spelled = found and re.search(rf"Self::{found.group(1)} => \"(\w+)\"",
                                  (REPOSITORY / EFFORT_SPELLING_SOURCE).read_text(encoding="utf-8"))
    if not spelled:
        raise SystemExit(f"{DEFAULT_EFFORT_SOURCE} no longer names DEFAULT_REASONING_EFFORT")
    line = chat[:found.start()].count("\n") + 1
    return spelled.group(1), f"{DEFAULT_EFFORT_SOURCE}:{line} (DEFAULT_REASONING_EFFORT)"


def run_id(url: str) -> int:
    """The run id at the end of a GitHub Actions run URL."""
    found = re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/actions/runs/(\d+)", url)
    if not found:
        raise SystemExit(f"{url!r} is not a workflow run URL")
    return int(found.group(1))


def tensor_formats(repository: str, revision: str, files: list[dict[str, Any]]) -> dict[str, int]:
    """How many tensors of each storage format the safetensors files hold, read from their headers alone."""
    counts: dict[str, int] = {}
    for row in files:
        if not row["path"].endswith(".safetensors"):
            continue
        url = f"{HUB}/{repository}/resolve/{revision}/{urllib.parse.quote(row['path'])}"
        size = struct.unpack("<Q", fetch(url, "0-7"))[0]
        header = json.loads(fetch(url, f"8-{7 + size}"))
        header.pop("__metadata__", None)
        groups = {name.removesuffix(".scales"): entry["shape"][-1] for name, entry in header.items()
                  if name.endswith(".scales")}
        for name, entry in header.items():
            if name.endswith((".scales", ".biases")):
                continue
            stem, width = name.removesuffix(".weight"), entry["shape"][-1]
            if entry["dtype"] == "U32" and stem in groups:
                form = f"mlx-affine-{width * 32 // (groups[stem] * 64)}bit-g64"
            elif entry["dtype"] == "U8":
                form = GGML_BLOCKS.get(width, f"U8 rows of {width} bytes")
            else:
                form = entry["dtype"]
            counts[form] = counts.get(form, 0) + 1
    return dict(sorted(counts.items()))


def fetch(url: str, byte_range: str | None = None) -> bytes:
    request = urllib.request.Request(url, headers={"Range": f"bytes={byte_range}"} if byte_range else {})
    with urllib.request.urlopen(request, timeout=120) as response:  # noqa: S310 - fixed Hub host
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


def listing(repository: str, revision: str, subfolder: str) -> dict[str, tuple[int, str]]:
    """Every file of `repository` at `revision` under `subfolder` ('' for all): its size and the Hub's digest,
    the SHA-256 of a large-file-storage file and the git blob id of another. Nothing is downloaded."""
    path = f"/{urllib.parse.quote(subfolder)}" if subfolder else ""
    rows = json.loads(fetch(f"{HUB}/api/models/{repository}/tree/{revision}{path}?recursive=true"))
    return {row["path"]: (row["size"], (row.get("lfs") or {}).get("oid") or f"git:{row['oid']}")
            for row in rows if row["type"] == "file"}


def same_weights(repository: str, revisions: tuple[str, str], subfolder: str) -> None:
    """Refuse two revisions of `repository` whose files under `subfolder` differ in anything but METADATA."""
    first, second = (listing(repository, revision, subfolder) for revision in revisions)
    differ = sorted(path for path in first.keys() | second.keys()
                    if path.rsplit("/", 1)[-1] not in METADATA and first.get(path) != second.get(path))
    if differ:
        raise SystemExit(f"{repository}/{subfolder} differs between {revisions[0]} and {revisions[1]} "
                         f"in more than its metadata: {differ[:5]}")


def source_revision(repository: str, revision: str, tier: str) -> dict[str, Any]:
    return json.loads(fetch(f"{HUB}/{repository}/resolve/{revision}/{tier}/SOURCE_REVISION.json"))


def loaded(run: str, build: dict[str, Any], default: str) -> dict[str, Any]:
    """The efforts and capabilities of the model run `run` loaded, which must be `build`. `default` is the
    effort a request without one gets (`default_effort`)."""
    with tempfile.TemporaryDirectory() as folder:
        subprocess.run(["gh", "run", "download", run, "--repo", GITHUB_REPOSITORY, "--dir", folder],
                       check=True, capture_output=True)
        plans, records = list(Path(folder).rglob("plan.json")), list(Path(folder).rglob("record.json"))
        if len(plans) != 1 or len(records) != 1:
            raise SystemExit(f"run {run}: expected one plan.json and one record.json, found {len(plans)} and {len(records)}")
        plan = json.loads(plans[0].read_text(encoding="utf-8"))
        record = json.loads(records[0].read_text(encoding="utf-8"))
    revision = build.get("evidence_revision") or build["revision"]
    pin = f"hub:{build['repository']}@{revision}" + (f"/{build['subfolder']}" if build["subfolder"] else "")
    if plan.get("model") != pin or "prepare" in plan:
        raise SystemExit(f"run {run} loaded {plan.get('model')} (prepare {plan.get('prepare')}), not {pin}")
    if revision != build["revision"]:
        # The run loaded an earlier commit: it stands for this one only if the weights are the same.
        same_weights(build["repository"], (revision, build["revision"]), build["subfolder"])
    if record.get("backend") != build["backend"]:
        raise SystemExit(f"run {run} is of {record.get('backend')}, not {build['backend']}")
    capabilities = record.get("capabilities")
    if not capabilities:
        raise SystemExit(f"run {run}: the record has no capabilities")
    finished = [c["id"] for c in record.get("conversations", []) if c.get("error") is None and c.get("replies")]
    if not finished:
        raise SystemExit(f"run {run}: no conversation finished")
    efforts = list(capabilities["reasoning_efforts"])
    if default not in efforts:
        raise SystemExit(f"run {run}: the default effort {default!r} is not one the model offers, {efforts}")
    return {
        "reasoning_efforts": efforts,
        "default_effort": default,
        "thinking_can_be_disabled": capabilities["supports_thinking"],
        "capabilities": capabilities,
        "evidence": {"workflow_run": int(run), "url": f"https://github.com/{GITHUB_REPOSITORY}/actions/runs/{run}",
                     "profile": PROFILES[build["backend"]], "provider": record.get("provider"),
                     "load_seconds": record.get("load_seconds"), "conversations_finished": finished},
    }


def build_entries(tier_revisions: dict[tuple[str, str], str], evidence_revisions: dict[tuple[str, str], str],
                  runs: dict[tuple[str, str], str]) -> list[dict[str, Any]]:
    entries = []
    default, _ = default_effort()
    bf16 = tree(SOURCE_REPOSITORY, SOURCE_REVISION, "")
    for backend in BACKENDS:
        target = SOURCES["official"]["targets"][backend]
        for name in BUILDS:
            if name == "bf16":
                entry = {"build": name, "backend": backend, "repository": SOURCE_REPOSITORY,
                         "revision": SOURCE_REVISION, "subfolder": "", "content": TIERS[name],
                         "storage": "Qwen's safetensors, unchanged", "files": bf16}
            else:
                revision = tier_revisions[name, backend]
                record = source_revision(target, revision, name)
                if (record["source_repo"], record["source_revision"], record["tier"]) != (
                        SOURCE_REPOSITORY, SOURCE_REVISION, name):
                    raise SystemExit(f"{target}@{revision}/{name}/SOURCE_REVISION.json names another source: {record}")
                storage, expected = TIER_STORAGE[backend, name]
                files = tree(target, revision, name)
                formats = tensor_formats(target, revision, files)
                if set(formats) != expected:
                    raise SystemExit(f"{target}@{revision}/{name} holds {formats}, not the formats {sorted(expected)}")
                if (record.get("storage"), record.get("tensor_formats")) != (storage, formats):
                    raise SystemExit(f"{target}@{revision}/{name}/SOURCE_REVISION.json does not state its storage and "
                                     f"tensor formats; run `correct --backend {backend}`")
                entry = {"build": name, "backend": backend, "repository": target, "revision": revision,
                         "evidence_revision": evidence_revisions[name, backend], "subfolder": name, "content": TIERS[name], "storage": storage, "tensor_formats": formats,
                         "recipe": record["recipe"],
                         "published_by": {"workflow_run": run_id(record["workflow_run"]), "url": record["workflow_run"]},
                         "files": files}
            entry["license"] = LICENSE
            entry["source"] = {"repository": SOURCE_REPOSITORY, "revision": SOURCE_REVISION}
            entry["total_bytes"] = sum(row["size"] for row in entry["files"])
            entry |= loaded(runs[name, backend], entry, default)
            entries.append(entry)
    return entries


def check(document: dict[str, Any], hub: bool = False) -> None:
    """Refuse a manifest without each build on each backend, or with a file that lacks a size or SHA-256. With
    `hub`, also refuse a tier whose evidence revision has other weights than its revision (the Hub's tree API)."""
    seen = {(entry["build"], entry["backend"]) for entry in document["builds"]}
    missing = {(name, backend) for name in BUILDS for backend in BACKENDS} - seen
    if missing:
        raise SystemExit(f"the manifest has no {sorted(missing)}")
    for entry in document["builds"]:
        where = f"{entry['build']}:{entry['backend']}"
        for key in ("repository", "revision", "license", "source", "reasoning_efforts", "default_effort",
                    "capabilities", "evidence"):
            if not entry.get(key):
                raise SystemExit(f"{where} has no {key}")
        if entry["default_effort"] not in entry["reasoning_efforts"]:
            raise SystemExit(f"{where}: the default effort is not one of its reasoning efforts")
        if type(entry.get("thinking_can_be_disabled")) is not bool:
            raise SystemExit(f"{where} has no thinking_can_be_disabled")
        if entry["build"] != "bf16" and not all(
                REVISION.fullmatch(str(entry.get(key))) for key in ("revision", "evidence_revision")):
            raise SystemExit(f"{where} needs a revision and an evidence_revision of 40 hex digits")
        if hub and entry.get("evidence_revision", entry["revision"]) != entry["revision"]:
            same_weights(entry["repository"], (entry["evidence_revision"], entry["revision"]), entry["subfolder"])
        if not entry["files"]:
            raise SystemExit(f"{where} lists no file")
        for row in entry["files"]:
            if not (isinstance(row.get("path"), str) and row["path"] and type(row.get("size")) is int
                    and row["size"] >= 0 and isinstance(row.get("sha256"), str) and SHA256.fullmatch(row["sha256"])):
                raise SystemExit(f"{where}: the file row {row} needs a path, a size and a lower-case hex SHA-256")
            if entry["subfolder"] and not row["path"].startswith(f"{entry['subfolder']}/"):
                raise SystemExit(f"{where}: {row['path']} is not under {entry['subfolder']}/ (paths are from the root)")


def correct(backend: str) -> str:
    """Commit the q4 and q8 metadata of `backend`'s repository with each tier's storage and tensor formats, and
    the repository card, as one commit on its head. Return the new revision."""
    from huggingface_hub import HfApi

    from scripts.ci import publish_hf_tiers
    from scripts.release.qwen4_acceptance import write_json
    from scripts.release.qwen4_tiers import repository_readme, tier_readme

    target = SOURCES["official"]["targets"][backend]
    head = publish_hf_tiers.repository_head(HfApi(), target)
    present = {row.rfilename.split("/")[0] for row in head.siblings or []} & set(TIERS)
    with tempfile.TemporaryDirectory() as scratch:
        local = {}
        for tier in ("q4", "q8"):
            record = source_revision(target, head.sha, tier)
            if (record["source_repo"], record["source_revision"], record["tier"]) != (SOURCE_REPOSITORY, SOURCE_REVISION, tier):
                raise SystemExit(f"{target}@{head.sha}/{tier} is not of {SOURCE_REPOSITORY}@{SOURCE_REVISION}")
            record["storage"] = TIER_STORAGE[backend, tier][0]
            record["tensor_formats"] = tensor_formats(target, head.sha, tree(target, head.sha, tier))
            folder = Path(scratch, tier)
            folder.mkdir()
            write_json(folder / "SOURCE_REVISION.json", record)
            (folder / "README.md").write_text(tier_readme(record), encoding="utf-8", newline="\n")
            local |= {f"{tier}/{name}": folder / name for name in METADATA}
        card = Path(scratch, "README.md")
        card.write_text(repository_readme(backend, {"repository": SOURCE_REPOSITORY, "revision": SOURCE_REVISION},
                                          present), encoding="utf-8", newline="\n")
        local["README.md"] = card
        report = publish_hf_tiers.publish(
            target, local, [], "SW-7388: state each tier's storage and tensor formats (metadata only)", head=head)
    same_weights(target, (head.sha, report["revision"]), "")
    return report["revision"]


def pairs(values: list[str], what: str) -> dict[str, str]:
    found = {}
    for value in values:
        key, sep, item = value.partition("=")
        if not sep or not item:
            raise SystemExit(f"--{what} takes <key>=<value>, got {value!r}")
        if key in found:
            raise SystemExit(f"--{what} {key} is given twice")
        found[key] = item
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    write = commands.add_parser("write")
    write.add_argument("--tier-revision", action="append", default=[], help="<q4|q8>:<backend>=<the commit that published it>")
    write.add_argument("--evidence-revision", action="append", default=[],
                       help="<q4|q8>:<backend>=<the commit the capability run loaded>")
    write.add_argument("--run", action="append", default=[], help="<build>:<backend>=<workflow run id>")
    write.add_argument("--output", type=Path, default=MANIFEST)
    verify = commands.add_parser("check")
    verify.add_argument("--manifest", type=Path, default=MANIFEST)
    verify.add_argument("--hub", action="store_true", help="also compare each tier's two revisions on the Hub")
    fix = commands.add_parser("correct")
    fix.add_argument("--backend", choices=BACKENDS, required=True)
    args = parser.parse_args()
    if args.command == "check":
        check(json.loads(args.manifest.read_text(encoding="utf-8")), hub=args.hub)
        print(f"{args.manifest} is whole" + (", and each tier's two revisions hold the same weights" if args.hub else ""))
        return 0
    if args.command == "correct":
        print(f"{SOURCES['official']['targets'][args.backend]} is now at {correct(args.backend)}")
        return 0
    keyed = lambda values, what: {tuple(key.split(":")): item for key, item in pairs(values, what).items()}  # noqa: E731
    tier_revisions = keyed(args.tier_revision, "tier-revision")
    evidence_revisions = keyed(args.evidence_revision, "evidence-revision")
    runs = keyed(args.run, "run")
    tiers = {(n, b) for n in BUILDS if n != "bf16" for b in BACKENDS}
    if set(tier_revisions) != tiers or set(evidence_revisions) != tiers \
            or set(runs) != {(n, b) for n in BUILDS for b in BACKENDS}:
        raise SystemExit("give --tier-revision and --evidence-revision for q4 and q8 on each backend, and --run for "
                         "each build on each backend")
    command = ["python3", "scripts/release/qwen4_official_manifest.py", "write"]
    command += [f"--tier-revision {name}:{backend}={tier_revisions[name, backend]}" for name, backend in sorted(tiers)]
    command += [f"--evidence-revision {name}:{backend}={evidence_revisions[name, backend]}"
                for name, backend in sorted(tiers)]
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
        "path_convention": "Every file path is relative to the repository root at the build's revision; a tier's "
                           "paths already begin with its subfolder, so do not join subfolder and path.",
        "efforts_note": "reasoning_efforts are those the loaded model offers (its capabilities.reasoning_efforts). "
                        "Thinking off is not an effort: thinking_can_be_disabled (capabilities.supports_thinking) "
                        "says a request may turn it off. default_effort is what a request without an effort gets.",
        "default_effort_source": default_effort()[1],
        "capabilities_note": "capabilities is the loaded model's record, unchanged. max_new_tokens 0 means unspecified "
                             "(TextLlmCapabilities::max_new_tokens): the model declares no cap on a request's "
                             "max_new_tokens, so request validation applies none.",
        "revision_note": "A tier's revision is the commit to download; evidence_revision is the commit its capability "
                         "run loaded. The two differ at most in README.md and SOURCE_REVISION.json files (checked "
                         "through the Hub's tree API by the generator and by `check --hub`).",
        "builds": build_entries(tier_revisions, evidence_revisions, runs),
    }
    check(document)
    args.output.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
