#!/usr/bin/env python3
"""Build the q4, q8 and bf16 tiers of a Qwen4-35B-A3B checkpoint and publish them (SW-7383, SW-7388).

``SOURCES`` lists the checkpoints and, per backend, the SceneWorks repository their tiers go to. A
checkpoint without one is built and checked, never published. Qwen's release itself is published as
q4 and q8 only: its bf16 files stay in Qwen's repository, which ``release/qwen4-official-manifest.json``
names.

``plan`` reads ``$QWEN4_REQUEST``, a JSON object whose keys are all optional::

    {"source": a key of SOURCES ("heretic" or "official"),
     "tiers": a list from q4, q8 and bf16 (all three),
     "publish": true to publish, instead of building, checking and reporting only,
     "differences_run": the id of an earlier run of these profiles whose record `compare` takes,
     "mac_runner": the runner label an MLX job uses, "rw-llm" (the default) or "cv-validation"}

``compare`` compares the source's tensors with Qwen's release, byte for byte, and writes
``DIFFERENCES_FROM_OFFICIAL.json`` (not for Qwen's release itself). It fails if one is in the vision encoder, the lookup table or the
MTP head. Shards the two repositories store with the same digest are not read. The record depends on
nothing but the two pinned revisions, so one of an earlier run serves as well.

``build`` makes one tier after the other in a scratch directory, checks it, publishes it as one commit
to ``<repository>/<tier>/``, and deletes it. q4 and q8 come from the `prepare_snapshot` example. bf16 is
the source's own files with the tokenizer at the root; the Hub copies its weights from the source
repository, so they are not uploaded. Published files are checked against the local digests. A tier
whose files the repository already has is not committed again. ``tiers.json`` lists every file with its
size and SHA-256.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import publish_hf_tiers, stage_pinned_hub_snapshots  # noqa: E402
from scripts.ci.pinned_hub_source import pinned_manifest  # noqa: E402
from scripts.release.qwen4_acceptance import (  # noqa: E402
    OFFICIAL, SNAPSHOT_ENV, RequestError, prepare_tier, read_json, read_request, run_id, snapshot_of, step_output,
    write_json)
from scripts.release.speculative_bench_campaign import hub_pin, safetensors_header  # noqa: E402

SOURCES: dict[str, dict[str, Any]] = {
    "heretic": {
        "pin": "hub:aimeri/Qwen4-35B-A3B-heretic@589cbbc5b9ca330aaed92a76742048c4614c4059",
        "targets": {"mlx": "SceneWorks/qwen4-35b-a3b-heretic-mlx",
                    "candle": "SceneWorks/qwen4-35b-a3b-heretic-candle"},
        "item": "SW-7383",
    },
    "official": {
        "pin": OFFICIAL,
        "targets": {"mlx": "SceneWorks/qwen4-35b-a3b-mlx", "candle": "SceneWorks/qwen4-35b-a3b-candle"},
        "item": "SW-7388",
    },
}
TIERS = {
    "q4": "4-bit projections, experts, MTP head and lookup table; 8-bit token embedding and output head; "
          "bf16 for the rest, vision encoder included",
    "q8": "8-bit projections, experts, MTP head, lookup table, token embedding and output head; bf16 for "
          "the rest, vision encoder included",
    "bf16": "the source's weight files, unchanged",
}
STORAGE = {
    "mlx": "MLX affine groups of 64, with the lookup table in GGML blocks, read by mlx-llm",
    "candle": "GGML blocks (Q8_0, Q4_K and Q4_0), read by candle-llm",
}
#: How each quantized tier stores its tensors, as `stored` writes them, and the formats that are in its files.
TIER_STORAGE = {
    ("mlx", "q4"): ("MLX affine groups of 64: 4-bit projections, experts and MTP head, 8-bit token embedding and "
                    "output head; GGML Q4_0 blocks for the lookup table; bf16 for the rest",
                    {"mlx-affine-4bit-g64", "mlx-affine-8bit-g64", "Q4_0", "BF16", "I64"}),
    ("mlx", "q8"): ("MLX affine groups of 64, 8-bit: projections, experts, MTP head, token embedding and output "
                    "head; GGML Q8_0 blocks for the lookup table; bf16 for the rest",
                    {"mlx-affine-8bit-g64", "Q8_0", "BF16", "I64"}),
    ("candle", "q4"): ("GGML blocks: Q4_K projections, experts and MTP head, Q8_0 token embedding and output head, "
                       "Q4_0 lookup table; bf16 for the rest",
                       {"Q4_K", "Q4_0", "Q8_0", "BF16", "I64"}),
    ("candle", "q8"): ("GGML Q8_0 blocks: projections, experts, MTP head, lookup table, token embedding and output "
                       "head; bf16 for the rest",
                       {"Q8_0", "BF16", "I64"}),
}
#: The licence both checkpoints declare.
LICENSE = "Apache-2.0"
DIFFERENCES = "DIFFERENCES_FROM_OFFICIAL.json"
DOCUMENTS = ("README.md", "SOURCE_REVISION.json")
#: Files of the source that a bf16 tier has its own version of.
NOT_COPIED = {".gitattributes", "README.md"}
NEEDED = {"config.json", "generation_config.json", "processor_config.json", "tokenizer.json",
          "tokenizer_config.json", "model.safetensors.index.json", "LICENSE", *DOCUMENTS}
#: What a q4 or q8 tier quantizes: these matrices at its own width, the vocabulary's at 8 bits, and the
#: rows of the lookup table. `write_qwen4_tier` (mlx-llm) and `prepare_hf` (candle-llm) have the recipe.
BODY = re.compile(
    r"\.(linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|self_attn\.[qkvo]_proj"
    r"|mlp\.shared_expert\.(gate|up|down)_proj)\.weight$"
    r"|\.mlp\.experts\.(gate_up|down)_proj$|^mtp\.fc_(embedding|hidden)\.weight$")
VOCABULARY = {"lm_head.weight", "model.language_model.embed_tokens.weight"}
TABLE_ROWS = ".ngram_embedding.shard_"
#: Where no difference from Qwen's release is accepted.
PROTECTED = {
    "vision encoder": lambda name: name.startswith("model.visual."),
    "lookup table": lambda name: ".ple.ple_embedding." in name,
    "MTP head": lambda name: name.startswith("mtp."),
}


def plan(environ: dict[str, str]) -> dict[str, Any]:
    request = read_request(environ, {"source", "tiers", "publish", "differences_run"})
    source, tiers = request.get("source", "heretic"), request.get("tiers", list(TIERS))
    publish = request.get("publish", False)
    if source not in SOURCES:
        raise RequestError(f"source must be one of {sorted(SOURCES)}")
    if not isinstance(tiers, list) or not tiers or any(tier not in TIERS for tier in tiers):
        raise RequestError(f"tiers must be a list from {list(TIERS)}")
    if type(publish) is not bool:
        raise RequestError("publish must be true or false")
    if publish and not SOURCES[source]["targets"]:
        raise RequestError(f"no repository is approved for the tiers of {source!r}: they are not published")
    if publish and source == "official" and "bf16" in tiers:
        raise RequestError("Qwen's bf16 files stay in Qwen's repository: publish only q4 and q8 of the official source")
    if "differences_run" in request and source == "official":
        raise RequestError("Qwen's release has no differences from itself")
    earlier = {"differences_run": run_id(request, "differences_run")} if "differences_run" in request else {}
    snapshot, pin = hub_pin(SOURCES[source]["pin"], environ, "source")
    return {**earlier, "source": source, "tiers": [tier for tier in TIERS if tier in tiers], "publish": publish,
            "snapshot": snapshot,
            # The shape scripts/ci/stage_pinned_hub_snapshots.py stages.
            "asset_setup": "hub-snapshots", "hub_snapshots": {SNAPSHOT_ENV: pin}}


def digest_of(sibling: dict[str, Any]) -> str:
    return (sibling.get("lfs") or {}).get("sha256") or sibling["blobId"]


def tensors(snapshot: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    found = {}
    for file in files:
        start, header = safetensors_header(snapshot / file)
        for name, entry in header.items():
            if name != "__metadata__":
                found[name] = {**entry, "file": file, "start": start + entry["data_offsets"][0]}
    return found


def same_bytes(folders: tuple[Path, Path], entries: tuple[dict[str, Any], dict[str, Any]]) -> bool:
    begin, end = entries[0]["data_offsets"]
    with (folders[0] / entries[0]["file"]).open("rb") as a, (folders[1] / entries[1]["file"]).open("rb") as b:
        a.seek(entries[0]["start"])
        b.seek(entries[1]["start"])
        left = end - begin
        while left:
            count = min(left, 16 * 1024 * 1024)
            block = a.read(count)
            if len(block) != count or block != b.read(count):
                return False
            left -= count
    return True


def differences(pins: tuple[dict[str, str], dict[str, str]], folders: tuple[Path, Path],
                inventories: tuple[dict, dict]) -> dict[str, Any]:
    """Every tensor that differs between Qwen's release and a checkpoint made from it, both in
    `folders` as far as their shards differ."""
    shards = [{name: digest_of(row) for name, row in inventory.items() if name.endswith(".safetensors")}
              for inventory in inventories]
    changed = [sorted(name for name in mine if other.get(name) != mine[name])
               for mine, other in (shards, shards[::-1])]
    theirs, ours = (tensors(folder, files) for folder, files in zip(folders, changed))
    rows = []
    for name in sorted(theirs.keys() | ours.keys()):
        a, b = theirs.get(name), ours.get(name)
        if a is None or b is None:
            change = "added" if a is None else "removed"
        elif (a["dtype"], a["shape"]) != (b["dtype"], b["shape"]):
            change = "another type or shape"
        elif same_bytes(folders, (a, b)):
            continue
        else:
            change = "other values"
        entry = b or a
        rows.append({"tensor": name, "change": change, "file": entry["file"], "dtype": entry["dtype"],
                     "shape": entry["shape"]})
    return {
        "official": {key: pins[0][key] for key in ("repository", "revision")},
        "source": {key: pins[1][key] for key in ("repository", "revision")},
        "shards": len(shards[1]),
        "shards_with_the_same_digest": len(shards[1]) - len(changed[1]),
        "tensors_compared_byte_for_byte": len(theirs.keys() & ours.keys()),
        "different_tensors": rows,
        "different_in": {part: sum(inside(row["tensor"]) for row in rows) for part, inside in PROTECTED.items()},
        "other_files_that_differ": sorted(
            name for name in inventories[0].keys() | inventories[1].keys()
            if not name.endswith(".safetensors")
            and (name not in inventories[0] or name not in inventories[1]
                 or digest_of(inventories[0][name]) != digest_of(inventories[1][name]))),
    }


def compare(output: Path) -> bool:
    document = read_json(output / "plan.json")
    if document["source"] == "official":
        print("the source is Qwen's release itself")
        return True
    if "differences_run" in document:
        # The workflow has put that run's artifact here.
        earlier = output / "differences-run"
        check_differences(earlier, document["hub_snapshots"][SNAPSHOT_ENV])
        shutil.copyfile(earlier / DIFFERENCES, output / DIFFERENCES)
        print(f"took {DIFFERENCES} of run {document['differences_run']}")
        return True
    environ = dict(os.environ)
    _, official = hub_pin(OFFICIAL, environ, "official")
    source = document["hub_snapshots"][SNAPSHOT_ENV]
    inventories = tuple(pinned_manifest(pin["repository"], pin["revision"])[2] for pin in (official, source))
    # Only the shards that differ are needed of Qwen's release: a runner may hold the rest or not.
    changed = {name: row for name, row in inventories[0].items() if name.endswith(".safetensors")
               and (name not in inventories[1] or digest_of(inventories[1][name]) != digest_of(row))}
    hub = stage_pinned_hub_snapshots.hub_root(environ)
    folder = Path(document["snapshot"])
    if changed:
        receipt = stage_pinned_hub_snapshots.stage(
            {"official": official}, hub, manifest=lambda *_: (None, None, changed))
        folder = Path(receipt["official"]["path"])
    record = differences((official, source), (folder, Path(document["snapshot"])), inventories)
    write_json(output / DIFFERENCES, record)
    print(f"{len(record['different_tensors'])} tensors differ from Qwen's release:")
    for row in record["different_tensors"]:
        print(f"  {row['tensor']} {row['shape']}: {row['change']}")
    refused = [part for part, count in record["different_in"].items() if count]
    if refused:
        print(f"::error::tensors differ in the {' and the '.join(refused)}")
    return not refused


def stored(tier: str, backend: str, name: str, source: dict[str, Any]) -> dict[str, tuple[str, list[int]]]:
    """The tensors a tier holds for the tensor `name` of the source, with their type and shape. One that
    is not quantized keeps all three, and its bytes."""
    table = TABLE_ROWS in name
    if tier == "bf16" or not (table or name in VOCABULARY or BODY.search(name)):
        return {name: (source["dtype"], source["shape"])}
    *rows, width = source["shape"]
    bits = 8 if name in VOCABULARY else int(tier[1:])
    if backend == "mlx" and not table:
        stem = name.removesuffix(".weight")
        groups = [*rows, width // 64]
        return {f"{stem}.weight": ("U32", [*rows, width * bits // 32]),
                f"{stem}.scales": ("BF16", groups), f"{stem}.biases": ("BF16", groups)}
    # GGML blocks (values, bytes): Q8_0, Q4_K, and Q4_0 in the table or where Q4_K does not divide a row.
    values, size = (32, 34) if bits == 8 else (32, 18) if table or width % 256 else (256, 144)
    return {name: ("U8", [*rows, -(-width // values), size])}


def check_tier(tier: str, backend: str, files: dict[str, Path], snapshot: Path,
               source: dict[str, dict[str, Any]]) -> None:
    """Refuse a tier that is not a whole snapshot by itself, made from `snapshot`, whose `tensors` are
    `source`: what is quantized has the tier's format, and the rest is the source's, byte for byte."""
    missing = NEEDED - files.keys()
    if missing:
        raise RequestError(f"{tier} has no {sorted(missing)}")
    index = read_json(files["model.safetensors.index.json"])["weight_map"]
    weights = {name for name in files if name.endswith(".safetensors")}
    if weights != set(index.values()):
        raise RequestError(f"{tier}: the index and the files differ: {sorted(weights ^ set(index.values()))}")
    held = {}
    for file in sorted(weights):
        found = tensors(files[file].parent, [files[file].name])
        if found.keys() != {name for name, holder in index.items() if holder == file}:
            raise RequestError(f"{tier}: the index does not have the tensors of {file}")
        if max(row["start"] + row["data_offsets"][1] - row["data_offsets"][0] for row in found.values()) \
                != files[file].stat().st_size:
            raise RequestError(f"{tier}: {file} is cut off")
        held |= found
    expected = {made: (name, *form) for name, row in source.items()
                for made, form in stored(tier, backend, name, row).items()}
    if held.keys() != expected.keys():
        raise RequestError(f"{tier}: not the source's tensors: {sorted(held.keys() ^ expected.keys())[:5]}")
    for made, (name, dtype, shape) in expected.items():
        row, original = held[made], source[name]
        if (row["dtype"], row["shape"]) != (dtype, shape):
            raise RequestError(f"{tier}: {made} is {row['dtype']} {row['shape']}, not {dtype} {shape}")
        # bf16 is the source's own files.
        if (dtype, shape) == (original["dtype"], original["shape"]) and files[row["file"]] != snapshot / original["file"] \
                and not same_bytes((snapshot, files[row["file"]].parent), (original, row)):
            raise RequestError(f"{tier}: {made} does not have the source's values")
    bits = read_json(files["config.json"]).get("quantization", {}).get("bits")
    if bits != {"q4": 4, "q8": 8, "bf16": None}[tier]:
        raise RequestError(f"{tier}: config.json says {bits} bits")


def check_differences(output: Path, source: dict[str, str]) -> None:
    """Refuse a record in `output` that is not of `source` and Qwen's release, or has a difference in a
    protected part."""
    record = read_json(output / DIFFERENCES) if (output / DIFFERENCES).is_file() else {}
    pins = {"source": f"{source['repository']}@{source['revision']}", "official": OFFICIAL.removeprefix("hub:")}
    for key, pin in pins.items():
        if record.get(key) != dict(zip(("repository", "revision"), pin.split("@"))):
            raise RequestError(f"{DIFFERENCES} is not of {pin}")
    if record.get("different_in") != dict.fromkeys(PROTECTED, 0):
        raise RequestError(f"{DIFFERENCES} has differences in a protected part: {record.get('different_in')}")


def documents(folder: Path, tier: str, backend: str, source: dict[str, str]) -> None:
    """The tier's own README and SOURCE_REVISION.json, in `folder`."""
    commit = os.environ.get("GITHUB_SHA", "")
    if tier == "bf16":
        recipe = "none: the source's files, with tokenizer-compat/tokenizer.json also at the root"
    else:
        recipe = f"{backend}-llm's `prepare_snapshot <source> <folder> {tier}`"
    record = {
        "source_repo": source["repository"], "source_revision": source["revision"], "license": LICENSE,
        "tier": tier, "content": TIERS[tier], "recipe": recipe,
        "storage": "bf16" if tier == "bf16" else TIER_STORAGE[backend, tier][0],
        "producer": "SceneWorks/inference", "producer_revision": commit,
        "workflow_run": f"{os.environ.get('GITHUB_SERVER_URL', '')}/{os.environ.get('GITHUB_REPOSITORY', '')}"
                        f"/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}",
    }
    write_json(folder / "SOURCE_REVISION.json", record)
    (folder / "README.md").write_text(tier_readme(record), encoding="utf-8", newline="\n")


def tier_readme(record: dict[str, Any]) -> str:
    """A tier folder's README, from its SOURCE_REVISION.json `record`."""
    formats = record.get("tensor_formats")
    counted = ("- Tensor formats in the weight files: "
               + ", ".join(f"{form} ({count})" for form, count in formats.items()) + ".\n") if formats else ""
    return (f"# `{record['tier']}/`\n\n"
            f"SceneWorks made this folder from `{record['source_repo']}` at revision `{record['source_revision']}` "
            f"with SceneWorks/inference at `{record['producer_revision']}`.\n\n"
            f"- Content: {record['content']}.\n- Recipe: {record['recipe']}.\n- Storage: {record['storage']}.\n"
            f"{counted}\n"
            "The folder is a whole snapshot: config, tokenizer, weights and lookup table.\n\n"
            f"License: {record['license']}, see `LICENSE`.\n")


def repository_readme(backend: str, source: dict[str, str], present: set[str]) -> str:
    """The card of a repository with the tiers `present`. It says nothing about one run, so that a rerun
    does not change it."""
    tiers = "\n".join(f"- `{tier}/`: {text}." for tier, text in TIERS.items() if tier in present)
    if official(source):
        provenance = ("The source is Qwen's release itself; its bf16 weights are in that repository at this "
                      "revision and are not copied here.\n\n")
    else:
        provenance = (f"`{DIFFERENCES}` lists every tensor in which the source differs from Qwen's release, "
                      "`Qwen/Qwen4-35B-A3B`. None is in the vision encoder, the lookup table or the MTP head.\n\n")
    return (f"---\nlicense: {LICENSE.lower()}\nbase_model: {source['repository']}\n"
            "base_model_relation: quantized\npipeline_tag: image-text-to-text\n---\n\n"
            f"# {source['repository'].split('/')[1]} for SceneWorks ({backend})\n\n"
            f"Tiers of [`{source['repository']}`](https://huggingface.co/{source['repository']}/tree/"
            f"{source['revision']}) at revision `{source['revision']}`, for {backend}-llm in SceneWorks/inference. "
            f"q4 and q8 are {STORAGE[backend]}; other software may not load them.\n\n{tiers}\n\n"
            "Each folder is a whole snapshot and has a `SOURCE_REVISION.json` with its recipe. "
            f"{provenance}License: {LICENSE}, see `LICENSE`.\n")


def official(source: dict[str, str]) -> bool:
    """Whether `source` is Qwen's release, which has no differences from itself."""
    return f"hub:{source['repository']}@{source['revision']}" == OFFICIAL


def keep_published(repository: str, info: Any, tier: str, files: dict[str, Path], digests: dict[str, tuple],
                   scratch: Path) -> None:
    """If `repository`, at its revision `info`, has this tier's files already, take its README and SOURCE_REVISION.json instead of
    this run's, so that nothing is committed and the tier keeps the record of the run that made it."""
    from huggingface_hub import hf_hub_download

    remote = {row.rfilename.removeprefix(f"{tier}/"): row for row in info.siblings or []
              if row.rfilename.startswith(f"{tier}/")}
    if remote.keys() != files.keys() or not all(
            publish_hf_tiers.matches(remote[name], *digests[name]) for name in files if name not in DOCUMENTS):
        return
    published = {name: Path(hf_hub_download(repository, f"{tier}/{name}", revision=info.sha,
                                            local_dir=scratch / "published")) for name in DOCUMENTS}
    old, new = (read_json(where["SOURCE_REVISION.json"]) for where in (published, files))
    if all(old.get(key) == new[key] for key in ("source_repo", "source_revision", "tier", "recipe")):
        print(f"{repository} has {tier} already, from {old['workflow_run']}", flush=True)
        for name, path in published.items():
            files[name], digests[name] = path, publish_hf_tiers.file_digests(path)


def build(output: Path, backend: str, preparer: Path, scratch: Path) -> None:
    document, snapshot = read_json(output / "plan.json"), snapshot_of(output)
    source = document["hub_snapshots"][SNAPSHOT_ENV]
    target = SOURCES[document["source"]]["targets"].get(backend)
    if document["publish"] and not official(source):
        check_differences(output, source)
    receipt = read_json(output / "hub-snapshots-receipt.json")["snapshots"][SNAPSHOT_ENV]
    staged = {row["path"]: row for row in receipt["files"]}
    source_tensors = tensors(snapshot, sorted(name for name in staged if name.endswith(".safetensors")))
    # Preparing a tier with MLX needs the Mac's GPU to itself. Publishing one does not.
    wrapper = [sys.executable, "-I", str(REPOSITORY / "scripts/ci/inference_metal_launcher.py"),
               "--wait-seconds", "21600", "--"] if backend == "mlx" else []
    report = {"source": {key: source[key] for key in ("repository", "revision")}, "backend": backend,
              "inference_revision": os.environ.get("GITHUB_SHA"), "repository": target if document["publish"] else None,
              "tiers": {}}
    for tier in document["tiers"]:
        folder = scratch / tier
        if tier == "bf16":
            folder.mkdir(parents=True)
            files = {name: snapshot / name for name in staged if name not in NOT_COPIED}
            files["tokenizer.json"] = snapshot / "tokenizer-compat" / "tokenizer.json"
        else:
            prepare_tier(preparer, snapshot, folder, tier, wrapper)
            files = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*") if path.is_file()}
            files["LICENSE"] = snapshot / "LICENSE"
        documents(folder, tier, backend, source)
        files |= {name: folder / name for name in DOCUMENTS}
        if document["publish"]:
            publish_hf_tiers.clean_tree(folder)
        check_tier(tier, backend, files, snapshot, source_tensors)
        digests = {}
        for name, path in files.items():
            # Staging has just read the source's files and checked these digests.
            row = staged.get(path.relative_to(snapshot).as_posix()) if path.is_relative_to(snapshot) else None
            digests[name] = ((row["bytes"], row["digest"], "") if row and row["kind"] == "lfs_sha256"
                             else publish_hf_tiers.file_digests(path))
        entry = {"revision": None}
        if document["publish"]:
            from huggingface_hub import HfApi

            # The card and the commit are both made for this revision.
            head = publish_hf_tiers.repository_head(HfApi(), target)
            keep_published(target, head, tier, files, digests, scratch)
            present = {row.rfilename.split("/")[0] for row in head.siblings or []} | {tier}
            root = {"LICENSE": snapshot / "LICENSE", "README.md": scratch / "README.md"}
            if not official(source):
                root[DIFFERENCES] = output / DIFFERENCES
            root["README.md"].write_text(repository_readme(backend, source, present), encoding="utf-8", newline="\n")
            local = {f"{tier}/{name}": path for name, path in files.items()} | root
            known = {f"{tier}/{name}": digest for name, digest in digests.items()}
            known |= {name: publish_hf_tiers.file_digests(path) for name, path in root.items()}
            entry["revision"] = publish_hf_tiers.publish(
                target, local, [tier],
                f"{SOURCES[document['source']]['item']}: {tier} tier (inference {os.environ.get('GITHUB_SHA', '')})",
                digests=known, copy_from=(source["repository"], source["revision"]), head=head)["revision"]
        entry["bytes"] = sum(digest[0] for digest in digests.values())
        entry["files"] = [{"path": f"{tier}/{name}", "size": digests[name][0], "sha256": digests[name][1]}
                          for name in sorted(files)]
        report["tiers"][tier] = entry
        write_json(output / "tiers.json", report)  # after each tier, so a failure keeps the finished ones
        shutil.rmtree(folder)
    summary = markdown(report)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(summary)


def markdown(report: dict[str, Any]) -> str:
    lines = [f"## {report['source']['repository']} for {report['backend']}", "",
             f"Published to `{report['repository']}`." if report["repository"] else "Not published: a dry run.", "",
             "| tier | bytes | files | commit |", "|---|---|---|---|"]
    lines += [f"| {tier} | {entry['bytes']} | {len(entry['files'])} | {entry['revision'] or '-'} |"
              for tier, entry in report["tiers"].items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "compare", "build"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name == "build":
            command.add_argument("--backend", choices=list(STORAGE), required=True)
            command.add_argument("--preparer", type=Path, required=True)
            command.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    try:
        if args.command == "plan":
            document = plan(dict(os.environ))
            write_json(args.output / "plan.json", document)
            print(json.dumps(document, indent=2))
            step_output("differences_run", document.get("differences_run", ""))
            if document["publish"]:
                from huggingface_hub import HfApi

                print("Hugging Face identity:", HfApi().whoami()["name"])
        elif args.command == "compare":
            return 0 if compare(args.output) else 1
        else:
            build(args.output, args.backend, args.preparer.resolve(), args.scratch)
    except RequestError as error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
