#!/usr/bin/env python3
"""Build, check, publish and verify the q4, q8 and bf16 tiers of Gemma 4 describers (SW-7414).

``SOURCES`` lists the Gemma 4 checkpoints (31B dense and 26B-A4B MoE) and, per backend, the
SceneWorks repository their tiers go to. A checkpoint without targets (``official-31b`` and
``official-26b-a4b``) is built and checked, never published.

``plan`` reads ``$GEMMA4_REQUEST``, a JSON object whose keys are all optional::

    {"source": a key of SOURCES ("31b"),
     "tiers": a list from q4, q8 and bf16 (all three),
     "publish": true to publish, instead of building, checking and reporting only,
     "differences_run": the id of an earlier run of these profiles whose record `compare` takes,
     "mac_runner": the runner label an MLX job uses, "rw-llm" (the default) or "cv-validation"}

``compare`` compares the source's tensors with Google's official Gemma 4 release, byte for byte,
and writes ``DIFFERENCES_FROM_OFFICIAL.json``. It fails if any differing tensor is in the vision
encoder (``model.vision_tower.*``), the vision projector (``model.embed_vision.*``) or the token
embedding (``VOCABULARY``: ``model.language_model.embed_tokens.weight``, ``lm_head.weight``,
``model.language_model.lm_head.weight``). Shards the two
repositories store with the same Hub digest are not read. The record depends on nothing but the
two pinned revisions, so one from an earlier run serves as well.

``build`` makes one tier after the other in a scratch directory, checks every tensor dtype, shape,
byte payload and ``config.json`` quantization block, publishes it as one commit to
``<repository>/<tier>/``, and deletes the scratch copy. q4 and q8 come from the ``prepare_snapshot``
example. bf16 is the source's own files; the Hub copies its weights from the source repository, so
they are not uploaded. Neither Google's nor huihui-ai's Gemma 4 repositories include a ``LICENSE``
file (they declare ``license: apache-2.0`` in ``README.md``), so every published tier and repository
root includes the verbatim Apache-2.0 ``LICENSE`` alongside ``SOURCE_REVISION.json`` and
``README.md``. Published files are verified against the local digests, and a tier whose files the
repository already holds is not committed again. ``tiers.json`` lists every file with its size and
SHA-256.

``plan-verify`` and ``verify`` stage each published tier from the SceneWorks repository at a pinned
40-character ``revision`` and verify a real-weight load plus a short image description request on
its backend (Candle/CUDA or MLX) via ``run_conversations``::

    {"source": "31b" or "26b-a4b",
     "revision": "<40-hex published HF commit SHA>",
     "tiers": a list from q4, q8 and bf16 (all three),
     "memory_cap_gib": optional MLX footprint cap override,
     "mac_runner": "rw-llm" (the default) or "cv-validation"}
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import publish_hf_tiers, stage_pinned_hub_snapshots  # noqa: E402
from scripts.ci.pinned_hub_source import pinned_manifest  # noqa: E402
from scripts.ci.qwen38_full_tiers import headroom  # noqa: E402
from scripts.release import qwen4_acceptance, speculative_bench_campaign  # noqa: E402
from scripts.release.qwen4_acceptance import (  # noqa: E402
    DEVICE_MARGIN_BYTES, GIB, IMAGE, MAC_RUNNERS, RequestError, read_json, run_id, run_on_card,
    snapshot_of, step_output, write_json,
)
from scripts.release.speculative_bench_campaign import hub_pin, safetensors_header  # noqa: E402

REQUEST_ENV = "GEMMA4_REQUEST"
SNAPSHOT_ENV = "GEMMA4_SNAPSHOT"

OFFICIAL_31B = "hub:google/gemma-4-31B-it@842da3794eaa0b77d5f08bae87a17459d91ff475"
OFFICIAL_26B = "hub:google/gemma-4-26B-A4B-it@4d7ae4984b7db7de8f8457170b3f1a419ee76d52"

SOURCES: dict[str, dict[str, Any]] = {
    "31b": {
        "pin": "hub:huihui-ai/Huihui-gemma-4-31B-it-abliterated-v2@7db456efccc577dbd137aaed1fa6aaba086f260c",
        "official": OFFICIAL_31B,
        "targets": {
            "mlx": "SceneWorks/gemma-4-31b-it-abliterated-v2-mlx",
            "candle": "SceneWorks/gemma-4-31b-it-abliterated-v2-candle",
        },
        "tier_gb": {"q4": 24, "q8": 40, "bf16": 64},
    },
    "26b-a4b": {
        "pin": "hub:huihui-ai/Huihui-gemma-4-26B-A4B-it-abliterated@bfa658000df7d734e0946595ab832abb7e34b1be",
        "official": OFFICIAL_26B,
        "targets": {
            "mlx": "SceneWorks/gemma-4-26b-a4b-it-abliterated-mlx",
            "candle": "SceneWorks/gemma-4-26b-a4b-it-abliterated-candle",
        },
        "tier_gb": {"q4": 20, "q8": 34, "bf16": 54},
    },
    "official-31b": {
        "pin": OFFICIAL_31B,
        "official": None,
        "targets": {},
        "tier_gb": {"q4": 24, "q8": 40, "bf16": 64},
    },
    "official-26b-a4b": {
        "pin": OFFICIAL_26B,
        "official": None,
        "targets": {},
        "tier_gb": {"q4": 20, "q8": 34, "bf16": 54},
    },
}

TIERS = {
    "q4": "4-bit decoder projections and MoE expert banks; 8-bit token embedding (and untied output head, "
          "if present); bf16 for the vision encoder, vision projector, router, norms and scalars",
    "q8": "8-bit decoder projections, MoE expert banks and token embedding (and untied output head, if "
          "present); bf16 for the vision encoder, vision projector, router, norms and scalars",
    "bf16": "the source's weight files, unchanged",
}
STORAGE = {
    "mlx": "MLX affine groups of 64, read by mlx-llm",
    "candle": "GGML blocks (Q8_0, Q4_K and Q4_0), read by candle-llm",
}
#: The licence both upstream checkpoints declare in their model cards.
LICENSE = "Apache-2.0"
DIFFERENCES = "DIFFERENCES_FROM_OFFICIAL.json"
DOCUMENTS = ("README.md", "SOURCE_REVISION.json")
#: Files of the source that a bf16 tier replaces with its own version. Dot-prefixed metadata files
#: (such as `.gitattributes` and `.eval_results/...`) are also excluded from bf16 tiers.
NOT_COPIED = {".gitattributes", "README.md"}
#: Required metadata and sidecar files present in every Gemma 4 tier snapshot.
NEEDED = {
    "config.json", "generation_config.json", "processor_config.json", "chat_template.jinja",
    "tokenizer.json", "tokenizer_config.json", "LICENSE", *DOCUMENTS,
}
#: Decoder projections and 3-D stacked MoE expert banks quantized at the tier's own width (4-bit in
#: q4, 8-bit in q8). Matches `llama::loads_quantized` (candle-llm) and `write_gemma4_tier` (mlx-llm).
BODY = re.compile(
    r"^model\.language_model\.layers\.\d+\.("
    r"self_attn\.[qkvo]_proj\.weight"
    r"|mlp\.(gate|up|down)_proj\.weight"
    r"|experts\.(gate_up|down)_proj"
    r")$"
)
#: Vocabulary matrices stored at 8 bits in both q4 and q8 tiers.
VOCABULARY = {
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.lm_head.weight",
}
#: Vision encoder and projector prefixes kept BF16 in every tier (F32/F16 sources are cast to BF16
#: in q4 and q8 by both `candle-llm/src/prepare.rs` and `mlx-llm/src/snapshot.rs`).
VISION_PREFIXES = ("model.vision_tower.", "model.embed_vision.")
#: Parts of the checkpoint where no difference from Google's official release is accepted.
PROTECTED = {
    "vision encoder": lambda name: name.startswith("model.vision_tower."),
    "vision projector": lambda name: name.startswith("model.embed_vision."),
    "token embedding": lambda name: name in VOCABULARY,
}
#: Footprint cap (GiB) when preparing a Gemma 4 tier with MLX (one 2.8 GB embedding + 4 GB chunk).
PREPARE_CAP_GIB = 24
#: Default extra headroom (GiB) beyond the weights for a short MLX verification run.
VERIFY_MLX_MARGIN_GIB = 16
#: Maximum MLX verification footprint cap (GiB) on a 128 GiB runner.
VERIFY_MLX_MAX_CAP_GIB = 110


def read_request(environ: dict[str, str], allowed: set[str]) -> dict[str, Any]:
    """``$GEMMA4_REQUEST``, whose keys are `allowed` and the workflow's own `mac_runner`."""
    try:
        request = json.loads(environ.get(REQUEST_ENV, "").strip() or "{}")
    except json.JSONDecodeError as error:
        raise RequestError(f"{REQUEST_ENV} is not JSON: {error}") from error
    if not isinstance(request, dict):
        raise RequestError(f"{REQUEST_ENV} must be a JSON object")
    unknown = set(request) - allowed - {"mac_runner"}
    if unknown:
        raise RequestError(f"{REQUEST_ENV} has unknown keys {sorted(unknown)}")
    if request.get("mac_runner", "rw-llm") not in MAC_RUNNERS:
        raise RequestError(f"mac_runner must be one of {MAC_RUNNERS}")
    return request


def plan(environ: dict[str, str]) -> dict[str, Any]:
    """Validate ``$GEMMA4_REQUEST`` for tier building, comparison and optional publication."""
    request = read_request(environ, {"source", "tiers", "publish", "differences_run"})
    source = request.get("source", "31b")
    tiers = request.get("tiers", list(TIERS))
    publish = request.get("publish", False)
    if source not in SOURCES:
        raise RequestError(f"source must be one of {sorted(SOURCES)}")
    if not isinstance(tiers, list) or not tiers or any(tier not in TIERS for tier in tiers):
        raise RequestError(f"tiers must be a list from {list(TIERS)}")
    if type(publish) is not bool:
        raise RequestError("publish must be true or false")
    if publish and not SOURCES[source]["targets"]:
        raise RequestError(f"no repository is approved for the tiers of {source!r}: they are not published")
    if "differences_run" in request and SOURCES[source]["official"] is None:
        raise RequestError("Google's release has no differences from itself")
    earlier = {"differences_run": run_id(request, "differences_run")} if "differences_run" in request else {}
    snapshot, pin = hub_pin(SOURCES[source]["pin"], environ, "source")
    return {
        **earlier,
        "source": source,
        "tiers": [tier for tier in TIERS if tier in tiers],
        "publish": publish,
        "snapshot": snapshot,
        # The shape scripts/ci/stage_pinned_hub_snapshots.py stages.
        "asset_setup": "hub-snapshots",
        "hub_snapshots": {SNAPSHOT_ENV: pin},
    }


def plan_verify(environ: dict[str, str], backend: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate ``$GEMMA4_REQUEST`` for post-publish real-weight verification of published tiers."""
    request = read_request(environ, {"source", "revision", "tiers", "memory_cap_gib"})
    source = request.get("source", "31b")
    if source not in SOURCES or backend not in SOURCES[source]["targets"]:
        approved = sorted(key for key, spec in SOURCES.items() if backend in spec["targets"])
        raise RequestError(f"source must be one of {approved} for published {backend} verification")
    revision = request.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise RequestError("revision must be a 40-character lowercase hexadecimal Hugging Face commit SHA")
    tiers = request.get("tiers", list(TIERS))
    if not isinstance(tiers, list) or not tiers or any(tier not in TIERS for tier in tiers):
        raise RequestError(f"tiers must be a list from {list(TIERS)}")
    cap = request.get("memory_cap_gib")
    if cap is not None and (type(cap) not in (int, float) or not 8 <= cap <= VERIFY_MLX_MAX_CAP_GIB):
        raise RequestError(f"memory_cap_gib must be a number from 8 to {VERIFY_MLX_MAX_CAP_GIB}")
    ordered = [tier for tier in TIERS if tier in tiers]
    target = SOURCES[source]["targets"][backend]
    hub_snapshots: dict[str, dict[str, str]] = {}
    snapshots: dict[str, str] = {}
    for tier in ordered:
        env_key = f"GEMMA4_VERIFY_{tier.upper()}"
        path, pin = hub_pin(f"hub:{target}@{revision}/{tier}", environ, tier)
        hub_snapshots[env_key] = pin
        snapshots[tier] = path
    document: dict[str, Any] = {
        "source": source,
        "backend": backend,
        "repository": target,
        "revision": revision,
        "tiers": ordered,
        "snapshots": snapshots,
        "asset_setup": "hub-snapshots",
        "hub_snapshots": hub_snapshots,
    }
    if cap is not None:
        document["memory_cap_gib"] = cap
    return document, verify_scenario()


def verify_scenario() -> dict[str, Any]:
    """One short multimodal image-description request proving end-to-end load + vision + decode."""
    image = str(REPOSITORY / IMAGE)
    if not Path(image).is_file():
        raise RequestError(f"image {image} does not exist")
    return {
        "conversations": [{
            "id": "describe",
            "thinking": "off",
            "sampling": "greedy",
            "seed": 0,
            "speculative": "off",
            "max_new_tokens": 64,
            "turns": [{
                "images": [image],
                "text": "Describe the photograph in one concise sentence, naming the animal.",
            }],
        }]
    }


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
    """Every tensor that differs between Google's official Gemma 4 release and a checkpoint derived
    from it, both in `folders` as far as their shards differ."""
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
        rows.append({
            "tensor": name,
            "change": change,
            "file": entry["file"],
            "dtype": entry["dtype"],
            "shape": entry["shape"],
        })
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
    source_key = document["source"]
    official_spec = SOURCES[source_key]["official"]
    if official_spec is None:
        print("the source is Google's official release itself")
        return True
    if "differences_run" in document:
        # The workflow has put that run's artifact here.
        earlier = output / "differences-run"
        check_differences(earlier, source_key, document["hub_snapshots"][SNAPSHOT_ENV])
        shutil.copyfile(earlier / DIFFERENCES, output / DIFFERENCES)
        print(f"took {DIFFERENCES} of run {document['differences_run']}")
        return True
    environ = dict(os.environ)
    _, official = hub_pin(official_spec, environ, "official")
    source = document["hub_snapshots"][SNAPSHOT_ENV]
    inventories = tuple(pinned_manifest(pin["repository"], pin["revision"])[2] for pin in (official, source))
    # Only the shards that differ are needed of Google's release: a runner may hold the rest or not.
    changed = {
        name: row for name, row in inventories[0].items()
        if name.endswith(".safetensors")
        and (name not in inventories[1] or digest_of(inventories[1][name]) != digest_of(row))
    }
    hub = stage_pinned_hub_snapshots.hub_root(environ)
    folder = Path(document["snapshot"])
    if changed:
        receipt = stage_pinned_hub_snapshots.stage(
            {"official": official}, hub, manifest=lambda *_: (None, None, changed))
        folder = Path(receipt["official"]["path"])
    record = differences((official, source), (folder, Path(document["snapshot"])), inventories)
    write_json(output / DIFFERENCES, record)
    print(f"{len(record['different_tensors'])} tensors differ from Google's official release:")
    for row in record["different_tensors"]:
        print(f"  {row['tensor']} {row['shape']}: {row['change']}")
    refused = [part for part, count in record["different_in"].items() if count]
    if refused:
        print(f"::error::tensors differ in the {' and the '.join(refused)}")
    return not refused


def is_vision(name: str) -> bool:
    return name.startswith(VISION_PREFIXES)


def stored(tier: str, backend: str, name: str, source: dict[str, Any]) -> dict[str, tuple[str, list[int]]]:
    """The tensors a tier holds for the tensor `name` of the source, with their type and shape.

    Unquantized tensors keep their shape and (except F32/F16 vision weights cast to BF16 in q4/q8
    tiers by both `candle-llm/src/prepare.rs` and `mlx-llm/src/snapshot.rs`) their dtype and bytes.
    """
    if tier == "bf16":
        return {name: (source["dtype"], source["shape"])}
    if is_vision(name):
        dtype = "BF16" if source["dtype"] in ("F32", "F16") else source["dtype"]
        return {name: (dtype, source["shape"])}
    if not (name in VOCABULARY or BODY.search(name)):
        return {name: (source["dtype"], source["shape"])}
    *rows, width = source["shape"]
    bits = 8 if name in VOCABULARY else int(tier[1:])
    if backend == "mlx":
        stem = name.removesuffix(".weight")
        groups = [*rows, width // 64]
        return {
            f"{stem}.weight": ("U32", [*rows, width * bits // 32]),
            f"{stem}.scales": ("BF16", groups),
            f"{stem}.biases": ("BF16", groups),
        }
    # GGML blocks (values, bytes): Q8_0 (32, 34), Q4_K (256, 144), or Q4_0 (32, 18) when width % 256 != 0.
    values, size = (32, 34) if bits == 8 else (32, 18) if width % 256 else (256, 144)
    return {name: ("U8", [*rows, -(-width // values), size])}


def check_config_quantization(tier: str, backend: str, config: dict[str, Any],
                              source: dict[str, dict[str, Any]]) -> None:
    """Verify `config.json`'s quantization metadata matches what `prepare_snapshot` emits."""
    quant = config.get("quantization")
    if tier == "bf16":
        if quant is not None and quant.get("bits") is not None:
            raise RequestError(f"{tier}: config.json says {quant.get('bits')} bits")
        return
    expected_bits = int(tier[1:])
    if not isinstance(quant, dict) or quant.get("bits") != expected_bits:
        bits = quant.get("bits") if isinstance(quant, dict) else None
        raise RequestError(f"{tier}: config.json says {bits} bits")
    if backend == "candle":
        if quant.get("storage") != "ggml":
            raise RequestError(f"{tier}: config.json quantization.storage is {quant.get('storage')!r}, not 'ggml'")
        if tier == "q4":
            if "model.language_model.embed_tokens.weight" in source \
                    and quant.get("model.language_model.embed_tokens") != {"bits": 8}:
                raise RequestError(f"{tier}: config.json missing 8-bit embed_tokens override")
            if not config.get("tie_word_embeddings", True):
                for key, stem in (
                    ("lm_head.weight", "lm_head"),
                    ("model.language_model.lm_head.weight", "model.language_model.lm_head"),
                ):
                    if key in source and quant.get(stem) != {"bits": 8}:
                        raise RequestError(f"{tier}: config.json missing 8-bit {stem} override")
    else:
        if quant.get("group_size") != 64:
            raise RequestError(f"{tier}: config.json quantization.group_size is {quant.get('group_size')!r}, not 64")
        if tier == "q4":
            if "model.language_model.embed_tokens.weight" in source \
                    and quant.get("language_model.model.embed_tokens") != {"group_size": 64, "bits": 8}:
                raise RequestError(f"{tier}: config.json missing 8-bit language_model.model.embed_tokens override")
            for key, stem in (
                ("lm_head.weight", "language_model.lm_head"),
                ("model.language_model.lm_head.weight", "language_model.model.lm_head"),
            ):
                if key in source and quant.get(stem) != {"group_size": 64, "bits": 8}:
                    raise RequestError(f"{tier}: config.json missing 8-bit {stem} override")
        if isinstance(config.get("text_config"), dict) and config["text_config"].get("quantization") != quant:
            raise RequestError(f"{tier}: config.json text_config.quantization does not match top-level quantization")


def check_tier(tier: str, backend: str, files: dict[str, Path], snapshot: Path,
               source: dict[str, dict[str, Any]]) -> None:
    """Refuse a tier that is not a whole snapshot by itself, made from `snapshot`, whose `tensors`
    are `source`: what is quantized has the tier's format, and the rest is the source's, byte for
    byte."""
    missing = NEEDED - files.keys()
    if missing:
        raise RequestError(f"{tier} has no {sorted(missing)}")
    weights = {name for name in files if name.endswith(".safetensors")}
    if not weights:
        raise RequestError(f"{tier} has no safetensors weight files")
    sharded = len(weights) > 1 or "model.safetensors.index.json" in files
    index: dict[str, str] | None = None
    if sharded:
        if "model.safetensors.index.json" not in files:
            raise RequestError(f"{tier} has no ['model.safetensors.index.json']")
        index = read_json(files["model.safetensors.index.json"])["weight_map"]
        if weights != set(index.values()):
            raise RequestError(f"{tier}: the index and the files differ: {sorted(weights ^ set(index.values()))}")
    elif weights != {"model.safetensors"}:
        raise RequestError(f"{tier}: single-shard tier must be named model.safetensors, got {sorted(weights)}")
    held: dict[str, dict[str, Any]] = {}
    for file in sorted(weights):
        found = tensors(files[file].parent, [files[file].name])
        if index is not None and found.keys() != {name for name, holder in index.items() if holder == file}:
            raise RequestError(f"{tier}: the index does not have the tensors of {file}")
        if not found or max(row["start"] + row["data_offsets"][1] - row["data_offsets"][0]
                            for row in found.values()) != files[file].stat().st_size:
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
        # bf16 is the source's own files; unquantized copied tensors must match byte for byte.
        if (dtype, shape) == (original["dtype"], original["shape"]) \
                and files[row["file"]] != snapshot / original["file"] \
                and not same_bytes((snapshot, files[row["file"]].parent), (original, row)):
            raise RequestError(f"{tier}: {made} does not have the source's values")
    check_config_quantization(tier, backend, read_json(files["config.json"]), source)


def check_differences(output: Path, source_key: str, source: dict[str, str]) -> None:
    """Refuse a record in `output` that is not of `source` and its paired official Gemma 4 release,
    or has any difference in a protected part."""
    official_spec = SOURCES[source_key]["official"]
    if official_spec is None:
        raise RequestError(f"{source_key!r} has no paired official release")
    record = read_json(output / DIFFERENCES) if (output / DIFFERENCES).is_file() else {}
    pins = {
        "source": f"{source['repository']}@{source['revision']}",
        "official": official_spec.removeprefix("hub:"),
    }
    for key, pin in pins.items():
        if record.get(key) != dict(zip(("repository", "revision"), pin.split("@"))):
            raise RequestError(f"{DIFFERENCES} is not of {pin}")
    if record.get("different_in") != dict.fromkeys(PROTECTED, 0):
        raise RequestError(f"{DIFFERENCES} has differences in a protected part: {record.get('different_in')}")


def license_path(snapshot: Path) -> Path:
    """The source's `LICENSE` file if present, else the repository's verbatim Apache-2.0 `LICENSE`."""
    upstream = snapshot / "LICENSE"
    if upstream.is_file():
        return upstream
    bundled = REPOSITORY / "LICENSE"
    if not bundled.is_file():
        raise RequestError(f"Apache-2.0 LICENSE file missing at {bundled}")
    return bundled


def copied_for_bf16(name: str) -> bool:
    """Whether a source file is included unchanged in the bf16 tier."""
    return name not in NOT_COPIED and not any(part.startswith(".") for part in name.split("/"))


def documents(folder: Path, tier: str, backend: str, source: dict[str, str]) -> None:
    """The tier's own README and SOURCE_REVISION.json, in `folder`."""
    commit = os.environ.get("GITHUB_SHA", "")
    if tier == "bf16":
        recipe = "none: the source's files unchanged, with Apache-2.0 LICENSE and provenance records"
    else:
        recipe = f"{backend}-llm's `prepare_snapshot <source> <folder> {tier}`"
    record = {
        "source_repo": source["repository"],
        "source_revision": source["revision"],
        "license": LICENSE,
        "tier": tier,
        "content": TIERS[tier],
        "recipe": recipe,
        "storage": "bf16" if tier == "bf16" else STORAGE[backend],
        "producer": "SceneWorks/inference",
        "producer_revision": commit,
        "workflow_run": (
            f"{os.environ.get('GITHUB_SERVER_URL', '')}/{os.environ.get('GITHUB_REPOSITORY', '')}"
            f"/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
        ),
    }
    write_json(folder / "SOURCE_REVISION.json", record)
    text = (
        f"# `{tier}/`\n\n"
        f"SceneWorks made this folder from `{source['repository']}` at revision `{source['revision']}` "
        f"with SceneWorks/inference at `{commit}`.\n\n"
        f"- Content: {TIERS[tier]}.\n"
        f"- Recipe: {recipe}.\n"
        f"- Storage: {record['storage']}.\n\n"
        "The folder is a whole snapshot: config, processor, chat template, tokenizer and weights.\n\n"
        f"License: {LICENSE}, see `LICENSE`.\n"
    )
    (folder / "README.md").write_text(text, encoding="utf-8", newline="\n")


def repository_readme(source_key: str, backend: str, source: dict[str, str], present: set[str]) -> str:
    """The card of a repository with the tiers `present`. It says nothing about one run, so that a
    rerun does not change it."""
    official_repo = SOURCES[source_key]["official"].removeprefix("hub:").split("@")[0]
    tiers = "\n".join(f"- `{tier}/`: {text}." for tier, text in TIERS.items() if tier in present)
    return (
        f"---\nlicense: {LICENSE.lower()}\nbase_model: {source['repository']}\n"
        "base_model_relation: quantized\npipeline_tag: image-text-to-text\n---\n\n"
        f"# {source['repository'].split('/')[1]} for SceneWorks ({backend})\n\n"
        f"Tiers of [`{source['repository']}`](https://huggingface.co/{source['repository']}/tree/"
        f"{source['revision']}) at revision `{source['revision']}`, for {backend}-llm in SceneWorks/inference. "
        f"q4 and q8 are {STORAGE[backend]}; other software may not load them.\n\n{tiers}\n\n"
        "Each folder is a whole snapshot and has a `SOURCE_REVISION.json` with its recipe. "
        f"`{DIFFERENCES}` lists every tensor in which the source differs from Google's official release, "
        f"`{official_repo}`. None is in the vision encoder, the vision projector or the token embedding.\n\n"
        f"License: {LICENSE}, see `LICENSE`.\n"
    )


def keep_published(repository: str, info: Any, tier: str, files: dict[str, Path], digests: dict[str, tuple],
                   scratch: Path) -> None:
    """If `repository`, at its revision `info`, has this tier's files already, take its README and
    SOURCE_REVISION.json instead of this run's, so that nothing is committed and the tier keeps the
    record of the run that made it."""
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


def prepare_tier(preparer: Path, source: Path, folder: Path, tier: str, required_gb: int,
                 wrapper: list[str] = []) -> None:
    """Write `source`'s `tier` to the new directory `folder` with the `prepare_snapshot` example.
    On a Mac it runs under the footprint guard. `wrapper` is a command prefix (such as the Metal
    lease launcher)."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    headroom(folder.parent, required_gb)
    command = [str(preparer), str(source), str(folder), tier]
    if sys.platform == "darwin":
        print(f"the preparation is stopped at a process footprint of {PREPARE_CAP_GIB} GiB", flush=True)
        command = [
            sys.executable, "-I", str(REPOSITORY / "scripts/ci/mlx_tree_guard.py"),
            str(PREPARE_CAP_GIB), str(3 * 3600), "--", *command,
        ]
    started = time.monotonic()
    subprocess.run([*wrapper, *command], check=True)
    print(f"prepared {tier} in {time.monotonic() - started:.0f} s", flush=True)


def build(output: Path, backend: str, preparer: Path, scratch: Path) -> None:
    document, snapshot = read_json(output / "plan.json"), snapshot_of(output)
    source_key = document["source"]
    source = document["hub_snapshots"][SNAPSHOT_ENV]
    target = SOURCES[source_key]["targets"].get(backend)
    if document["publish"]:
        check_differences(output, source_key, source)
    receipt = read_json(output / "hub-snapshots-receipt.json")["snapshots"][SNAPSHOT_ENV]
    staged = {row["path"]: row for row in receipt["files"]}
    source_tensors = tensors(snapshot, sorted(name for name in staged if name.endswith(".safetensors")))
    lic = license_path(snapshot)
    # Preparing a tier with MLX needs the Mac's GPU to itself. Publishing one does not.
    wrapper = [sys.executable, "-I", str(REPOSITORY / "scripts/ci/inference_metal_launcher.py"),
               "--wait-seconds", "21600", "--"] if backend == "mlx" else []
    report = {
        "source_key": source_key,
        "source": {key: source[key] for key in ("repository", "revision")},
        "backend": backend,
        "inference_revision": os.environ.get("GITHUB_SHA"),
        "repository": target if document["publish"] else None,
        "tiers": {},
    }
    for tier in document["tiers"]:
        folder = scratch / tier
        if tier == "bf16":
            folder.mkdir(parents=True)
            files = {name: snapshot / name for name in staged if copied_for_bf16(name)}
        else:
            prepare_tier(preparer, snapshot, folder, tier, SOURCES[source_key]["tier_gb"][tier], wrapper)
            files = {path.relative_to(folder).as_posix(): path for path in folder.rglob("*") if path.is_file()}
        files["LICENSE"] = lic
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
        entry: dict[str, Any] = {"revision": None}
        if document["publish"]:
            from huggingface_hub import HfApi

            # The card and the commit are both made for this revision.
            head = publish_hf_tiers.repository_head(HfApi(), target)
            keep_published(target, head, tier, files, digests, scratch)
            present = {row.rfilename.split("/")[0] for row in head.siblings or []} | {tier}
            root = {
                "LICENSE": lic,
                DIFFERENCES: output / DIFFERENCES,
                "README.md": scratch / "README.md",
            }
            root["README.md"].write_text(
                repository_readme(source_key, backend, source, present), encoding="utf-8", newline="\n")
            local = {f"{tier}/{name}": path for name, path in files.items()} | root
            known = {f"{tier}/{name}": digest for name, digest in digests.items()}
            known |= {name: publish_hf_tiers.file_digests(path) for name, path in root.items()}
            entry["revision"] = publish_hf_tiers.publish(
                target, local, [tier], f"SW-7414: {tier} tier (inference {os.environ.get('GITHUB_SHA', '')})",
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


def check_verified_tier(tier: str, source_key: str, snapshot: Path, record: dict[str, Any] | None,
                        returncode: int) -> dict[str, Any]:
    """Check that a staged published tier has complete provenance metadata and passed a real load
    + image description request."""
    checks: list[dict[str, Any]] = []

    def expect(name: str, passed: bool, observed: Any) -> None:
        checks.append({"check": name, "passed": bool(passed), "observed": observed})

    missing = sorted(name for name in NEEDED if not (snapshot / name).is_file())
    expect("tier has all required metadata and license files", not missing, missing)
    expected_repo, expected_rev = SOURCES[source_key]["pin"].removeprefix("hub:").split("@")
    if (snapshot / "SOURCE_REVISION.json").is_file():
        prov = read_json(snapshot / "SOURCE_REVISION.json")
        expect(
            "SOURCE_REVISION.json matches pinned source, tier and license",
            prov.get("source_repo") == expected_repo
            and prov.get("source_revision") == expected_rev
            and prov.get("tier") == tier
            and prov.get("license") == LICENSE,
            {k: prov.get(k) for k in ("source_repo", "source_revision", "tier", "license")},
        )
    expect("run_conversations exited 0", returncode == 0, returncode)
    expect("record.json was written and valid", record is not None, record is not None)
    text, generated, decode_tok_s, load_seconds = "", 0, None, None
    if record is not None:
        load_seconds = record.get("load_seconds")
        load_fallbacks = (record.get("load") or {}).get("fallbacks") or []
        expect("load reported no fallbacks", not load_fallbacks, load_fallbacks)
        convs = record.get("conversations") or []
        conv = convs[0] if convs else None
        expect("describe conversation finished without error", conv is not None and conv.get("error") is None,
               None if conv is None else conv.get("error"))
        replies = (conv or {}).get("replies") or []
        expect("describe produced a reply", bool(replies), len(replies))
        if replies:
            reply = replies[0]
            decode_fallbacks = (reply.get("decode") or {}).get("fallbacks") or []
            expect("decode reported no fallbacks", not decode_fallbacks, decode_fallbacks)
            sample = reply.get("sample") or {}
            generated = sample.get("generated_tokens") or 0
            decode_tok_s = sample.get("decode_tok_s")
            text = reply.get("text") or ""
            expect("describe generated at least one token", generated >= 1, generated)
            expect("describe names the fox in the photograph", "fox" in text.lower(), text[:300])
    return {
        "passed": all(item["passed"] for item in checks),
        "load_seconds": load_seconds,
        "generated_tokens": generated,
        "decode_tok_s": decode_tok_s,
        "text": text,
        "checks": checks,
    }


def verify(output: Path, backend: str, binary: Path, wait_minutes: float, run_minutes: float) -> bool:
    """Load every staged published tier on `backend` via `run_conversations` and run the short
    image description scenario."""
    document = read_json(output / "plan.json")
    source_key = document["source"]
    scenario = output / "scenario.json"
    report: dict[str, Any] = {
        "source_key": source_key,
        "backend": backend,
        "repository": document["repository"],
        "revision": document["revision"],
        "inference_revision": os.environ.get("GITHUB_SHA"),
        "tiers": {},
    }
    for tier in document["tiers"]:
        snapshot = Path(document["snapshots"][tier])
        tier_out = output / f"verify-{tier}"
        tier_out.mkdir(parents=True, exist_ok=True)
        record_path = tier_out / "record.json"
        command = [str(binary), "run", str(snapshot), str(scenario), str(record_path)]
        estimate = json.loads(subprocess.run(
            [str(binary), "estimate", str(snapshot)], check=True, stdout=subprocess.PIPE,
            encoding="utf-8", timeout=600).stdout)
        if backend == "candle":
            required = estimate["device_required_bytes"] + DEVICE_MARGIN_BYTES
            result = run_on_card(
                f"verify-{tier}", command, tier_out, required, wait_minutes, run_minutes,
                estimate=estimate)
            returncode = result["returncode"]
        else:
            weight_bytes = qwen4_acceptance.shard_bytes(snapshot)
            cap = document.get("memory_cap_gib") or min(
                VERIFY_MLX_MAX_CAP_GIB, max(24, -(-weight_bytes // GIB) + VERIFY_MLX_MARGIN_GIB))
            print(f"verifying {tier} on MLX with footprint cap {cap} GiB", flush=True)
            guarded = [
                sys.executable, "-I", str(REPOSITORY / "scripts/ci/mlx_tree_guard.py"),
                str(cap), str(run_minutes * 60), "--", *command,
            ]
            log = tier_out / "run.log"
            with log.open("wb") as handle:
                returncode = subprocess.run(guarded, stdout=handle, stderr=subprocess.STDOUT).returncode
            print(log.read_text(encoding="utf-8", errors="replace"), flush=True)
            write_json(tier_out / "run.json", {
                "commit": os.environ.get("GITHUB_SHA"),
                "argv": guarded,
                "returncode": returncode,
                "memory_cap_gib": cap,
                "shard_bytes": weight_bytes,
                "estimate": estimate,
                "guard": speculative_bench_campaign.guard_summary(log),
            })
        record = None
        if record_path.is_file():
            try:
                loaded = read_json(record_path)
                if isinstance(loaded, dict):
                    record = loaded
            except json.JSONDecodeError:
                record = None
        report["tiers"][tier] = check_verified_tier(tier, source_key, snapshot, record, returncode)
        report["passed"] = all(entry["passed"] for entry in report["tiers"].values())
        write_json(output / "verify.json", report)
    summary = verify_markdown(report)
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8", newline="\n") as handle:
            handle.write(summary)
    return bool(report.get("passed"))


def markdown(report: dict[str, Any]) -> str:
    lines = [
        f"## {report['source']['repository']} for {report['backend']}", "",
        f"Published to `{report['repository']}`." if report["repository"] else "Not published: a dry run.", "",
        "| tier | bytes | files | commit |", "|---|---|---|---|",
    ]
    lines += [
        f"| {tier} | {entry['bytes']} | {len(entry['files'])} | {entry['revision'] or '-'} |"
        for tier, entry in report["tiers"].items()
    ]
    return "\n".join(lines) + "\n"


def verify_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"## Published tier verification ({report['repository']}@{report['revision'][:12]}, {report['backend']}): {verdict}",
        "",
        "| tier | result | load s | generated | decode tok/s |",
        "|---|---|---|---|---|",
    ]
    for tier, entry in report["tiers"].items():
        load_s = "-" if entry["load_seconds"] is None else f"{entry['load_seconds']:.1f}"
        tok_s = "-" if entry["decode_tok_s"] is None else f"{entry['decode_tok_s']:.1f}"
        lines.append(
            f"| {tier} | {'pass' if entry['passed'] else '**FAIL**'} | {load_s} | {entry['generated_tokens']} | {tok_s} |"
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "compare", "build", "plan-verify", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--output", type=Path, required=True)
        if name in ("build", "plan-verify", "verify"):
            command.add_argument("--backend", choices=list(STORAGE), required=True)
        if name == "build":
            command.add_argument("--preparer", type=Path, required=True)
            command.add_argument("--scratch", type=Path, required=True)
        if name == "verify":
            command.add_argument("--binary", type=Path, required=True)
            command.add_argument("--wait-minutes", type=float, default=60)
            command.add_argument("--run-minutes", type=float, default=45)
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
        elif args.command == "build":
            build(args.output, args.backend, args.preparer.resolve(), args.scratch)
        elif args.command == "plan-verify":
            document, scenario = plan_verify(dict(os.environ), args.backend)
            write_json(args.output / "plan.json", document)
            write_json(args.output / "scenario.json", scenario)
            print(json.dumps(document, indent=2))
        else:
            return 0 if verify(args.output, args.backend, args.binary.resolve(),
                               args.wait_minutes, args.run_minutes) else 1
    except RequestError as error:
        print(f"::error::{error}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
