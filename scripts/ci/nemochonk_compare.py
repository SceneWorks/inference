"""Offline comparison of one native teacher-forced schedule with the sealed publisher oracle.

Callers supply approved source revisions and SHA-256s of both receipts and manifests, never
values discovered in the candidate. native.json repeats the reference checkpoint,
publisher, sha256 and cases schema. Its receipt.json repeats the execution
binding constructed in compare() plus native_sha256 and rows_sha256. Both
payloads are contiguous rows.f32le with independent full-vocabulary logits.
"""
from __future__ import annotations

from itertools import accumulate
import hashlib
import json
from pathlib import Path
import re

from scripts.ci import nemochonk_proof as proof
from scripts.ci import nemochonk_reference_artifact as publisher_artifact
from scripts.ci.glimmer_quant_reference_artifact import distances
from scripts.ci.validate_h3_vram_receipt import no_duplicate_object

GROUPS = {"gdp_first": "mixer", "gdp_last": "mixer", "sparse": "mixer",
          "router": "router", "weights": "weights", "logits": "logits"}
IDENTITIES = ("publisher", "checkpoint", "sha256")


def _manifest(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"changed {path.name} digest")
    return json.loads(raw, object_pairs_hook=no_duplicate_object)


def _reference(root, expected, source, receipt_sha256):
    # The sealed publisher predates the workflow's native comparison routes.
    pin = publisher_artifact.PIN
    if source == pin["source_sha"]:
        if expected != pin["reference_sha256"] or receipt_sha256 != pin["reference_receipt_sha256"]:
            raise ValueError("incorrect digests for the sealed publisher run")
        return publisher_artifact.verify_directory(root, collect=True)

    receipt = _manifest(root / "receipt.json", receipt_sha256)
    model = proof.read(proof.MANIFEST)
    license_hash = next(f["sha256"] for f in model["sidecars"] if f["name"] == "LICENSE.md")
    if (receipt["source_sha"] != source or receipt["reference_sha256"] != expected
            or proof.canonical(receipt["policy"]) != proof.canonical(proof.POLICY)
            or any(type(receipt[k]) is not int or receipt[k] <= 0 for k in ("run_id", "run_attempt"))
            or proof.digest(root / "LICENSE.md") != license_hash):
        raise ValueError("wrong source, policy, run, license or frozen reference digest")
    path = root / "reference.json"
    if proof.digest(path) != expected:
        raise ValueError("reference.json differs from frozen digest")
    document = dict(model=model, reference_files=receipt["reference_files"])
    evidence = proof.verify_capture(root, document, receipt["supervision"], collect=True)
    if proof.digest(path) != expected or evidence["rows_sha256"] != receipt["rows_sha256"]:
        raise ValueError("reference manifest changed or receipt rows digest differs")
    return evidence


def _schedule(schedule, cases):
    """Chunk sizes count actual teacher tokens. Restore only at completed chunk boundaries."""
    mode = schedule["mode"]
    positions = {case["name"]: len(case["ids"]) for case in cases}
    keys = {"mode", "chunks", "restore_after"} if mode == "restored" else {"mode", "chunks"}
    if (mode not in ("prefill", "incremental", "chunked", "restored")
            or set(schedule) != keys or set(schedule["chunks"]) != set(positions)
            or mode == "restored" and set(schedule["restore_after"]) != set(positions)):
        raise ValueError("wrong schedule inventory")
    for name, count in positions.items():
        chunks = schedule["chunks"][name]
        if (not isinstance(chunks, list) or any(type(n) is not int or n <= 0 for n in chunks)
                or sum(chunks) != count or mode == "prefill" and chunks != [count]
                or mode == "incremental" and chunks != [1] * count
                or mode in ("chunked", "restored") and len(chunks) < 2):
            raise ValueError(f"{name}: schedule does not cover the exact teacher prefix")
        if mode == "restored":
            restored = schedule["restore_after"][name]
            if type(restored) is not int or restored not in set(accumulate(chunks[:-1])):
                raise ValueError(f"{name}: restore must precede a real continuation")


def _native(root, expected, receipt_sha256, binding, reference):
    receipt = _manifest(root / "receipt.json", receipt_sha256)
    evidence = _manifest(root / "native.json", expected)
    expected_receipt = dict(**binding, native_sha256=expected, rows_sha256=evidence["rows_sha256"])
    if proof.canonical(receipt) != proof.canonical(expected_receipt):
        raise ValueError("native receipt differs from frozen schedule, source or bytes")
    identity = {**binding, **{k: reference[k] for k in IDENTITIES}}
    if set(evidence) != {*identity, "cases", "rows_sha256"} or any(
        proof.canonical(evidence[k]) != proof.canonical(v) for k, v in identity.items()
    ):
        raise ValueError("native identity differs from requested backend, source or pinned oracle")
    proof.verify_rows(root / "rows.f32le", evidence["cases"], proof.frozen_cases(),
                      evidence["rows_sha256"], collect=True)
    return evidence


def _metrics(expected, actual, limits, where):
    if "min_cosine" not in limits:
        metrics = {"max_abs": max(abs(x - y) for x, y in zip(expected, actual, strict=True))}
    elif not any(expected):
        if any(actual):
            raise ValueError(f"{where}: nonzero candidate for zero reference")
        metrics = {"relative_l2": 0.0, "cosine": 1.0, "max_abs": 0.0}
    else:
        if not any(actual):
            raise ValueError(f"{where}: zero candidate for nonzero reference")
        (maximum, _, cosine_distance), relative, _ = distances(expected, actual)
        metrics = {"relative_l2": relative, "cosine": 1 - cosine_distance, "max_abs": maximum}
    for bound, limit in limits.items():
        direction, key = bound.split("_", 1)
        measured = metrics[bound if bound == "max_abs" else key]
        if (direction == "min" and measured < limit) or (direction == "max" and measured > limit):
            raise ValueError(f"{where}: {key}={measured} violates {bound}={limit}")
    return metrics


def _compare_case(reference, native, rules):
    name = reference["name"]
    expected, actual = reference["rows"], native["rows"]
    for row in (expected, actual):
        if min(row["logits"]) == max(row["logits"]):
            raise ValueError(f"{name}/logits: constant distribution")
    if reference["greedy_id"] != native["greedy_id"]:
        raise ValueError(f"{name}/greedy_id: {native['greedy_id']} differs from {reference['greedy_id']}")
    if expected["experts"] != actual["experts"]:
        raise ValueError(f"{name}/experts: expected {expected['experts']}, received {actual['experts']}")
    # The sparse kernel may emit its top-k in arbitrary order. Only trailing
    # -1 values pad short contexts. validate_rows already checked uniqueness.
    count = min(len(reference["ids"]), len(expected["indices"]))
    for row in (expected, actual):
        if any(i != -1 for i in row["indices"][count:]):
            raise ValueError(f"{name}/indices: non-trailing sparse padding")
    if set(expected["indices"]) != set(actual["indices"]):
        raise ValueError(f"{name}/indices: sparse membership differs")
    return {key: _metrics(expected[key], actual[key], rules[group], f"{name}/{key}")
            for key, group in GROUPS.items()}


def compare(reference_dir: Path, native_dir: Path, *, reference_sha256: str, native_sha256: str,
            reference_receipt_sha256: str, native_receipt_sha256: str, backend: str,
            reference_source_sha: str, native_source_sha: str, schedule: dict) -> dict:
    """Validate both complete artifacts before returning float64 metrics for each teacher case."""
    if backend not in ("mlx", "candle-cuda") or any(
        not re.fullmatch("[0-9a-f]{40}", sha) for sha in (reference_source_sha, native_source_sha)
    ):
        raise ValueError("expected native backend and exact source revisions")
    if (reference_dir / "rows.f32le").samefile(native_dir / "rows.f32le"):
        raise ValueError("native and reference rows alias the same capture")
    _schedule(schedule, proof.frozen_cases())
    binding = dict(implementation=backend, source_sha=native_source_sha, schedule=schedule,
                   reference_sha256=reference_sha256, reference_receipt_sha256=reference_receipt_sha256)
    reference = _reference(reference_dir, reference_sha256, reference_source_sha, reference_receipt_sha256)
    native = _native(native_dir, native_sha256, native_receipt_sha256, binding, reference)
    rules = proof.read(proof.DATA + "rules.json")["learned"]
    results = {}
    for baseline, observed in zip(reference["cases"], native["cases"], strict=True):
        results[baseline["name"]] = _compare_case(baseline, observed, rules)
    return dict(backend=backend, reference_sha256=reference_sha256, native_sha256=native_sha256,
                reference_receipt_sha256=reference_receipt_sha256, native_receipt_sha256=native_receipt_sha256,
                reference_source_sha=reference_source_sha, native_source_sha=native_source_sha, schedule=schedule,
                rules_sha256=reference["sha256"]["rules.json"], cases=results)
