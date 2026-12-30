"""Seal the four supervised Nano traversals and recompute parity on published bytes."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

from scripts.ci import nemochonk_compare as parity
from scripts.ci import nemochonk_proof as proof
from scripts.ci.nemochonk_reference_artifact import PIN, inventory
from scripts.ci.validate_h3_vram_receipt import no_duplicate_object


MODES = ("prefill", "incremental", "chunked", "restored")


def validate_payload(path: Path, root: Path):
    if (path.relative_to(root).as_posix() not in {f"{mode}/rows.f32le" for mode in MODES}
            or path.stat().st_size != inventory()["rows.f32le"]):
        raise ValueError("not a fixed-width Nano observation matrix")


def _read(path):
    if path.stat().st_size > 2**20:
        raise ValueError("unbounded Nano metadata")
    return json.loads(path.read_bytes(), object_pairs_hook=no_duplicate_object)


def seal(root: Path, backend: str, revision: str):
    """Issue receipts only for owned, fully materialized files, before upload."""
    from scripts.ci.model_inference_proofs import unlinked_path

    for mode in MODES:
        directory = root / mode
        manifest, rows = directory / "native.json", directory / "rows.f32le"
        for path in (manifest, rows):
            unlinked_path(path, root)
            if not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("expected unlinked native Nano outputs")
        validate_payload(rows, root)
        document = _read(manifest)
        schedule = document["schedule"]
        if schedule["mode"] != mode:
            raise ValueError("wrong native case schedule")
        parity._schedule(schedule, proof.frozen_cases())
        receipt = dict(implementation=backend, source_sha=revision, schedule=schedule,
                       reference_sha256=PIN["reference_sha256"],
                       reference_receipt_sha256=PIN["reference_receipt_sha256"],
                       native_sha256=proof.digest(manifest), rows_sha256=proof.digest(rows))
        with (directory / "receipt.json").open("xb") as output:
            output.write(proof.canonical(receipt))


def verify_native(root: Path, backend: str, revision: str) -> dict:
    """Fail the entire native job on a different token, expert, sparse set or numerical violation."""
    reference = Path(os.environ["NEMOCHONK_REFERENCE_DIR"])
    measurements = _read(root / "metrics.json")
    if (measurements["backend"] != backend or measurements["source_sha"] != revision
            or measurements["reference_sha256"] != PIN["reference_sha256"]):
        raise ValueError("performance evidence differs from native lane or oracle")
    long = measurements["long"]
    peaks = (measurements.get("load_peak_bytes"), measurements.get("prior_service_peak_bytes"),
             long.get("peak_bytes"))
    if (any(type(v) is not int or v <= 0 for v in peaks)
            or type(measurements.get("peak_bytes")) is not int
            or measurements["peak_bytes"] != max(peaks)):
        raise ValueError("missing or inconsistent native allocation peaks")
    if (any(type(n) not in (float, int) or not math.isfinite(n) or n <= 0 for n in (
            measurements["load_ms"], measurements["resident_bytes"], long["prefill_ms"], long["decode_ms"],
            long["wall_ms"]))
            or any(type(long[k]) is not int or long[k] <= 0 for k in ("prompt_tokens", "generated_tokens"))
            or type(long.get("reserved_tokens")) is not int
            or long["generated_tokens"] > long["reserved_tokens"]
            or long["prompt_tokens"] < 16384):
        raise ValueError("missing measured load, decode or long coordinator turn")
    results = {}
    for mode in MODES:
        folder = root / mode
        receipt = _read(folder / "receipt.json")
        if receipt["schedule"]["mode"] != mode:
            raise ValueError("native schedule substituted")
        results[mode] = parity.compare(
            reference, folder, reference_sha256=PIN["reference_sha256"],
            reference_receipt_sha256=PIN["reference_receipt_sha256"],
            reference_source_sha=PIN["source_sha"], native_source_sha=revision,
            native_sha256=proof.digest(folder / "native.json"),
            native_receipt_sha256=proof.digest(folder / "receipt.json"),
            backend=backend, schedule=receipt["schedule"])
    return dict(comparisons=results, measurements_sha256=proof.digest(root / "metrics.json"))
