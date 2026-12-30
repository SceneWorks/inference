"""Transfer the frozen, supervised Nano publisher run to native proof jobs."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import nemochonk_proof as proof
from scripts.ci.glimmer_reference_artifact import WORKFLOW, api
from scripts.ci.validate_h3_vram_receipt import no_duplicate_object

PIN = {
    "run_id": 52783184827,
    "run_attempt": 1,
    "source_sha": "6b65f2260c82da03f57ed22b5728deb0a446001a",
    "artifact_id": 18257360857,
    "artifact_sha256": "f7ca8c75ffc6c301060728c619a6081b03140fe098515d4cebf0838526fc9e87",
    "reference_sha256": "889b8681e21bd3f430a15502131e8260935fed9453bf59e2c3a7a1a74f2eaacb",
    "reference_receipt_sha256": "df7200d8c391f7af1d5160d12bb966709a42080538372b2814847dcb1457157f",
}
PROOFS = {
    "mlx": "mlx-llm/mlx_llm/models::nemochonk::proof::native_publisher_parity",
    "candle-cuda": "candle-llm/candle_llm/models::nemochonk::proof::native_publisher_parity",
}
# The dispatcher had to add the native consumers after capture. Match the
# original two routing hashes in the receipt, and every other input live.
CAPTURE_ROUTING = {
    WORKFLOW: "e104024aba51b8e566c1a30631a4bf09e697b77b1222b2dc80d9ae2a9d0ae8b8",
    "scripts/ci/model_inference_proofs.py": "33cf9b5f5df18a91f4ce02f3dc234dc131de98699e6956899b5f7b0aa135ccc4",
}
REPOSITORY = "sceneworks/inference"
BRANCH = "feature/sw-f414-nemochonk-nano"
MAX_BYTES = 16 * 1024**2


def require_pin(ref):
    if proof.canonical(ref) != proof.canonical(PIN):
        raise ValueError("requires the sealed Nano reference run, artifact and digests")


def validate_request(value, backend):
    if backend not in PROOFS or value["selection"] != PROOFS[backend]:
        if "nemochonk_reference" in value:
            raise ValueError("Nano reference requires an exact native publisher parity case")
        return
    require_pin(value.get("nemochonk_reference"))
    if backend == "mlx" and value.get("runner") not in ("nax", "nax-cv-validation"):
        raise ValueError("Nano reference needs a provisioned MLX runner")


def check_slots(rows, slots):
    model = proof.read(proof.MANIFEST)
    required = {"NEMOCHONK_SNAPSHOT_DIR": dict(repository=model["repository"], revision=model["revision"], subfolder="")}
    if (len(rows) != 1 or slots != required
            or "NEMOCHONK_REFERENCE_DIR" not in rows[0]["required_environment"]):
        raise ValueError("Nano requires the pinned complete snapshot and independent artifact")


def verify_ancestry(source, native):
    """Verify ancestry and immutable reference inputs in the actual checkout."""
    if source != PIN["source_sha"] or not isinstance(native, str) or not re.fullmatch("[0-9a-f]{40}", native):
        raise ValueError("wrong reference revision or malformed native source")
    if source != native:
        subprocess.run(["git", "merge-base", "--is-ancestor", source, native], cwd=ROOT, check=True)
        frozen = [name for name in proof.CLOSURE if name not in CAPTURE_ROUTING]
        subprocess.run(["git", "diff", "--exit-code", "--quiet", source, native, "--", *frozen, proof.ORACLE],
                       cwd=ROOT, check=True)


def license_entry():
    return next(row for row in proof.read(proof.MANIFEST)["sidecars"] if row["name"] == "LICENSE.md")


def inventory():
    rows_size = len(proof.frozen_cases()) * sum(proof.WIDTHS.values()) * 4
    return {"LICENSE.md": license_entry()["size"], "rows.f32le": rows_size,
            "receipt.json": 84005, "reference.json": 135205}


def verify_directory(root, *, collect=False):
    """Recheck the receipt and every input before trusting staged data or comparing it."""
    expected = inventory()
    if (root.is_symlink() or getattr(root, "is_junction", lambda: False)() or not root.is_dir()
            or {p.name for p in root.iterdir()} != set(expected)):
        raise ValueError("unexpected or incomplete Nano reference directory")
    for name, size in expected.items():
        path = root / name
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != size:
            raise ValueError(f"linked, oversized or malformed reference file: {name}")
    if proof.digest(root / "LICENSE.md") != license_entry()["sha256"]:
        raise ValueError("publisher license changed")

    def sealed_json(name, key):
        raw = (root / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != PIN[key]:
            raise ValueError(f"wrong Nano {name} digest")
        return json.loads(raw, object_pairs_hook=no_duplicate_object)

    receipt = sealed_json("receipt.json", "reference_receipt_sha256")
    identity = {key: PIN[key] for key in ("run_id", "run_attempt", "source_sha", "reference_sha256")}
    if (any(proof.canonical(receipt[k]) != proof.canonical(v) for k, v in identity.items())
            or proof.canonical(receipt["policy"]) != proof.canonical(proof.POLICY)
            or receipt["reference_files"] != {**proof.closure(), **CAPTURE_ROUTING}):
        raise ValueError("publisher run, policy or reference closure differs from the frozen capture")
    evidence = sealed_json("reference.json", "reference_sha256")
    proof.verify_execution(evidence, receipt["supervision"])
    for key, value in proof.provenance().items():
        if proof.canonical(evidence[key]) != proof.canonical(value):
            raise ValueError(f"changed publisher provenance: {key}")
    if receipt["rows_sha256"] != evidence["rows_sha256"]:
        raise ValueError("receipt and reference disagree on rows")
    proof.verify_rows(root / "rows.f32le", evidence["cases"], proof.frozen_cases(), evidence["rows_sha256"],
                      collect=collect)
    return evidence


def native_binding(value, expected):
    require_pin(value["nemochonk_reference"])
    verify_ancestry(PIN["source_sha"], expected)
    if (os.environ["NEMOCHONK_REFERENCE_SHA256"] != PIN["reference_sha256"]
            or os.environ["NEMOCHONK_REFERENCE_RECEIPT_SHA256"] != PIN["reference_receipt_sha256"]
            or os.environ["NEMOCHONK_REFERENCE_SOURCE_SHA"] != PIN["source_sha"]):
        raise ValueError("Nano transfer pins changed")
    verify_directory(Path(os.environ["NEMOCHONK_REFERENCE_DIR"]))
    return dict(**PIN, native_sha=expected, receipt_sha256=PIN["reference_receipt_sha256"])


def unpack(payload, root):
    if len(payload) > MAX_BYTES or hashlib.sha256(payload).hexdigest() != PIN["artifact_sha256"]:
        raise ValueError("wrong Nano archive digest or length")
    expected = inventory()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        entries = archive.infolist()
        if (len(entries) != len(expected) or set(archive.namelist()) != set(expected)
                or any(member.orig_filename != member.filename
                       or member.file_size != expected[member.filename]
                       or member.compress_type != zipfile.ZIP_DEFLATED
                       or member.flag_bits & 1
                       or not stat.S_ISREG(member.external_attr >> 16) for member in entries)):
            raise ValueError("unsafe or incomplete Nano reference archive")
        root.mkdir(mode=0o700)
        try:
            for name in expected:
                with (root / name).open("xb") as out:
                    out.write(archive.read(name))
            verify_directory(root)
        except BaseException:
            shutil.rmtree(root)
            raise


def fetch(ref, root):
    require_pin(ref)
    run_id, attempt = PIN["run_id"], PIN["run_attempt"]
    source, artifact = PIN["source_sha"], PIN["artifact_id"]
    run = api(f"runs/{run_id}/attempts/{attempt}")
    item = api(f"artifacts/{artifact}")
    if ((run["id"], run["run_attempt"], run["head_sha"], run["head_branch"], run["event"], run["path"],
         run["status"], run["conclusion"]) != (run_id, attempt, source, BRANCH, "workflow_dispatch", WORKFLOW,
                                             "completed", "success")
            or any(run[key]["full_name"].lower() != REPOSITORY for key in ("repository", "head_repository"))
            or item["id"] != artifact or item["expired"] is not False
            or item["name"] != f"{proof.SELECTION}-{source}-{run_id}-{attempt}"
            or item["workflow_run"]["id"] != run_id or item["workflow_run"]["head_sha"] != source
            or item["workflow_run"]["head_branch"] != BRANCH
            or item["digest"] != "sha256:" + PIN["artifact_sha256"]
            or not 0 < item["size_in_bytes"] <= MAX_BYTES):
        raise ValueError("artifact does not belong to the pinned successful manual Nano reference")
    payload = api(f"artifacts/{artifact}/zip", archive=True)
    if len(payload) != item["size_in_bytes"]:
        raise ValueError("truncated Nano reference transfer")
    unpack(payload, root)


def main():
    from scripts.ci.model_inference_proofs import request, repository_identity

    env = os.environ
    if env["GITHUB_EVENT_NAME"] != "workflow_dispatch" or env["GITHUB_REPOSITORY"].lower() != REPOSITORY:
        raise ValueError("requires a manual Nano inference proof in the publisher's consumer repository")
    backend = env["MODEL_PROOF_BACKEND"]
    value = request(env["MODEL_PROOF_REQUEST"], backend)
    validate_request(value, backend)
    require_pin(value.get("nemochonk_reference"))
    native = repository_identity(env["GITHUB_SHA"])["revision"]
    verify_ancestry(PIN["source_sha"], native)
    coordinate = f"{int(env['GITHUB_RUN_ID'])}-{int(env['GITHUB_RUN_ATTEMPT'])}"
    root = Path(env["RUNNER_TEMP"]).resolve(strict=True) / f"nemochonk-input-{coordinate}"
    if "\n" in str(root) or "\r" in str(root):
        raise ValueError("invalid Nano reference destination")
    fetch(value["nemochonk_reference"], root)
    with open(env["GITHUB_ENV"], "a", encoding="utf-8") as output:
        print(f"NEMOCHONK_REFERENCE_DIR={root}", file=output)
        for field in ("reference_sha256", "reference_receipt_sha256", "source_sha"):
            name = "reference_source_sha" if field == "source_sha" else field
            print(f"NEMOCHONK_{name.upper()}={PIN[field]}", file=output)


if __name__ == "__main__":
    main()
