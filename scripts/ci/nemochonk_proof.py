"""Plan a metadata-only NemoChonk reference or supervise its manual Windows capture."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci.model_inference_proofs import RUNNERS, repository_identity
from scripts.ci.nemochonk_oracle import prompts, provenance
from scripts.ci.nemochonk_reference import WIDTHS, validate_rows
from scripts.ci.validate_h3_vram_receipt import no_duplicate_object
from scripts.ci.model_proof_resources import (
    CudaClaimRejected, REGISTERED_CUDA_CARDS, validate_shared_release_record,
)
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import (
    SupervisionError, canonical, load_policy, validate_admission, write_unaccepted_record,
)
from scripts.release.ensure_model_snapshot import download_snapshot, ensure_snapshot, runner_cache_snapshot, runner_hub_cache

SELECTION = "nemochonk-reference"
GPU1 = next(uuid for uuid, index in REGISTERED_CUDA_CARDS.items() if index == 1)
GIB = 1024**3
# Stream individual packed tensors. Allow Windows Job commit to charge the full
# device budget plus transient CPU copies and runtime overhead.
POLICY = dict(schemaVersion=1, backend="windows-cuda", cudaDeviceUuid=GPU1, deadlineSeconds=7200,
              pollMillis=500, termGraceMillis=5000, hostFreeReserveBytes=8*GIB, childFootprintCapBytes=32*GIB,
              gpuFreeReserveBytes=6*GIB, childGpuCapBytes=16*GIB, stdoutCapBytes=2**20,
              stderrCapBytes=2**20, eventCapBytes=16*2**20)
MANIFEST = "crates/contracts/core-llm/src/nemochonk/snapshot/manifest.json"
MANIFEST_SHA256 = "0c1bff2cae78e4d236709b5415b3bb44301e18e25526dfe5d6478cfc9fee4d39"
DATA = "crates/llm/testdata/nemochonk/"
ORACLE = "scripts/ci/nemochonk_oracle/"
SCRIPT = "scripts/ci/nemochonk_proof.py"
RECORDER = "scripts/ci/nemochonk_reference.py"
FIXTURES = ("chat_goldens.json", "rules.json", "math_goldens.json")
CLOSURE = (
    SCRIPT, RECORDER, MANIFEST, ".github/workflows/model-inference-proofs.yml",
    "scripts/ci/model_inference_proofs.py", "scripts/ci/sensenova_loop_assets.py",
    "scripts/ci/model_proof_resources.py", "scripts/media_campaign_supervisor.py",
    "scripts/media_campaign_windows.py", "scripts/release/veda_cuda_guard.py",
    "scripts/release/ensure_model_snapshot.py", "scripts/release/verify_model_snapshot.py",
    ".github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt",
    "scripts/ci/real-weights/candle-llm/install-reviewed-cpython-3-12.cmd",
    *(DATA + name for name in (*FIXTURES, "publisher.json")),
)


def read(path):
    return json.loads((ROOT / path).read_bytes(), object_pairs_hook=no_duplicate_object)


def frozen_cases():
    rows = prompts()
    if [row["name"] for row in rows[:6]] != ["low", "high", "max", "history", "ordered", "parallel"] or len(rows) != 10:
        raise ValueError("incomplete publisher case inventory")
    return rows


def closure():
    files = {name: digest(ROOT / name) for name in CLOSURE}
    for path in (ROOT / ORACLE).iterdir():
        if path.suffix in {".py", ".json"}:
            files[ORACLE + path.name] = digest(path)
    if files[MANIFEST] != MANIFEST_SHA256:
        raise ValueError("changed publisher file inventory")
    return files


def plan(backend, request, expected_sha):
    required = dict(selection=SELECTION, policy="nemochonk-gpu1-v1", source_sha=expected_sha, download_missing=True)
    if (backend != "candle-cuda" or canonical(request) != canonical(required)
            or os.environ.get("FLUX1_PAIR_TIER", "none") != "none"):
        raise ValueError("requires the exact standalone NemoChonk GPU1 request and source")
    source = repository_identity(expected_sha)
    files = closure()
    cases = frozen_cases()
    return dict(runner=RUNNERS[backend], asset_setup=SELECTION, source=source, request=required,
                policy=POLICY, reference_files=files, cases=[case["name"] for case in cases],
                model=read(MANIFEST))


def stage(model):
    entries = model["shards"] + model["sidecars"]
    names = [entry["name"] for entry in entries]
    source = dict(key=SELECTION, repository=model["repository"], revision=model["revision"],
                  expected_files=names, download_files=names)
    hub = runner_hub_cache({}).resolve()
    snapshot = runner_cache_snapshot(source, hub)
    ensure_snapshot(source, snapshot, download_snapshot, download_root=hub)
    for entry in entries:
        path = snapshot / entry["name"]
        if (not path.resolve(strict=True).is_relative_to(hub) or path.stat().st_size != entry["size"]
                or digest(path) != entry["sha256"]):
            raise ValueError(f"unverified snapshot file {entry['name']}")
    return snapshot


def verify_execution(evidence, supervision):
    process = supervision["process"]
    validate_shared_release_record(supervision["device_claim"], [{"supervision": process}], dict(
        backend="candle-cuda", required_cuda_device_uuid=GPU1, required_cuda_physical_index=1,
    ))
    admission = validate_admission(process["admission"], policy_sha256=hashlib.sha256(canonical(POLICY)).hexdigest())
    fields = ("backend", "cudaDeviceUuid", "childGpuCapBytes", "gpuFreeReserveBytes",
              "childFootprintCapBytes", "hostFreeReserveBytes", "deadlineSeconds")
    if any(admission[key] != POLICY[key] for key in fields) or process["owned_completion"]["root_returncode"] != 0:
        raise ValueError("admission differs from GPU1 policy")
    if supervision["device_claim"]["admission_baseline"]["admitted_total_mib"] < 94 * 1024:
        raise ValueError("GPU1 does not have 96 GiB class capacity")
    peaks = (evidence["peak_allocated_bytes"], evidence["peak_reserved_bytes"])
    if (evidence["device_uuid"] != GPU1 or evidence["capability"] != [12, 0]
            or evidence["device_bytes"] < 94 * GIB or evidence["tf32"] is not False
            or type(evidence["tensors_read"]) is not int or evidence["tensors_read"] <= 0
            or type(evidence["bytes_read"]) is not int or evidence["bytes_read"] <= 0
            or evidence["torch"] != "2.11.0+cu130" or evidence["cuda"] != "13.0"
            or any(type(value) is not int for value in peaks)
            or not 0 < peaks[0] <= peaks[1] <= POLICY["childGpuCapBytes"]):
        raise ValueError("invalid CUDA witness for the registered physical GPU1")


def verify_rows(binary, cases, inputs, expected_sha256, *, collect=False):
    if len(cases) != len(inputs) or binary.stat().st_size != len(inputs) * sum(WIDTHS.values()) * 4:
        raise ValueError("incomplete reference cases or unexpected binary size")
    checksum = hashlib.sha256()
    with binary.open("rb") as stream:
        for case, prompt in zip(cases, inputs, strict=True):
            ids, rows = prompt["ids"], {}
            if (case["name"] != prompt["name"] or canonical(case["ids"]) != canonical(ids)
                    or set(case["rows"]) != set(WIDTHS)):
                raise ValueError("missing or retokenized reference case")
            for key, width in WIDTHS.items():
                location = dict(offset_bytes=stream.tell(), elements=width)
                if canonical(case["rows"][key]) != canonical(location):
                    raise ValueError(f"incorrect reference row location for {key}")
                raw = stream.read(width * 4)
                checksum.update(raw)
                rows[key] = struct.unpack(f"<{width}f", raw)
            validate_rows(case["name"], rows, case["greedy_id"], ids)
            if collect:
                case["rows"] = rows
        if stream.read(1) or checksum.hexdigest() != expected_sha256:
            raise ValueError("reference row digest differs from the decoded bytes")


def verify_capture(out, document, supervision, *, collect=False):
    """Validate the sealed capture. For comparison retain the exact rows whose bytes we verified."""
    files = document["reference_files"]
    if files != closure() or document["model"] != read(MANIFEST):
        raise ValueError("reference source changed during capture")
    evidence = read(out / "reference.json")
    verify_execution(evidence, supervision)
    for field, expected in provenance().items():
        if canonical(evidence[field]) != canonical(expected):
            raise ValueError(f"reference differs from planned source for {field}")
    verify_rows(out / "rows.f32le", evidence["cases"], frozen_cases(), evidence["rows_sha256"], collect=collect)
    return evidence


def run(document):
    source = document["source"]["revision"]
    env = os.environ
    ref = env.get("GITHUB_REF", "")
    if (os.name != "nt" or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or env.get("GITHUB_ACTIONS") != "true"
            or env.get("GITHUB_SHA") != source or env.get("GITHUB_WORKFLOW_SHA") != source
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference"
            or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/.github/workflows/model-inference-proofs.yml@{ref}"):
        raise RuntimeError("reference execution requires explicit Windows Actions dispatch")
    root = Path(os.environ["RUNNER_TEMP"])
    run_id, attempt = int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    work = root / f"nemochonk-work-{run_id}-{attempt}"
    out = root / f"nemochonk-reference-{run_id}-{attempt}"
    report = root / f"nemochonk-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
    try:
        work.mkdir()
        out.mkdir()
        write(work / "plan.json", document)
        write(work / "policy.json", POLICY)
        policy = load_policy(work / "policy.json")
        snapshot = stage(document["model"])
        # Isolate imports; only the supervised child may load the CUDA implementation.
        child = ("import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
                 "from scripts.ci.nemochonk_oracle import capture; "
                 "capture(Path(sys.argv[2]),Path(sys.argv[3]),sys.argv[4])")
        command = [sys.executable, "-I", "-c", child, str(ROOT), str(snapshot), str(out), GPU1]
        env = offline_environment()
        for name in ["PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]:
            env.pop(name, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        supervision = guarded(command, "candle-cuda", policy, work, env, label="reference")
        reference_hash = digest(out / "reference.json")
        evidence = verify_capture(out, document, supervision)
        if digest(out / "reference.json") != reference_hash:
            raise ValueError("reference changed during verification")
        (out / "LICENSE.md").write_bytes((snapshot / "LICENSE.md").read_bytes())
        if digest(out / "LICENSE.md") != next(entry["sha256"] for entry in document["model"]["sidecars"]
                                              if entry["name"] == "LICENSE.md"):
            raise ValueError("changed publisher license")
        write(out / "receipt.json", dict(source_sha=source, run_id=run_id, run_attempt=attempt,
              reference_files=document["reference_files"], policy=POLICY, supervision=supervision,
              reference_sha256=reference_hash, rows_sha256=evidence["rows_sha256"]))
    except Exception as error:
        failure = error if isinstance(error, SupervisionError) else SupervisionError("capture-failed", str(error))
        if isinstance(error, CudaClaimRejected):
            failure.detail = canonical(error.diagnostic).decode()
        try:
            write_unaccepted_record(report, kind=SELECTION, error=failure, coordinate=f"{source}/{run_id}/{attempt}")
        except OSError as diagnostic:
            error.add_note(f"Could not retain failure evidence: {diagnostic}")
        raise
    finally:
        for path in work.glob("reference.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env], object_pairs_hook=no_duplicate_object)
    document = plan(args.backend, request, args.expected_sha)
    if args.plan:
        print(json.dumps(document))
    else:
        run(document)
