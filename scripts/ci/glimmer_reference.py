"""Plan and supervise the manual, isolated Glimmer reference. Planning uses only metadata."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci.model_inference_proofs import RUNNERS, repository_identity
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, shared_owned_completion
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import (
    SupervisionError, canonical, load_policy, validate_admission, write_unaccepted_record,
)
from scripts.release.ensure_model_snapshot import download_snapshot, ensure_snapshot, runner_cache_snapshot, runner_hub_cache

GIB = 1024**3
GPU0 = next(uuid for uuid, index in REGISTERED_CUDA_CARDS.items() if index == 0)
# The Windows guard also charges peak Job commit. Budget possible device
# backing, one source shard/header + tensor, then runtime/driver overhead.
DEVICE_CAP = 80 * GIB
HOST_CAP = DEVICE_CAP + 8 * GIB + 8 * GIB
POLICY = dict(schemaVersion=1, backend="windows-cuda", cudaDeviceUuid=GPU0, deadlineSeconds=7200,
              pollMillis=500, termGraceMillis=5000, hostFreeReserveBytes=8*GIB, childFootprintCapBytes=HOST_CAP,
              gpuFreeReserveBytes=6*GIB, childGpuCapBytes=DEVICE_CAP, stdoutCapBytes=2**20,
              stderrCapBytes=2**20, eventCapBytes=16*2**20)
SCRIPT = "scripts/ci/glimmer_reference_model.py"
DATA = "crates/llm/testdata/glimmer/"
MODEL_FILES = "release/glimmer-official-manifest.json"
CLOSURE = [
    SCRIPT, ".github/workflows/model-inference-proofs.yml", "scripts/ci/glimmer_reference.py",
    "scripts/ci/glimmer_reference_artifact.py", "scripts/ci/model_inference_proofs.py",
    "scripts/ci/sensenova_loop_assets.py", "scripts/ci/model_proof_resources.py",
    "scripts/media_campaign_supervisor.py", "scripts/media_campaign_windows.py",
    "scripts/release/veda_cuda_guard.py",
    "scripts/release/ensure_model_snapshot.py", "scripts/release/verify_model_snapshot.py",
    ".github/requirements/real-weights-sensenova-loop-reference-windows-x64-py312.txt",
    "scripts/ci/real-weights/candle-llm/install-reviewed-cpython-3-12.cmd",
    "crates/contracts/core-llm/src/glimmer/bf16.json",
    "crates/contracts/core-llm/src/glimmer/chat_template.jinja",
    *(DATA + name for name in ["geometry.json", "reference_inputs.json", "reference_tiny_inputs.json",
                               "geometry_image_patches.bin", "geometry_video_patches.bin"]),
]
FILES_SHA256 = "0288e2bf9dc742c98b0497e89c3fafdf541181a6feb72a3b53cc4d1f83e60c7d"


def pinned_build(manifest):
    geometry = json.loads((ROOT / DATA / "geometry.json").read_bytes())["publisher"]["bf16"]
    build, = [row for row in manifest["builds"] if row["build"] == "bf16"]
    files = build["files"]
    if ((build["repository"], build["revision"]) != (geometry["repo"], geometry["revision"])
            or hashlib.sha256(canonical(files)).hexdigest() != FILES_SHA256):
        raise ValueError("BF16 repository, revision or pinned file inventory changed")
    return {"repo": build["repository"], "revision": build["revision"],
            "sha256": {row["path"]: row["sha256"] for row in files}}


def closure():
    files = {key: digest(ROOT / key) for key in CLOSURE}
    model = pinned_build(json.loads((ROOT / MODEL_FILES).read_bytes()))
    files[MODEL_FILES + "#bf16"] = hashlib.sha256(canonical(model)).hexdigest()
    return files, model


def plan(backend, request, expected_sha):
    required = dict(selection="glimmer-reference", policy="glimmer-bf16-gpu0-v2",
                    source_sha=expected_sha, download_missing=True)
    if (backend != "candle-cuda" or canonical(request) != canonical(required)
            or os.environ.get("FLUX1_PAIR_TIER", "none") != "none"):
        raise ValueError("reference requires the exact standalone GPU0 selection and source")
    source = repository_identity(expected_sha)
    files, model = closure()
    for small, names in [(False, ["short", "window", "long", "image", "video", "tool", "schema"]),
                         (True, ["short", "window", "image", "video"])]:
        path = ROOT / DATA / ("reference_tiny_inputs.json" if small else "reference_inputs.json")
        cases = json.loads(path.read_bytes())
        if [case["name"] for case in cases] != names:
            raise ValueError("incomplete reference cases")
        for case in cases:
            ids = case["input_ids"] + case["forced_ids"]
            if (not case["forced_ids"] or not 1 <= len(ids) <= 24576
                    or case["position_ids"] != list(range(len(ids)))
                    or any(type(token) is not int or not 0 <= token < (256 if small else 202048) for token in ids)):
                raise ValueError("invalid frozen token or position IDs")
    return dict(runner=RUNNERS[backend], asset_setup="glimmer-reference", source=source,
                policy=POLICY, request=required, reference_script_sha256=files[SCRIPT],
                reference_files=files, model=model)


def stage(model):
    names = list(model["sha256"])
    source = dict(key="glimmer-1.5-bf16", repository=model["repo"], revision=model["revision"],
                  expected_files=names, download_files=names)
    hub = runner_hub_cache({}).resolve()
    snapshot = runner_cache_snapshot(source, hub)
    ensure_snapshot(source, snapshot, download_snapshot, download_root=hub)
    for name, expected in model["sha256"].items():
        file = snapshot / name
        if not file.resolve(strict=True).is_relative_to(hub) or digest(file) != expected:
            raise ValueError(f"unsealed Glimmer BF16 file {name}")
    return snapshot


def verify_execution(device, supervision):
    claim, process = supervision["device_claim"], supervision["process"]
    if (claim["device_uuid"] != GPU0 or claim["physical_index"] != 0
            or claim["lease_released"] is not True or claim["post_execution_verified"] is not True
            or not shared_owned_completion(claim)
            or claim["owned_execution_completion"] != process["owned_completion"]
            or process["owned_completion"]["root_returncode"] != 0
            or process["owned_completion"]["root_pid"] != process["pid"] or process["returncode"] != 0):
        raise ValueError("reference lacks the completed owned CUDA Job and released physical GPU0 lease")
    validate_admission(process["admission"], policy_sha256=hashlib.sha256(canonical(POLICY)).hexdigest())
    real = device["real"]
    if ((device["uuid"], device["ordinal"], device["visible"]) != (GPU0, 0, 1)
            or (real["passes"], real["tensor_count"], real["live_tensor_bytes"]) != (14, 1436, 59553253376)
            or (device["tiny"]["passes"], device["tiny"]["tensor_count"]) != (8, 124)
            or not real["live_tensor_bytes"] <= real["allocated_after_load_bytes"] <= device["peak_allocated_bytes"]
            <= device["peak_reserved_bytes"] <= POLICY["childGpuCapBytes"]):
        raise ValueError("reference lacks exact observed device, tensor, pass or allocator evidence")


def run(document):
    if (os.name != "nt" or os.environ.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.environ.get("GITHUB_ACTIONS") != "true" or os.environ["GITHUB_SHA"] != document["source"]["revision"]):
        raise RuntimeError("only explicit Actions dispatch on the registered CUDA route can generate a reference")
    root = Path(os.environ["RUNNER_TEMP"])
    run_id, attempt = int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])
    work = root / f"glimmer-work-{run_id}-{attempt}"
    out = root / f"glimmer-reference-{run_id}-{attempt}"
    work.mkdir()
    out.mkdir()
    write(work / "plan.json", document)
    write(work / "policy.json", POLICY)
    policy = load_policy(work / "policy.json")
    snapshot = stage(document["model"])
    env = offline_environment()
    for name in ["PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"]:
        env.pop(name, None)
    env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
    command = [sys.executable, "-I", str(ROOT / SCRIPT), str(work / "plan.json"), str(snapshot), str(out)]
    try:
        supervision = guarded(command, "candle-cuda", policy, work, env, label="reference")
    except SupervisionError as error:
        # Keep refusals out of the oracle tree and preserve the original failure.
        report = root / f"glimmer-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
        try:
            write_unaccepted_record(report, kind="glimmer-reference", error=error,
                                    coordinate=f"{document['source']['revision']}/{run_id}/{attempt}")
            print(report.read_text(encoding="utf-8"), flush=True)
        except OSError as failure:
            error.add_note(f"Could not retain supervision diagnostics: {failure}")
        raise
    finally:
        for path in work.glob("reference.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])
    device = json.loads((out / "device.json").read_bytes())
    verify_execution(device, supervision)
    receipt = dict(source_sha=document["source"]["revision"], manifest_sha256=digest(out / "manifest.json"),
                   tiny_manifest_sha256=digest(out / "tiny/manifest.json"), supervision=supervision,
                   device=device, policy=POLICY, run_id=run_id, run_attempt=attempt,
                   reference_files=document["reference_files"])
    write(out / "receipt.json", receipt)
    from scripts.ci.glimmer_reference_artifact import verify_directory
    verify_directory(out, receipt["source_sha"], run_id, attempt)
    print(json.dumps(dict(device, guarded_host_peak_bytes=supervision["process"]["peak_host_bytes"],
                          host_free_at_launch=supervision["process"]["host_free_at_launch"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    document = plan(args.backend, json.loads(os.environ[args.request_env]), args.expected_sha)
    if args.plan:
        print(json.dumps(document))
    else:
        run(document)
