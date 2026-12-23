"""Plan and supervise the manual full-depth Glimmer training oracle."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_reference as bf16, glimmer_training_contract as spec
from scripts.ci import glimmer_reference_history as replay
from scripts.ci.glimmer_quant_reference import mapping_block, plan_sha256, verify_source_bytes
from scripts.ci.model_inference_proofs import RUNNERS, repository_identity
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, shared_owned_completion
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import (
    SupervisionError, canonical, load_policy, validate_admission, write_unaccepted_record,
)
from scripts.release.ensure_model_snapshot import runner_hub_cache

NAME = "glimmer-training-reference"
CALLER = ".github/workflows/real-weights.yml"
FIELD = "glimmer_training_reference_request"
WORKFLOW = f".github/workflows/{NAME}.yml"
CHILD = "scripts/ci/glimmer_training_model.py"
CLOSURE = [WORKFLOW, CHILD, replay.PATH, "scripts/ci/glimmer_training_reference.py", "scripts/ci/glimmer_training_contract.py",
           "scripts/ci/glimmer_training_artifact.py", "scripts/ci/glimmer_quant_reference.py",
           "scripts/ci/glimmer_quant_reference_artifact.py", "scripts/ci/glimmer_quant_reference_formats.py",
           "scripts/tests/test_glimmer_training_reference.py", "scripts/check_model_inference_policy.py",
           spec.DATA + "training_oracle.md", *(spec.DATA + name for name in spec.GRANT["inputs"])]


def caller_route(text):
    profile = mapping_block(text, "      profile:")
    options, = [line.strip() for line in profile if line.strip().startswith("options: [")]
    field = mapping_block(text, "      " + FIELD + ":")
    job = mapping_block(text, "  " + NAME + ":")
    selector = mapping_block(text, "  validate-selection:")
    queue = mapping_block(text, "concurrency:")
    dispatch = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{NAME}'"
    group = ["        " + dispatch + " &&",
             "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    if (not {"on:", "  workflow_dispatch:"} <= set(text.splitlines())
            or options[10:-1].split(", ").count(NAME) != 1
            or not {"        type: choice", "        required: true", '        default: ""'} <= set(profile)
            or not {"        type: string", "        required: false", "        default: '{}'"} <= set(field)
            or "          MODEL_PROFILE: ${{ inputs.profile }}" not in selector
            or "        run: python3.12 scripts/check_model_inference_policy.py --validate-selection" not in selector
            or job != ["  " + NAME + ":", "    needs: validate-selection", "    if: " + dispatch,
                       "    permissions:", "      contents: read", "    uses: ./" + WORKFLOW, "    with:",
                       "      request: ${{ inputs." + FIELD + " }}"]
            or queue[4:6] != group or "  cancel-in-progress: false" not in queue):
        raise ValueError("training oracle requires the registered queued manual caller")
    return dict(profile=NAME, input=field, job=job, selector=selector, queue=group)


def closure():
    files, model = bf16.closure()
    files.update({name: digest(ROOT / name) for name in CLOSURE})
    route = caller_route((ROOT / CALLER).read_text(encoding="utf-8"))
    files[CALLER + "#" + NAME] = plan_sha256(route)
    return files, model


def exact_request(request, sha):
    if (not isinstance(request, dict) or not re.fullmatch("[0-9a-f]{40}", sha)
            or type(request.get("gpu")) is not int or request["gpu"] not in (0, 1)
            or canonical(request) != canonical(dict(selection=NAME, gpu=request["gpu"], source_sha=sha,
                                                      policy="glimmer-training-v1", download_missing=True))):
        raise ValueError("exact training source, profile, registered GPU and resource policy required")
    uid, = [card for card, index in REGISTERED_CUDA_CARDS.items() if index == request["gpu"]]
    return dict(bf16.POLICY, cudaDeviceUuid=uid)


def plan(request, sha):
    policy = exact_request(request, sha)
    source = repository_identity(sha)
    files, model = closure()
    return dict(request=request, source=source, model=model, reference_files=files, policy=policy,
                contract=spec.contract(), runner=RUNNERS["candle-cuda"])


def require_caller(env, request, sha):
    ref = env["GITHUB_REF"]
    inputs = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["inputs"]
    if (env["GITHUB_EVENT_NAME"] != "workflow_dispatch" or env["GITHUB_ACTIONS"] != "true"
            or env["GITHUB_REPOSITORY"].lower() != "sceneworks/inference"
            or env["GITHUB_SHA"] != sha or env["GITHUB_WORKFLOW_SHA"] != sha
            or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env["GITHUB_WORKFLOW_REF"] != f"SceneWorks/inference/{CALLER}@{ref}"
            or inputs["profile"] != NAME or canonical(json.loads(inputs[FIELD])) != canonical(request)):
        raise ValueError("training oracle caller or request mismatch")


def checkout(env, root, cwd):
    run, attempt = env["GITHUB_RUN_ID"], env["GITHUB_RUN_ATTEMPT"]
    name = f"glimmer-training-src-{run}-{attempt}"
    path = Path(env["GITHUB_WORKSPACE"]).resolve(strict=True) / name
    if (not all(re.fullmatch("[1-9][0-9]*", n) for n in (run, attempt))
            or env["MODEL_PROOF_RUNNER_ENVIRONMENT"] != "self-hosted" or env["GLIMMER_TRAINING_CWD"] != name
            or path.is_symlink() or getattr(path, "is_junction", lambda: False)()
            or path.resolve(strict=True) != path or root.resolve() != path or cwd.resolve() != path):
        raise ValueError("isolated run-attempt checkout required")
    return int(run), int(attempt)


def verify_execution(device, supervision, policy):
    uid = policy["cudaDeviceUuid"]
    claim, process = supervision["device_claim"], supervision["process"]
    owned = process["owned_completion"]
    if (claim["device_uuid"] != uid or type(claim["physical_index"]) is not int
            or claim["physical_index"] != REGISTERED_CUDA_CARDS[uid]
            or claim["lease_released"] is not True or claim["post_execution_verified"] is not True
            or not shared_owned_completion(claim) or claim["owned_execution_completion"] != owned
            or owned["scope"] != "supervisor-owned-windows-job" or owned["root_pid"] != process["pid"]
            or owned["root_returncode"] != 0 or process["returncode"] != 0):
        raise ValueError("missing successful Windows Job completion or physical CUDA lease release")
    admission = validate_admission(process["admission"], policy_sha256=plan_sha256(policy))
    for key in ("backend", "cudaDeviceUuid", "childFootprintCapBytes", "childGpuCapBytes",
                "hostFreeReserveBytes", "gpuFreeReserveBytes", "deadlineSeconds"):
        if admission[key] != policy[key]:
            raise ValueError("wrong resource admission")
    if (type(process["returncode"]) is not int or type(process["pid"]) is not int
            or type(process["peak_host_bytes"]) is not int
            or (process["peak_gpu_bytes"] is not None and type(process["peak_gpu_bytes"]) is not int)):
        raise ValueError("wrong supervision field type")
    hosts = [s for s in process["samples"] if s["phase"] == "process-sample"]
    gpu = [s for s in process["samples"] if s["phase"] == "cuda-global-used-upper-bound-sample"]
    peak = process["peak_gpu_bytes"]
    if (process["host_free_at_launch"] != admission["hostAvailableBytes"]
            or process["gpu_free_at_launch"] != admission["gpuAvailableBytes"]
            or not hosts or not 0 < process["peak_host_bytes"] <= policy["childFootprintCapBytes"]
            or any(type(s["peak_bytes"]) is not int or not 0 <= s["peak_bytes"] <= process["peak_host_bytes"] for s in hosts)
            or (peak is None and not gpu)
            or (peak is not None and not 0 < peak <= policy["childGpuCapBytes"])
            or any(s["cudaDeviceUuid"] != uid or any(type(s[k]) is not int for k in
                   ("gpuFreeBytes", "childGlobalUsedGrowthBytes", "globalUsedUpperBoundBytes"))
                   or s["gpuFreeBytes"] < policy["gpuFreeReserveBytes"]
                   or not 0 <= s["childGlobalUsedGrowthBytes"] <= policy["childGpuCapBytes"]
                   or s["globalUsedUpperBoundBytes"] < 0 for s in gpu)):
        raise ValueError("missing or inconsistent bounded CUDA and host observations")
    real = device["real"]
    if (not all(type(x) is int for x in [device["ordinal"], device["visible"], device["total_bytes"],
                                         device["peak_allocated_bytes"], device["peak_reserved_bytes"], *real.values()])
            or (device["uuid"], device["ordinal"], device["visible"]) != (uid, 0, 1)
            or device["torch"] != spec.CONDITIONS["torch"] or not device["name"] or device["cuda"] != "13.0"
            or real != dict(tensor_count=1436, live_tensor_bytes=59553253376, passes=8, backwards=4,
                            frozen_versions=1436, allocated_after_load_bytes=real["allocated_after_load_bytes"])
            or not real["live_tensor_bytes"] <= real["allocated_after_load_bytes"] <= device["peak_allocated_bytes"]
            <= device["peak_reserved_bytes"] <= min(device["total_bytes"], policy["childGpuCapBytes"])):
        raise ValueError("wrong training device, full-depth passes, frozen tensor count or allocator peak")


def run(document):
    from scripts.ci.glimmer_training_artifact import verify_directory
    sha = document["source"]["revision"]
    require_caller(os.environ, document["request"], sha)
    run_id, attempt = checkout(os.environ, ROOT, Path.cwd())
    if os.name != "nt" or os.environ["GLIMMER_TRAINING_PLAN_SHA256"] != plan_sha256(document):
        raise ValueError("native Windows source, fixtures or hosted plan changed")
    temp = Path(os.environ["RUNNER_TEMP"])
    work = temp / f"glimmer-training-work-{run_id}-{attempt}"
    out = temp / f"{NAME}-{run_id}-{attempt}"
    report = temp / f"glimmer-training-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
    work.mkdir()
    out.mkdir()
    coordinate = f"{sha}/{run_id}/{attempt}"
    try:
        write(work / "plan.json", document)
        write(work / "policy.json", document["policy"])
        snapshot = bf16.stage(document["model"])
        env = offline_environment()
        for key in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE",
                    "PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(key, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        command = [sys.executable, "-I", str(ROOT / CHILD), str(work / "plan.json"), str(snapshot), str(out)]
        supervision = guarded(command, "candle-cuda", load_policy(work / "policy.json"), work, env, label="training")
        device = json.loads((out / "device.json").read_bytes())
        verify_execution(device, supervision, document["policy"])
        verify_source_bytes(snapshot, document["model"], runner_hub_cache({}).resolve())
        if plan(document["request"], sha) != document:
            raise ValueError("training reference source changed")
        write(out / "receipt.json", dict(plan=document, plan_sha256=plan_sha256(document), run_id=run_id,
                run_attempt=attempt, supervision=supervision, device=device, manifest_sha256=digest(out / "manifest.json")))
        receipt = verify_directory(out, sha, run_id, attempt, document["request"]["gpu"])
        print(json.dumps(dict(receipt_sha256=receipt, device=device)))
    except Exception as error:
        if isinstance(error, SupervisionError):
            write_unaccepted_record(report, kind=NAME, error=error, coordinate=coordinate)
        else:
            report.parent.mkdir(parents=True, exist_ok=True)
            write(report, dict(accepted=False, kind=NAME, coordinate=coordinate, failure=type(error).__name__))
            report.with_suffix(".json.sha256").write_text(f"{digest(report)}  {report.name}\n", encoding="utf-8")
        raise
    finally:
        for path in work.glob("training.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", choices=["MODEL_PROOF_REQUEST"], required=True)
    parser.add_argument("--expected-sha", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    require_caller(os.environ, request, args.expected_sha)
    document = plan(request, args.expected_sha)
    if args.plan:
        print(json.dumps(document, allow_nan=False))
    else:
        run(document)
