"""Source-bound plan and guarded producer for independent Glimmer quantized references.

Planning reads metadata only. The reviewed Windows CUDA child performs all tensor work
for one exact checkpoint and mode. The BF16 reference's workflow and closure are unchanged.
"""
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

from scripts.ci import glimmer_reference as bf16, glimmer_reference_artifact as bf16_artifact
from scripts.ci.model_inference_proofs import RUNNERS, repository_identity
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, shared_owned_completion
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import (
    SupervisionError, canonical, load_policy, validate_admission, write_unaccepted_record,
)
from scripts.release.ensure_model_snapshot import (
    download_snapshot, ensure_snapshot, runner_cache_snapshot, runner_hub_cache,
)

SELECTION = "glimmer-quant-reference"
POLICY_ID = "glimmer-quantized-gpu0-v1"
GPU1_POLICY_ID = "glimmer-quantized-gpu1-v1"
BACKEND = "candle-cuda"
POLICY = dict(bf16.POLICY)
GPU0 = bf16.GPU0
GPU1 = next(uuid for uuid, index in REGISTERED_CUDA_CARDS.items() if index == 1)
POLICIES = {POLICY_ID: POLICY, GPU1_POLICY_ID: dict(POLICY, cudaDeviceUuid=GPU1)}
SCRIPT = "scripts/ci/glimmer_quant_reference_model.py"
WORKFLOW = ".github/workflows/glimmer-quant-reference.yml"
CALLER_WORKFLOW = ".github/workflows/real-weights.yml"
CALLER_INPUT = "glimmer_quant_reference_request"
ROUTE_KEY = CALLER_WORKFLOW + "#glimmer-quant-reference"
MODEL_FILES = bf16.MODEL_FILES
DATA = bf16.DATA
CLOSURE = [
    WORKFLOW, "scripts/ci/glimmer_quant_reference.py", SCRIPT,
    "scripts/ci/glimmer_quant_reference_formats.py", "scripts/ci/glimmer_quant_reference_artifact.py",
    "scripts/tests/test_glimmer_quant_reference.py", DATA + "quant_reference.md",
    *("crates/contracts/core-llm/src/glimmer/" + name for name in
      ("config.json", "int4.json", "nvfp4.json", "int4_quant.json", "nvfp4_quant.json")),
]
REQUEST_FIELDS = {"selection", "policy", "source_sha", "download_missing", "build", "mode", "bf16_reference"}


def policy_for(policy_id):
    if not isinstance(policy_id, str) or policy_id not in POLICIES:
        raise ValueError("quantized reference requires an exact registered CUDA policy")
    return dict(POLICIES[policy_id])


def mapping_block(text, header):
    """Extract one source-owned YAML mapping by its exact indentation/header.

    The shared workflow uses block mappings and a single flow-list profile
    declaration. Reject a structural change instead of trying to interpret
    arbitrary YAML in the metadata-only stdlib controller.
    """
    lines = text.splitlines()
    indices = [i for i, line in enumerate(lines) if line == header]
    if len(indices) != 1:
        raise ValueError(f"missing or duplicate quantized route mapping: {header.strip()}")
    indent = len(header) - len(header.lstrip())
    block = [header]
    for line in lines[indices[0]+1:]:
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if len(line) - len(line.lstrip()) <= indent:
            break
        block.append(line.rstrip())
    return block


def caller_route_fragment(text):
    """Bind only actual caller-profile semantics, independent of other jobs."""
    if not {"on:", "  workflow_dispatch:"} <= set(text.splitlines()):
        raise ValueError("quantized reference needs the registered manual caller")
    profile = mapping_block(text, "      profile:")
    options = [line.strip() for line in profile if line.strip().startswith("options: [")]
    if (not {"        type: choice", "        required: true", '        default: ""'} <= set(profile)
            or len(options) != 1 or not options[0].endswith("]")
            or [part.strip().strip("\"'") for part in options[0][len("options: ["):-1].split(",")].count(SELECTION) != 1):
        raise ValueError("quantized reference is not one explicit real-weights profile")
    field = mapping_block(text, f"      {CALLER_INPUT}:")
    if ("        type: string" not in field or "        required: false" not in field
            or "        default: '{}'" not in field):
        raise ValueError("invalid quantized reference caller input")
    call = mapping_block(text, f"  {SELECTION}:")
    expected_call = [f"  {SELECTION}:", "    needs: validate-selection",
                     f"    if: github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'",
                     "    permissions:", "      contents: read", "      actions: read",
                     f"    uses: ./{WORKFLOW}", "    with:",
                     f"      request: ${{{{ inputs.{CALLER_INPUT} }}}}"]
    if call != expected_call:
        raise ValueError("quantized reference must call the same-commit reusable workflow after manual selection")
    selector = mapping_block(text, "  validate-selection:")
    if ("          MODEL_PROFILE: ${{ inputs.profile }}" not in selector
            or "        run: python3.12 scripts/check_model_inference_policy.py --validate-selection" not in selector):
        raise ValueError("missing explicit caller selection barrier")
    group = mapping_block(text, "concurrency:")
    unique = ["concurrency:", "  group: >-",
              f"    ${{{{ github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}' &&",
              "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    if group[:len(unique)] != unique or "  cancel-in-progress: false" not in group:
        raise ValueError("quantized reference caller must preserve each queued manual run")
    return dict(workflow=CALLER_WORKFLOW, profile=SELECTION, event="workflow_dispatch",
                profile_selection=[line for line in profile if not line.strip().startswith("options:")],
                input=field, selector=selector, call=call, queue=unique + ["  cancel-in-progress: false"])


def route_identity(source, files):
    return dict(workflow=CALLER_WORKFLOW, profile=SELECTION, event="workflow_dispatch",
                source_sha=source, fragment_sha256=files[ROUTE_KEY])


def require_dispatch_caller(environment, request, expected_sha):
    """The reusable workflow inherits the caller's GitHub context and event."""
    ref = environment.get("GITHUB_REF", "")
    expected_ref = f"SceneWorks/inference/{CALLER_WORKFLOW}@{ref}"
    if (environment.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or environment.get("GITHUB_ACTIONS") != "true"
            or environment.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference"
            or environment.get("GITHUB_SHA") != expected_sha or environment.get("GITHUB_WORKFLOW_SHA") != expected_sha
            or not ref.startswith(("refs/heads/", "refs/tags/"))
            or environment.get("GITHUB_WORKFLOW_REF") != expected_ref):
        raise ValueError("quantized reference requires the exact registered manual caller")
    try:
        event = json.loads(Path(environment["GITHUB_EVENT_PATH"]).read_bytes())
        inputs = event["inputs"]
        bound = json.loads(inputs[CALLER_INPUT])
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise ValueError("missing caller workflow_dispatch profile or request") from error
    if inputs.get("profile") != SELECTION or canonical(bound) != canonical(request):
        raise ValueError("caller workflow_dispatch profile/request differs from reusable workflow request")


def closure(build):
    from scripts.ci.glimmer_quant_reference_formats import pinned_model

    # The reference inherits the BF16 equations, receipt checks, shared guards and inputs
    # verbatim. Its own closure includes the selected quantized manifest row, not unrelated
    # releases (in particular adding Q8 rows cannot invalidate the pinned BF16 reference).
    files, _ = bf16.closure()
    files.update({key: digest(ROOT / key) for key in CLOSURE})
    files[ROUTE_KEY] = hashlib.sha256(canonical(caller_route_fragment((ROOT / CALLER_WORKFLOW).read_text(encoding="utf-8")))).hexdigest()
    manifest = json.loads((ROOT / MODEL_FILES).read_bytes())
    model = pinned_model(build, manifest)
    selected, = [row for row in manifest["builds"] if row["build"] == build]
    files[MODEL_FILES + "#" + build] = hashlib.sha256(canonical(selected)).hexdigest()
    return files, model


def exact_request(request, expected_sha):
    from scripts.ci.glimmer_quant_reference_formats import MODES

    if (not isinstance(request, dict) or set(request) != REQUEST_FIELDS
            or request["selection"] != SELECTION
            or not isinstance(expected_sha, str) or not re.fullmatch("[0-9a-f]{40}", expected_sha)
            or request["source_sha"] != expected_sha or request["download_missing"] is not True
            or not isinstance(request["build"], str) or request["build"] not in MODES
            or not isinstance(request["mode"], str) or request["mode"] not in MODES[request["build"]]):
        raise ValueError("quantized reference requires its exact source, build and mode")
    policy_for(request["policy"])
    bf16_artifact.validate_request({"selection": bf16_artifact.PROOFS[BACKEND],
                                    "glimmer_reference": request["bf16_reference"]}, BACKEND)


def validate_inputs():
    cases = json.loads((ROOT / DATA / "reference_inputs.json").read_bytes())
    if [case["name"] for case in cases] != ["short", "window", "long", "image", "video", "tool", "schema"]:
        raise ValueError("incomplete frozen Glimmer quantized reference cases")
    for case in cases:
        ids = case["input_ids"] + case["forced_ids"]
        if (not case["forced_ids"] or not 1 <= len(ids) <= 24576
                or case["position_ids"] != list(range(len(ids)))
                or any(type(token) is not int or not 0 <= token < 202048 for token in ids)):
            raise ValueError("invalid frozen token or position IDs")
    return cases


def plan(request, expected_sha):
    exact_request(request, expected_sha)
    source = repository_identity(expected_sha)
    bf16_artifact.verify_ancestry(request["bf16_reference"]["source_sha"], expected_sha)
    files, model = closure(request["build"])
    validate_inputs()
    return dict(runner=RUNNERS[BACKEND], source=source, policy=policy_for(request["policy"]), request=request,
                reference_script_sha256=files[SCRIPT], reference_files=files, model=model,
                caller_route=route_identity(expected_sha, files),
                bf16_model=bf16.pinned_build(json.loads((ROOT / MODEL_FILES).read_bytes())))


def plan_sha256(document):
    return hashlib.sha256(canonical(document)).hexdigest()


def source_members(model):
    names = model["sha256"]
    if not names or any(not isinstance(name, str) or not name or Path(name).name != name
                        or name in {".", ".."} or any(c in name for c in ("/", "\\", ":"))
                        for name in names):
        raise ValueError("invalid quantized checkpoint member name")
    return names


def verify_source_bytes(snapshot, model, hub):
    names = source_members(model)
    if (not snapshot.resolve(strict=True).is_relative_to(hub)
            or snapshot.resolve(strict=True) == hub):
        raise ValueError("quantized checkpoint must resolve inside the fleet Hub cache")
    for name, expected in names.items():
        # No mutable aliases outside the pinned cache.
        file = snapshot / name
        if (not file.is_file() or not file.resolve(strict=True).is_relative_to(hub)
                or digest(file) != expected):
            raise ValueError(f"unsealed quantized checkpoint member {name}")


def stage(model):
    names = list(source_members(model))
    source = dict(key="glimmer-1.5-" + model["build"], repository=model["repo"],
                  revision=model["revision"], expected_files=names, download_files=names)
    hub = runner_hub_cache({}).resolve()
    snapshot = runner_cache_snapshot(source, hub)
    if not snapshot.resolve().is_relative_to(hub) or snapshot.resolve() == hub:
        raise ValueError("quantized checkpoint path escapes the fleet Hub cache")
    ensure_snapshot(source, snapshot, download_snapshot, download_root=hub)
    verify_source_bytes(snapshot, model, hub)
    return snapshot


def verify_execution(device, supervision, model, policy_id):
    policy = policy_for(policy_id)
    uuid = policy["cudaDeviceUuid"]
    index = REGISTERED_CUDA_CARDS[uuid]
    claim, process = supervision["device_claim"], supervision["process"]
    if (claim["device_uuid"] != uuid or type(claim["physical_index"]) is not int or claim["physical_index"] != index
            or claim["lease_released"] is not True or claim["post_execution_verified"] is not True
            or not shared_owned_completion(claim)
            or claim["owned_execution_completion"] != process["owned_completion"]
            or process["owned_completion"]["scope"] != "supervisor-owned-windows-job"
            or process["owned_completion"]["root_returncode"] != 0
            or process["owned_completion"]["root_pid"] != process["pid"] or process["returncode"] != 0):
        raise ValueError("reference lacks the completed owned CUDA Job and released selected physical GPU lease")
    admission = validate_admission(process["admission"], policy_sha256=hashlib.sha256(canonical(policy)).hexdigest())
    policy_fields = ("backend", "cudaDeviceUuid", "childGpuCapBytes", "gpuFreeReserveBytes",
                     "childFootprintCapBytes", "hostFreeReserveBytes", "deadlineSeconds")
    if any(admission.get(key) != policy[key] for key in policy_fields):
        raise ValueError("reference admission differs from the exact resource policy")
    gpu_peak = process["peak_gpu_bytes"]
    if (type(process["peak_host_bytes"]) is not int
            or not 0 < process["peak_host_bytes"] <= policy["childFootprintCapBytes"]
            or process["host_free_at_launch"] != admission["hostAvailableBytes"]
            or process["gpu_free_at_launch"] != admission["gpuAvailableBytes"]
            or (gpu_peak is not None and (type(gpu_peak) is not int or not 0 < gpu_peak <= policy["childGpuCapBytes"]))):
        raise ValueError("invalid guarded process memory evidence")
    host_samples = [sample for sample in process["samples"] if sample.get("phase") == "process-sample"]
    wddm_samples = [sample for sample in process["samples"] if sample.get("phase") == "cuda-global-used-upper-bound-sample"]
    if (not host_samples or any(type(sample["peak_bytes"]) is not int
                               or not 0 <= sample["peak_bytes"] <= process["peak_host_bytes"] for sample in host_samples)
            or (gpu_peak is None and not wddm_samples)
            or any(sample["cudaDeviceUuid"] != uuid or type(sample["gpuFreeBytes"]) is not int
                   or sample["gpuFreeBytes"] < policy["gpuFreeReserveBytes"]
                   or type(sample["childGlobalUsedGrowthBytes"]) is not int
                   or not 0 <= sample["childGlobalUsedGrowthBytes"] <= policy["childGpuCapBytes"]
                   or type(sample["globalUsedUpperBoundBytes"]) is not int
                   or sample["globalUsedUpperBoundBytes"] < 0 for sample in wddm_samples)):
        raise ValueError("reference lacks bounded host and CUDA watchdog evidence")
    real = device["real"]
    integers = [device["ordinal"], device["visible"], device["total_bytes"], device["peak_allocated_bytes"],
                device["peak_reserved_bytes"], real["passes"], real["tensor_count"],
                real["live_tensor_bytes"], real["allocated_after_load_bytes"]]
    if (not all(type(n) is int for n in integers) or (device["uuid"], device["ordinal"], device["visible"]) != (uuid, 0, 1)
            or not isinstance(device["name"], str) or not device["name"]
            or not isinstance(device["cuda"], str) or not device["cuda"]
            or not isinstance(device["operator_witnesses"], list) or not device["operator_witnesses"]
            or (real["passes"], real["tensor_count"], real["live_tensor_bytes"]) != (14, model["tensor_count"], model["live_tensor_bytes"])
            or not 0 < real["live_tensor_bytes"] <= real["allocated_after_load_bytes"] <= device["peak_allocated_bytes"]
            <= device["peak_reserved_bytes"] <= min(policy["childGpuCapBytes"], device["total_bytes"])):
        raise ValueError("reference lacks exact observed device, tensor, case, operator or allocator evidence")


def require_run_checkout(root, environment, working_directory):
    run, attempt = environment.get("GITHUB_RUN_ID", ""), environment.get("GITHUB_RUN_ATTEMPT", "")
    if (environment.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or environment.get("GITHUB_ACTIONS") != "true"
            or environment.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference"
            or environment.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted"
            or not re.fullmatch("[1-9][0-9]*", run) or not re.fullmatch("[1-9][0-9]*", attempt)):
        raise ValueError("reference requires an explicit self-hosted SceneWorks Actions run coordinate")
    name = f"glimmer-quant-src-{run}-{attempt}"
    expected = Path(environment["GITHUB_WORKSPACE"]).resolve() / name
    if (environment.get("GLIMMER_QUANT_CWD") != name or expected.is_symlink()
            or getattr(expected, "is_junction", lambda: False)()
            or expected.resolve(strict=True) != expected or root.resolve(strict=True) != expected
            or working_directory.resolve(strict=True) != expected):
        raise ValueError("reference must execute from the isolated checkout for this run attempt")
    return int(run), int(attempt)


def run(document):
    if os.name != "nt" or os.environ.get("GITHUB_SHA") != document["source"]["revision"]:
        raise ValueError("only the exact dispatched Windows CUDA reference source can execute")
    run_id, attempt = require_run_checkout(ROOT, os.environ, Path.cwd())
    require_dispatch_caller(os.environ, document["request"], document["source"]["revision"])
    if document["caller_route"] != route_identity(document["source"]["revision"], document["reference_files"]):
        raise ValueError("quantized reference caller identity changed after planning")
    if os.environ.get("GLIMMER_QUANT_PLAN_SHA256") != plan_sha256(document):
        raise ValueError("Windows CUDA reference plan differs from the hosted metadata plan")
    policy_id = document["request"]["policy"]
    selected_policy = policy_for(policy_id)
    if document["policy"] != selected_policy:
        raise ValueError("reference plan differs from its selected CUDA policy")
    root = Path(os.environ["RUNNER_TEMP"])
    work = root / f"glimmer-quant-work-{run_id}-{attempt}"
    out = root / f"glimmer-quant-reference-{run_id}-{attempt}"
    work.mkdir()
    out.mkdir()
    report = root / f"glimmer-quant-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
    coordinate = f"{document['source']['revision']}/{run_id}/{attempt}"
    model = document["model"]
    ref = document["request"]["bf16_reference"]
    bf16_root = work / "bf16-reference"
    try:
        write(work / "plan.json", document)
        write(work / "policy.json", selected_policy)
        policy = load_policy(work / "policy.json")
        # Authenticate the independently produced BF16 reference, including completed run,
        # exact archive digest, ancestry and unchanged producer closure, before model work.
        bf16_receipt = bf16_artifact.fetch(ref, bf16_root)
        snapshot = stage(model)
        env = offline_environment()
        for name in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE",
                     "PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(name, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        command = [sys.executable, "-I", str(ROOT / SCRIPT), str(work / "plan.json"), str(snapshot),
                   str(out), str(bf16_root)]
        supervision = guarded(command, BACKEND, policy, work, env, label="reference")
        device = json.loads((out / "device.json").read_bytes())
        verify_execution(device, supervision, model, policy_id)
        # Neither the source checkpoint nor the inherited reference may change during the proof.
        verify_source_bytes(snapshot, model, runner_hub_cache({}).resolve())
        if bf16_artifact.verify_directory(bf16_root, ref["source_sha"], ref["run_id"], ref["run_attempt"]) != bf16_receipt:
            raise ValueError("BF16 reference changed during the quantized reference proof")
        if plan(document["request"], document["source"]["revision"]) != document:
            raise ValueError("reference source or plan changed during execution")
        receipt = dict(source_sha=document["source"]["revision"], manifest_sha256=digest(out / "manifest.json"),
                       supervision=supervision, device=device, policy=selected_policy, run_id=run_id, run_attempt=attempt,
                       reference_files=document["reference_files"], request=document["request"], model=model,
                       caller_route=document["caller_route"],
                       bf16_receipt_sha256=bf16_receipt, reference_script_sha256=document["reference_script_sha256"])
        write(out / "receipt.json", receipt)
        from scripts.ci.glimmer_quant_reference_artifact import verify_directory
        verify_directory(out, receipt["source_sha"], run_id, attempt, bf16_root)
    except SupervisionError as error:
        try:
            write_unaccepted_record(report, kind=SELECTION, error=error, coordinate=coordinate)
        except OSError as failure:
            error.add_note(f"Could not retain supervision diagnostics: {type(failure).__name__}")
        raise
    except Exception as error:
        # A failed verifier or staged source also has a separate unaccepted record.
        # Keep arbitrary external exception text (which could contain a signed URL) out of artifacts.
        try:
            report.parent.mkdir(parents=True, exist_ok=True)
            write(report, dict(accepted=False, kind=SELECTION, coordinate=coordinate,
                               failure=type(error).__name__))
            report.with_suffix(".json.sha256").write_text(f"{digest(report)}  {report.name}\n", encoding="utf-8")
        except OSError as failure:
            error.add_note(f"Could not retain reference diagnostics: {type(failure).__name__}")
        raise
    finally:
        for path in work.glob("reference.*.log"):
            # The supervisor already bounds these logs. Only print their trailing diagnostics.
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])
    print(json.dumps(dict(device=device, guarded_host_peak_bytes=supervision["process"]["peak_host_bytes"],
                          host_free_at_launch=supervision["process"]["host_free_at_launch"]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    require_dispatch_caller(os.environ, request, args.expected_sha)
    document = plan(request, args.expected_sha)
    if args.plan:
        print(json.dumps(document, allow_nan=False))
    else:
        run(document)
