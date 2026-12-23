"""Manual, nonqualifying diagnosis of the pinned MLX g32 Q8 fidelity gap."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference as adapter
from scripts.ci import glimmer_adapter_reference_artifact as adapted_artifact
from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_quant_reference as oracle
from scripts.ci import glimmer_quant_reference_artifact as quant_artifact
from scripts.ci import glimmer_reference_artifact as bf16_artifact
from scripts.ci.model_inference_proofs import linked
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS, shared_owned_completion
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, validate_admission, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = "glimmer-mlx-q8-retention"
SCHEMA = "glimmer-mlx-q8-retention-diagnostic-v1"
SCRIPT = "scripts/ci/glimmer_mlx_q8_retention.py"
CHILD = "scripts/ci/glimmer_mlx_q8_retention_model.py"
WORKFLOW = f".github/workflows/{SELECTION}.yml"
TEST = "scripts/tests/test_glimmer_mlx_q8_retention.py"
POLICIES = {f"{SELECTION}-gpu{i}-v1": f"glimmer-adapter-reference-gpu{i}-v1" for i in range(2)}
CASES = ("long", "schema")
STATES = ("unadapted", "adapted")
PRECISIONS = ("primary", "shadow")
ARMS = ("residual-writers", "attention-down", "gate-up-only")
Q8_IDENTITY = ("SceneWorks/muse-glimmer-1.5-30b-mlx-q8-v2", "e3bad25f4329cdedd02ab6c79bff30987279315f", 33_564_436_480)
MAX_BYTES = 192 * 1024**2
MAX_REPORT_BYTES = 16 * 1024**2
# The pinned CUBLAS_WORKSPACE_CONFIG permits persistent CUDA allocator workspaces.
# This residual bound is independent of the unchanged external GPU/host caps.
RELEASE_WORKSPACE_BYTES = 64 * 1024**2


def ordinary_request(request):
    if (not isinstance(request, dict) or set(request) != adapter.FIELDS | {"retention_arm"}
            or request.get("selection") != SELECTION or request.get("build") != "mlx_q8"
            or request.get("mode") != "native-bf16kv" or request.get("retention_arm") not in ARMS
            or not isinstance(request.get("policy"), str) or request["policy"] not in POLICIES):
        raise ValueError("diagnostic requires pinned g32 MLX Q8, a declared retention arm and selected CUDA card")
    return {**{key: request[key] for key in adapter.FIELDS}, "selection": adapter.SELECTION,
            "policy": POLICIES[request["policy"]]}


def caller_route(text):
    return dict(profile=SELECTION, input=oracle.mapping_block(text, "      " + adapter.FIELD + ":"),
                call=oracle.mapping_block(text, "  " + SELECTION + ":"),
                queue=_queue_route(text))


def _queue_route(text):
    block = oracle.mapping_block(text, "concurrency:")
    dispatch = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'"
    group = ["        " + dispatch + " &&", "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    options, = [line.strip() for line in oracle.mapping_block(text, "      profile:") if line.strip().startswith("options: [")]
    call = oracle.mapping_block(text, "  " + SELECTION + ":")
    if (block.count(group[0]) != 1 or block[block.index(group[0]):block.index(group[0])+2] != group
            or "  cancel-in-progress: false" not in block or options[10:-1].split(", ").count(SELECTION) != 1
            or call != ["  " + SELECTION + ":", "    needs: validate-selection", "    if: " + dispatch,
                        "    permissions:", "      contents: read", "      actions: read", "    uses: ./" + WORKFLOW,
                        "    with:", "      request: ${{ inputs." + adapter.FIELD + " }}"]):
        raise ValueError("diagnostic must use its distinct explicit manual profile and uncanceled run queue")
    return group


def require_caller(env, request, source):
    ref = env.get("GITHUB_REF", "")
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference" or env.get("GITHUB_SHA") != source
            or env.get("GITHUB_WORKFLOW_SHA") != source or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/{adapter.CALLER}@{ref}"):
        raise ValueError("diagnostic requires exact registered manual caller")
    inputs = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["inputs"]
    if inputs.get("profile") != SELECTION or canonical(json.loads(inputs[adapter.FIELD])) != canonical(request):
        raise ValueError("diagnostic caller profile or request differs")


def retained(arm, key):
    """Select whole projection families, uniformly across all 52 decoder layers."""
    if arm not in ARMS:
        raise ValueError("unknown retention arm")
    if arm == "gate-up-only":
        return key.endswith(".weight") and not (key.startswith(fmt.LANGUAGE) and
                   key.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")))
    if not key.startswith(fmt.LANGUAGE):
        return False
    if arm == "residual-writers":
        return key.endswith((".self_attn.o_proj.weight", ".mlp.down_proj.weight"))
    return key.endswith(".mlp.down_proj.weight") or (".self_attn." in key and key.endswith("_proj.weight"))


def retained_tensors(arm):
    dense = fmt.quant.expand("bf16")
    packed = fmt.quant.expected_headers("mlx_q8")
    return {key: shape for key, (_, shape) in dense.items()
            if len(shape) == 2 and packed[key][0] == "U32" and retained(arm, key)}


def payload_bytes(arm):
    return Q8_IDENTITY[2] + sum(math.prod(shape) * 7 // 8 for shape in retained_tensors(arm).values())


def cases():
    selected = {case["name"]: case for case in quant_artifact.cases() if case["name"] in CASES}
    if set(selected) != set(CASES) or any(case["media"] for case in selected.values()):
        raise ValueError("retention diagnostic must use only the fixed long and schema text cases")
    return selected


def plan(request, source):
    base = adapter.plan(ordinary_request(request), source)
    model = base["model"]
    if (model["repo"], model["revision"], model["live_tensor_bytes"]) != Q8_IDENTITY:
        raise ValueError("diagnostic is bound to the immutable selected MLX g32 v2 package")
    bf16 = fmt.model_for("bf16", json.loads((ROOT/fmt.MODEL_FILES).read_bytes()))
    paths = {name: digest(ROOT/name) for name in (SCRIPT, CHILD, WORKFLOW, TEST)}
    paths[adapter.CALLER+"#"+SELECTION] = hashlib.sha256(canonical(caller_route((ROOT/adapter.CALLER).read_text(encoding="utf-8")))).hexdigest()
    retained_shapes = retained_tensors(request["retention_arm"])
    return dict(schema=SCHEMA, accepted=False, source=base["source"], request=request, policy=base["policy"],
                reference_files={**base["reference_files"], **paths}, model=model, bf16_model=bf16,
                adapter=base["adapter"], runner=base["runner"], retained_tensors=retained_shapes,
                candidate_payload_bytes=payload_bytes(request["retention_arm"]), cases=list(cases()))


def row_file(root, build, state, tag, case, matrix):
    return root/f"{build}.{state}.{tag}.{case}.{matrix}.f32le"


def matrix_inventory(root):
    return {row_file(root, build, state, tag, name, matrix): 4*math.prod(shape)
            for build in ("bf16", "q8", "retained") for state in STATES for tag in PRECISIONS
            for name, case in cases().items() for matrix, shape in quant_artifact.matrix_shapes(case).items()}


def verify_rows(root):
    expected = matrix_inventory(root)
    device = root/"device.json"
    if (linked(root) or set(root.iterdir()) != set(expected) | {device}
            or linked(device) or not device.is_file() or device.stat().st_nlink != 1
            or not 0 < device.stat().st_size <= 128*1024 or sum(expected.values()) > MAX_BYTES):
        raise ValueError("wrong bounded diagnostic matrix inventory")
    for path, size in expected.items():
        if linked(path) or not path.is_file() or path.stat().st_nlink != 1 or path.stat().st_size != size:
            raise ValueError("unsafe, incomplete or linked diagnostic row")
    return {path.name: digest(path) for path in sorted(expected)}


def baseline_replay(root, bf16_root, q8_root, adapted_root):
    """Require byte-identical replay of all previously published baseline rows."""
    matches = {}
    for name, case in cases().items():
        for matrix in quant_artifact.matrix_shapes(case):
            for tag in PRECISIONS:
                for build, state, published in (("q8", "unadapted", q8_root/f"{name}.{matrix}.{tag}.f32le"),
                                                 ("bf16", "adapted", adapted_root/f"{name}.{matrix}.{tag}.f32le")):
                    path = row_file(root, build, state, tag, name, matrix)
                    matches[path.name] = digest(path) == digest(published)
                if matrix == "logits":
                    path = row_file(root, "bf16", "unadapted", tag, name, matrix)
                    precision = "bf16" if tag == "primary" else "fp32"
                    matches[path.name] = digest(path) == digest(bf16_root/f"{name}.logits.{precision}.f32le")
    if not all(matches.values()):
        raise ValueError("diagnostic did not replay sealed baseline rows: " + str([k for k,v in matches.items() if not v]))
    return matches


def comparisons(root):
    report = {}
    for name, case in cases().items():
        report[name] = {}
        for matrix, shape in quant_artifact.matrix_shapes(case).items():
            record = {}
            for state in STATES:
                for build in ("bf16", "q8", "retained"):
                    def path(tag):
                        return row_file(root, build, state, tag, name, matrix)
                    primary, shadow = path("primary"), path("shadow")
                    forced = case["forced_ids"] if matrix == "logits" else None
                    _, _, _, rounding = quant_artifact.analyze_matrix(primary, shadow, shape, shadow, forced)
                    values = {"primary_vs_shadow": rounding}
                    if build != "bf16":
                        for tag in PRECISIONS:
                            base = row_file(root, "bf16", state, tag, name, matrix)
                            _, _, _, cross = quant_artifact.analyze_matrix(path(tag), path(tag), shape, base, forced)
                            values[tag+"_vs_same_precision_bf16"] = cross
                    record[f"{build}.{state}"] = values
            report[name][matrix] = record
    return report


def verify_execution(document, device, supervision):
    policy = document["policy"]
    uuid = policy["cudaDeviceUuid"]
    claim, process = supervision["device_claim"], supervision["process"]
    owned = process["owned_completion"]
    if (claim["device_uuid"] != uuid or type(claim["physical_index"]) is not int
            or claim["physical_index"] != REGISTERED_CUDA_CARDS[uuid]
            or claim["lease_released"] is not True or claim["post_execution_verified"] is not True
            or not shared_owned_completion(claim) or claim["owned_execution_completion"] != owned
            or owned["scope"] != "supervisor-owned-windows-job" or owned["root_pid"] != process["pid"]
            or owned["root_returncode"] != 0 or process["returncode"] != 0):
        raise ValueError("diagnostic lacks the completed owned Windows Job and selected CUDA lease")
    admission = validate_admission(process["admission"], policy_sha256=oracle.plan_sha256(policy))
    for key in ("backend", "cudaDeviceUuid", "childGpuCapBytes", "gpuFreeReserveBytes", "childFootprintCapBytes", "hostFreeReserveBytes", "deadlineSeconds"):
        if admission[key] != policy[key]:
            raise ValueError("diagnostic guard admission differs from exact plan")
    if (type(process["peak_host_bytes"]) is not int or not 0 < process["peak_host_bytes"] <= policy["childFootprintCapBytes"]
            or process["host_free_at_launch"] != admission["hostAvailableBytes"]
            or process["gpu_free_at_launch"] != admission["gpuAvailableBytes"]):
        raise ValueError("diagnostic lacks bounded host admission")
    host_samples = [s for s in process["samples"] if s.get("phase") == "process-sample"]
    if (not host_samples or any(type(s.get("peak_bytes")) is not int
                                or not 0 <= s["peak_bytes"] <= process["peak_host_bytes"] for s in host_samples)):
        raise ValueError("diagnostic lacks actual process memory samples")
    gpu_peak = process["peak_gpu_bytes"]
    global_samples = [s for s in process["samples"] if s.get("phase") == "cuda-global-used-upper-bound-sample"]
    if ((gpu_peak is None and not global_samples) or (gpu_peak is not None and (type(gpu_peak) is not int or not 0 < gpu_peak <= policy["childGpuCapBytes"]))
            or any(s["cudaDeviceUuid"] != uuid or type(s["gpuFreeBytes"]) is not int
                   or s["gpuFreeBytes"] < policy["gpuFreeReserveBytes"]
                   or type(s["childGlobalUsedGrowthBytes"]) is not int
                   or not 0 <= s["childGlobalUsedGrowthBytes"] <= policy["childGpuCapBytes"]
                   or type(s["globalUsedUpperBoundBytes"]) is not int or s["globalUsedUpperBoundBytes"] < 0
                   for s in global_samples)):
        raise ValueError("diagnostic lacks bounded selected-device measurements")
    if ((device["uuid"], device["ordinal"], device["visible"], device["torch"], device["allocator"]) != (uuid, 0, 1, "2.11.0+cu130", "native")
            or device["tf32"] is not False or device["deterministic_algorithms"] is not True
            or device["bf16_reduced_precision_reduction"] is not False
            or not isinstance(device["cuda"], str) or not device["cuda"]
            or not isinstance(device["name"], str) or not device["name"]
            or not isinstance(device["compute_capability"], list) or len(device["compute_capability"]) != 2
            or any(type(n) is not int or n < 0 for n in device["compute_capability"])
            or any(type(device[key]) is not int for key in ("ordinal", "visible", "peak_allocated_bytes", "peak_reserved_bytes", "total_bytes", "adapter_tensor_count", "adapter_live_bytes", "idle_allocated"))):
        raise ValueError("diagnostic used the wrong CUDA device or Torch")
    if (not 0 < device["peak_allocated_bytes"] <= device["peak_reserved_bytes"] <= min(device["total_bytes"], policy["childGpuCapBytes"])
            or device["adapter_tensor_count"] != document["adapter"]["tensor_count"]
            or device["adapter_live_bytes"] != document["adapter"]["live_tensor_bytes"]
            or device["passes"] != {"bf16": 8, "q8": 8, "retained": 8}
            or set(device["stages"]) != {"bf16", "q8"}):
        raise ValueError("diagnostic allocator, factor or execution count differs")
    for name, model in (("bf16", document["bf16_model"]), ("q8", document["model"])):
        stage = device["stages"][name]
        if (set(stage) != {"tensor_count", "live_bytes", "allocated", "peak_allocated_bytes", "peak_reserved_bytes", "after_release"}
                or any(type(v) is not int for v in stage.values())
                or (stage["tensor_count"], stage["live_bytes"]) != (model["tensor_count"], model["live_tensor_bytes"])
                or not stage["live_bytes"] + device["adapter_live_bytes"] <= stage["allocated"] <= stage["peak_allocated_bytes"]
                <= stage["peak_reserved_bytes"] <= device["peak_reserved_bytes"]
                or not 0 <= stage["after_release"] <= device["idle_allocated"] + RELEASE_WORKSPACE_BYTES):
            raise ValueError("diagnostic did not load and serially release exactly one full checkpoint")
    retained_peak = device["retained_peak"]
    if (set(retained_peak) != {"peak_allocated_bytes", "peak_reserved_bytes"}
            or any(type(v) is not int for v in retained_peak.values())
            or not device["stages"]["q8"]["allocated"] <= retained_peak["peak_allocated_bytes"] <= retained_peak["peak_reserved_bytes"] <= device["peak_reserved_bytes"]
            or any(device[key] != max(stage[key] for stage in (*device["stages"].values(), retained_peak))
                   for key in ("peak_allocated_bytes", "peak_reserved_bytes"))):
        raise ValueError("diagnostic phase peak measurements are inconsistent")
    text_retained = sorted(key for key in document["retained_tensors"] if key.startswith(fmt.LANGUAGE) or key in ("lm_head.weight", "model.language_model.embed_tokens.weight"))
    if device["retained_text_tensors"] != text_retained:
        raise ValueError("diagnostic did not observe the whole predeclared decoder family")


def diagnostic_record(document, run, attempt, rows, bf16_root, q8_root, adapted_root, supervision):
    """Generate the same nonqualifying record during production and offline replay."""
    hashes = verify_rows(rows)
    device = quant_artifact.read_json(rows/"device.json")
    verify_execution(document, device, supervision)
    references = adapted_artifact.reference_bindings(ordinary_request(document["request"]), q8_root, bf16_root, adapted_root)
    return dict(schema=SCHEMA, accepted=False, run_id=run, run_attempt=attempt, plan=document,
                references=references, device=device, supervision=supervision, row_sha256=hashes,
                baseline_replay=baseline_replay(rows, bf16_root, q8_root, adapted_root), comparisons=comparisons(rows))


def verify_directory(root, request, source, run, attempt, bf16_root, q8_root, adapted_root):
    """Replay a downloaded diagnostic against the exact dispatch and authenticated references.

    The raw rows are never a qualifying reference. The caller supplies the producing
    source checkout, dispatch request, run/attempt and independently verified roots.
    """
    if (type(run) is not int or type(attempt) is not int or min(run, attempt) < 1
            or linked(root) or not root.is_dir()):
        raise ValueError("invalid diagnostic artifact coordinate or directory")
    rows, path = root/"rows", root/"diagnostic.json"
    if (set(root.iterdir()) != {rows, path} or linked(rows) or not rows.is_dir() or linked(path)
            or not path.is_file() or path.stat().st_nlink != 1 or not 0 < path.stat().st_size <= MAX_REPORT_BYTES):
        raise ValueError("unexpected diagnostic artifact inventory")
    receipt = quant_artifact.read_json(path)
    if not isinstance(receipt, dict) or "supervision" not in receipt:
        raise ValueError("diagnostic receipt lacks guard evidence")
    document = plan(request, source)
    recorded = diagnostic_record(document, run, attempt, rows, bf16_root, q8_root, adapted_root, receipt["supervision"])
    # Preserve all exact metadata (including types and the accepted=false flag).
    # Recomputed float metrics use only the established cross-host libm allowance.
    observed = dict(receipt)
    observed_metrics = observed.pop("comparisons", None)
    replayed_metrics = recorded.pop("comparisons")
    if (canonical(observed) != canonical(recorded)
            or not quant_artifact.equivalent(observed_metrics, replayed_metrics)):
        raise ValueError("diagnostic receipt differs from complete raw replay")
    return digest(path)


def execute(document):
    request, source = document["request"], document["source"]["revision"]
    require_caller(os.environ, request, source)
    if os.name != "nt" or os.environ.get("GLIMMER_Q8_RETENTION_PLAN_SHA256") != oracle.plan_sha256(document):
        raise ValueError("diagnostic requires Windows and exact hosted metadata plan")
    run, attempt = adapter.checkout(os.environ, ROOT, Path.cwd())
    temp = Path(os.environ["RUNNER_TEMP"])
    stem = f"{SELECTION}-{run}-{attempt}"
    work, out = temp/(stem+"-work"), temp/stem
    work.mkdir()
    out.mkdir()
    bf16_root, q8_root, adapted_root = (work/name for name in ("bf16-reference", "q8-reference", "adapted-reference"))
    raw = work/"rows"
    raw.mkdir()
    try:
        converted = ordinary_request(request)
        bf16_artifact.fetch(request["bf16_reference"], bf16_root)
        quant_artifact.fetch(request["base_reference"], q8_root, bf16_root, "mlx_q8", request["mode"], source)
        adapted_artifact.fetch(request["adapted_bf16_reference"], adapted_root, bf16_root, bf16_root, None, source,
                              ("bf16", "native-bf16kv", "bf16", request["adapter_digest"]))
        refs = adapted_artifact.reference_bindings(converted, q8_root, bf16_root, adapted_root)
        bf16_snapshot, q8_snapshot = oracle.stage(document["bf16_model"]), oracle.stage(document["model"])
        plan_path = work/"plan.json"
        plan_path.write_bytes(canonical(document))
        write(work/"policy.json", document["policy"])
        env = offline_environment()
        for key in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE", "PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(key, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        command = [sys.executable, "-I", str(ROOT/CHILD), str(plan_path), str(bf16_snapshot), str(q8_snapshot), str(raw)]
        supervision = guarded(command, "candle-cuda", load_policy(work/"policy.json"), work, env, label="diagnostic")
        record = diagnostic_record(document, run, attempt, raw, bf16_root, q8_root, adapted_root, supervision)
        hub = runner_hub_cache({}).resolve()
        oracle.verify_source_bytes(bf16_snapshot, document["bf16_model"], hub)
        oracle.verify_source_bytes(q8_snapshot, document["model"], hub)
        if (record["references"] != refs or plan(request, source) != document):
            raise ValueError("diagnostic source or authenticated references changed during execution")
        raw.rename(out/"rows")
        write(out/"diagnostic.json", record)
        verify_directory(out, request, source, run, attempt, bf16_root, q8_root, adapted_root)
    except Exception as error:
        failure = out/"unaccepted.json"
        if isinstance(error, SupervisionError):
            write_unaccepted_record(failure, kind=SELECTION, coordinate=f"{source}/{run}/{attempt}", error=error)
        else:
            write(failure, dict(accepted=False, kind=SELECTION, coordinate=f"{source}/{run}/{attempt}", failure=type(error).__name__))
        raise
    finally:
        for path in work.glob("diagnostic.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])
    print(json.dumps(dict(schema=SCHEMA, accepted=False, source_sha=source, run_id=run, run_attempt=attempt, retention_arm=request["retention_arm"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    require_caller(os.environ, request, args.expected_sha)
    document = plan(request, args.expected_sha)
    if args.plan:
        print(json.dumps(document, allow_nan=False))
    else:
        execute(document)
