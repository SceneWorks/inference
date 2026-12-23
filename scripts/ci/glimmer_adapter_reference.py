"""Manual Glimmer independent exact PEFT serving oracle. Planning never imports tensors."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference_formats as fmt
from scripts.ci import glimmer_adapter_reference_artifact as artifact
from scripts.ci import glimmer_quant_reference as oracle, glimmer_quant_reference_artifact as quant_artifact
from scripts.ci import glimmer_reference_artifact as bf16_artifact
from scripts.ci.model_inference_proofs import RUNNERS, repository_identity
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = "glimmer-adapter-reference"
CALLER = oracle.CALLER_WORKFLOW
FIELD = "glimmer_qualification_request"
WORKFLOW = f".github/workflows/{SELECTION}.yml"
CHILD = "scripts/ci/glimmer_adapter_reference_model.py"
SCRIPT = "scripts/ci/glimmer_adapter_reference.py"
CLOSURE = [WORKFLOW, CHILD, SCRIPT, "scripts/ci/glimmer_adapter_reference_formats.py", "scripts/ci/glimmer_adapter_reference_artifact.py",
           "scripts/tests/test_glimmer_adapter_reference.py", oracle.DATA+"adapter_reference.md", *oracle.CLOSURE]
POLICY_IDS = {"glimmer-adapter-reference-gpu0-v1": oracle.POLICY_ID, "glimmer-adapter-reference-gpu1-v1": oracle.GPU1_POLICY_ID}
FIELDS = {"selection", "source_sha", "policy", "build", "mode", "adapter_origin", "adapter_digest", "download_missing",
          "bf16_reference", "base_reference", "adapted_bf16_reference"}


def validate_coordinate(coordinate):
    bf16_artifact.validate_request({"selection": bf16_artifact.PROOFS["candle-cuda"], "glimmer_reference": coordinate}, "candle-cuda")


def exact_request(request, sha):
    if (not isinstance(request, dict) or set(request) != FIELDS or request["selection"] != SELECTION
            or not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40}", sha) or request["source_sha"] != sha
            or request["download_missing"] is not True or not isinstance(request["policy"], str) or request["policy"] not in POLICY_IDS
            or not isinstance(request["build"], str) or request["build"] not in fmt.MODES
            or not isinstance(request["mode"], str) or request["mode"] not in fmt.MODES[request["build"]]):
        raise ValueError("exact Glimmer adapter reference source, build, mode and fixed CUDA policy required")
    origin = fmt.ORIGINS[request["build"]]
    if request["adapter_origin"] != origin or request["adapter_digest"] != fmt.FIXTURE_DIGESTS[origin]:
        raise ValueError("unqualified adapter origin or digest; distinct QAD checkpoints do not admit BF16-origin transfer")
    validate_coordinate(request["bf16_reference"])
    validate_coordinate(request["base_reference"])
    if request["build"] == "bf16" and request["base_reference"] != request["bf16_reference"]:
        raise ValueError("BF16 adapter reference requires its identical unadapted BF16 coordinate")
    if request["build"].endswith("_q8"):
        validate_coordinate(request["adapted_bf16_reference"])
    elif request["adapted_bf16_reference"] is not None:
        raise ValueError("only derived Q8 admits an independently adapted BF16 fidelity coordinate")
    return oracle.policy_for(POLICY_IDS[request["policy"]])


def caller_route(text):
    profile = oracle.mapping_block(text, "      profile:")
    options, = [line.strip() for line in profile if line.strip().startswith("options: [")]
    field = oracle.mapping_block(text, "      " + FIELD + ":")
    call = oracle.mapping_block(text, "  " + SELECTION + ":")
    selector = oracle.mapping_block(text, "  validate-selection:")
    queue = oracle.mapping_block(text, "concurrency:")
    dispatch = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'"
    group = ["        " + dispatch + " &&", "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    if (not {"on:", "  workflow_dispatch:"} <= set(text.splitlines())
            or options[10:-1].split(", ").count(SELECTION) != 1
            or not {"        type: choice", "        required: true", '        default: ""'} <= set(profile)
            or field != ["      " + FIELD + ":", "        description: 'Exact profile-specific Glimmer qualification request JSON.'",
                         "        type: string", "        required: false", "        default: '{}'"]
            or "          MODEL_PROFILE: ${{ inputs.profile }}" not in selector
            or "        run: python3.12 scripts/check_model_inference_policy.py --validate-selection" not in selector
            or call != ["  " + SELECTION + ":", "    needs: validate-selection", "    if: " + dispatch,
                        "    permissions:", "      contents: read", "      actions: read", "    uses: ./" + WORKFLOW,
                        "    with:", "      request: ${{ inputs." + FIELD + " }}"]
            or queue.count(group[0]) != 1 or queue[queue.index(group[0]):queue.index(group[0])+2] != group
            or "  cancel-in-progress: false" not in queue):
        raise ValueError("adapter oracle needs the explicit registered manual profile, exact carrier and un-canceled run queue")
    return dict(profile=SELECTION, input=field, call=call, selector=selector, queue=group)


def closure(request):
    manifest = json.loads((ROOT / fmt.MODEL_FILES).read_bytes())
    files, _ = fmt.bf16.closure()
    files.update({name: digest(ROOT / name) for name in CLOSURE})
    model = fmt.model_for(request["build"], manifest)
    adapter = fmt.binding(request["build"], request["adapter_origin"], request["adapter_digest"], manifest)
    files.update({oracle.DATA + "peft/" + adapter["origin"] + "/" + name: sha for name, sha in adapter["sha256"].items()})
    selected, = [row for row in manifest["builds"] if row["build"] == request["build"]]
    files[fmt.MODEL_FILES+"#"+request["build"]] = hashlib.sha256(canonical(selected)).hexdigest() if request["build"] != "bf16" else files[fmt.MODEL_FILES+"#bf16"]
    files[CALLER+"#"+SELECTION] = hashlib.sha256(canonical(caller_route((ROOT/CALLER).read_text(encoding="utf-8")))).hexdigest()
    return files, model, adapter


def verify_ancestor(source, native_sha):
    if not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source) or not isinstance(native_sha, str) or not re.fullmatch("[0-9a-f]{40}", native_sha):
        raise ValueError("reference ancestry requires exact commit revisions")
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native_sha], cwd=ROOT, check=True)


def verify_references_ancestry(request, source):
    bref = request["bf16_reference"]["source_sha"]
    bf16_artifact.verify_ancestry(bref, source)
    if request["build"] != "bf16":
        ancestor = request["base_reference"]["source_sha"]
        verify_ancestor(ancestor, source)
        subprocess.run(["git", "diff", "--exit-code", "--quiet", ancestor, source, "--", *oracle.CLOSURE], cwd=ROOT, check=True)
        prior = json.loads(subprocess.check_output(["git", "show", f"{ancestor}:{fmt.MODEL_FILES}"], cwd=ROOT))
        manifest = json.loads((ROOT / fmt.MODEL_FILES).read_bytes())
        if fmt.model_for(request["build"], prior) != fmt.model_for(request["build"], manifest):
            raise ValueError("unadapted quantized reference checkpoint changed")
        prior_caller = subprocess.check_output(["git", "show", f"{ancestor}:{CALLER}"], cwd=ROOT, text=True, encoding="utf-8")
        if oracle.caller_route_fragment(prior_caller) != oracle.caller_route_fragment((ROOT/CALLER).read_text(encoding="utf-8")):
            raise ValueError("unadapted quantized reference caller closure changed")
    if request["adapted_bf16_reference"] is not None:
        ancestor = request["adapted_bf16_reference"]["source_sha"]
        verify_ancestor(ancestor, source)
        files = [*CLOSURE, *(oracle.DATA+"peft/bf16/"+name for name in fmt.FILES)]
        subprocess.run(["git", "diff", "--exit-code", "--quiet", ancestor, source, "--", *files], cwd=ROOT, check=True)
        prior_caller = subprocess.check_output(["git", "show", f"{ancestor}:{CALLER}"], cwd=ROOT, text=True, encoding="utf-8")
        if caller_route(prior_caller) != caller_route((ROOT/CALLER).read_text(encoding="utf-8")):
            raise ValueError("adapted BF16 reference caller changed")


def plan(request, sha):
    policy = exact_request(request, sha)
    source = repository_identity(sha)
    files, model, adapter = closure(request)
    verify_references_ancestry(request, sha)
    oracle.validate_inputs()
    return dict(source=source, request=request, policy=policy, reference_files=files, model=model, adapter=adapter, runner=RUNNERS["candle-cuda"])


def require_caller(env, request, sha):
    ref = env.get("GITHUB_REF", "")
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference" or env.get("GITHUB_SHA") != sha or env.get("GITHUB_WORKFLOW_SHA") != sha
            or not ref.startswith(("refs/heads/", "refs/tags/")) or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/{CALLER}@{ref}"):
        raise ValueError("adapter oracle requires the exact registered manual caller")
    inputs = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["inputs"]
    if inputs.get("profile") != SELECTION or canonical(json.loads(inputs[FIELD])) != canonical(request):
        raise ValueError("adapter oracle caller profile or exact request differs")


def checkout(environment, root, cwd):
    run, attempt = environment.get("GITHUB_RUN_ID", ""), environment.get("GITHUB_RUN_ATTEMPT", "")
    if (environment.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted"
            or not re.fullmatch("[1-9][0-9]*", run) or not re.fullmatch("[1-9][0-9]*", attempt)):
        raise ValueError("adapter oracle needs an explicit owned self-hosted run-attempt")
    name = f"glimmer-adapter-src-{run}-{attempt}"
    expected = Path(environment["GITHUB_WORKSPACE"]).resolve(strict=True) / name
    if (environment.get("GLIMMER_ADAPTER_CWD") != name or expected.is_symlink() or getattr(expected,"is_junction",lambda:False)()
            or expected.resolve(strict=True) != expected or root.resolve(strict=True) != expected or cwd.resolve(strict=True) != expected):
        raise ValueError("adapter oracle must execute from isolated exact checkout")
    return int(run), int(attempt)


def verify_execution(device, supervision, model, adapter, policy_id):
    oracle.verify_execution(device, supervision, model, POLICY_IDS[policy_id])
    real = device["real"]
    if (device["operator_witnesses"] != sorted(adapter["targets"]) or type(real.get("adapter_tensor_count")) is not int
            or real["adapter_tensor_count"] != adapter["tensor_count"] or type(real.get("adapter_live_tensor_bytes")) is not int
            or real["adapter_live_tensor_bytes"] != adapter["live_tensor_bytes"]
            or real["allocated_after_load_bytes"] < real["live_tensor_bytes"] + real["adapter_live_tensor_bytes"]):
        raise ValueError("adapter oracle did not observe actual complete resident factors and all eight target witnesses")
    cap = device.get("compute_capability")
    if (not isinstance(cap,list) or len(cap)!=2 or any(type(n) is not int or n < 0 for n in cap)
            or model["build"]=="nvfp4" and cap < [12,0]):
        raise ValueError("wrong CUDA capability for adapter oracle")


def execute(document):
    source, request = document["source"]["revision"], document["request"]
    if os.name != "nt":
        raise ValueError("only Windows CUDA may execute adapter reference")
    require_caller(os.environ, request, source)
    run, attempt = checkout(os.environ, ROOT, Path.cwd())
    if os.environ.get("GLIMMER_ADAPTER_PLAN_SHA256") != oracle.plan_sha256(document):
        raise ValueError("Windows adapter oracle plan differs from hosted metadata plan")
    root = Path(os.environ["RUNNER_TEMP"])
    work, out = root/f"glimmer-adapter-work-{run}-{attempt}", root/f"glimmer-adapter-reference-{run}-{attempt}"
    work.mkdir()
    out.mkdir()
    failure = root/f"glimmer-adapter-diagnostic-{run}-{attempt}"/"unaccepted.json"
    bf16_root = work/"bf16-reference"
    base_root = bf16_root if request["build"] == "bf16" else work/"quant-reference"
    adapted = work/"adapted-bf16-reference" if request["adapted_bf16_reference"] is not None else None
    try:
        bf16_artifact.fetch(request["bf16_reference"], bf16_root)
        if base_root != bf16_root:
            quant_artifact.fetch(request["base_reference"], base_root, bf16_root, request["build"], request["mode"], source)
        if adapted is not None:
            artifact.fetch(request["adapted_bf16_reference"], adapted, bf16_root, bf16_root, None, source,
                           ("bf16", "native-bf16kv", "bf16", request["adapter_digest"]))
        refs = artifact.reference_bindings(request, base_root, bf16_root, adapted)
        snapshot = oracle.stage(document["model"])
        plan_path = work/"plan.json"
        plan_path.write_bytes(canonical(document))
        write(work/"policy.json", document["policy"])
        env = offline_environment()
        for name in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE", "PYTORCH_NO_CUDA_MEMORY_CACHING",
                     "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(name,None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        command = [sys.executable, "-I", str(ROOT/CHILD), str(plan_path), str(snapshot), str(out), str(base_root), str(bf16_root), str(adapted) if adapted is not None else "none"]
        supervision = guarded(command,"candle-cuda",load_policy(work/"policy.json"),work,env,label="reference")
        device = quant_artifact.read_json(out/"device.json")
        verify_execution(device, supervision, document["model"], document["adapter"], request["policy"])
        oracle.verify_source_bytes(snapshot, document["model"], runner_hub_cache({}).resolve())
        if (artifact.reference_bindings(request, base_root,bf16_root,adapted)!=refs or plan(request,source)!=document):
            raise ValueError("adapter reference source or independent input artifacts changed during execution")
        receipt = dict(source_sha=source, run_id=run, run_attempt=attempt, request=request, policy=document["policy"],
                       model=document["model"], adapter=document["adapter"], reference_files=document["reference_files"],
                       manifest_sha256=digest(out/"manifest.json"), device=device, supervision=supervision, **refs)
        write(out/"receipt.json",receipt)
        artifact.verify_directory(out,source,run,attempt,base_root,bf16_root,adapted)
    except Exception as error:
        (out/"receipt.json").unlink(missing_ok=True)
        failure.parent.mkdir(parents=True,exist_ok=True)
        if isinstance(error,SupervisionError):
            write_unaccepted_record(failure,kind=SELECTION,coordinate=f"{source}/{run}/{attempt}",error=error)
        else:
            write(failure,dict(accepted=False,kind=SELECTION,coordinate=f"{source}/{run}/{attempt}",failure=type(error).__name__))
        raise
    finally:
        for path in work.glob("reference.*.log"):
            print(path.read_text(encoding="utf-8",errors="replace")[-8000:])
    print(json.dumps(dict(source_sha=source, run_id=run, run_attempt=attempt, device=device, adapter=document["adapter"]["adapter_digest"])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha",required=True)
    parser.add_argument("--request-env",required=True,choices=["MODEL_PROOF_REQUEST"])
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan",action="store_true")
    phase.add_argument("--execute",action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    require_caller(os.environ,request,args.expected_sha)
    document = plan(request,args.expected_sha)
    if args.plan:
        print(json.dumps(document,allow_nan=False))
    else:
        execute(document)
