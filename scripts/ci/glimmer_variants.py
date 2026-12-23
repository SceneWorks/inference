"""Plan and supervise accumulation-order variants of one sealed Glimmer reference (SW-7687)."""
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

from scripts.ci import glimmer_adapter_reference as adapter, glimmer_adapter_reference_artifact as adapter_artifact
from scripts.ci import glimmer_adapter_reference_formats as adapter_formats, glimmer_quant_history as quant_history
from scripts.ci import glimmer_quant_native as guard, glimmer_quant_reference as quant
from scripts.ci import glimmer_quant_reference_artifact as quant_artifact, glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_reference as bf16, glimmer_reference_artifact as bf16_artifact
from scripts.ci import glimmer_reference_history as history, glimmer_training_artifact as training_artifact
from scripts.ci import glimmer_training_reference as training, glimmer_variants_artifact as artifact
from scripts.ci.model_inference_proofs import RUNNERS, owned_output, repository_identity
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = "glimmer-reference-variants"
CALLER = quant.CALLER_WORKFLOW
FIELD = "glimmer_qualification_request"
WORKFLOW = f".github/workflows/{SELECTION}.yml"
CHILD = "scripts/ci/glimmer_variants_model.py"
# Everything that can change a variant's bytes. Limits are recomputed by each
# consumer, so the stdlib verifier is not part of this seal.
CLOSURE = (WORKFLOW, CHILD, "scripts/ci/glimmer_variants.py", "scripts/ci/glimmer_nvfp4_schedule.py",
           "scripts/ci/glimmer_reference_model.py", "scripts/ci/glimmer_quant_reference_model.py",
           "scripts/ci/glimmer_adapter_reference_model.py", "scripts/ci/glimmer_training_model.py")
FIELDS = {"selection", "source_sha", "gpu", "download_missing", "kind", "build", "mode", "references"}
KINDS = ("bf16", "quant", "adapter", "training")


def reference_names(kind, build):
    """Every sealed reference one run needs. The one named like the kind supplies V0 and S."""
    if kind == "adapter":
        base = ("bf16",) if build == "bf16" else ("bf16", "quant")
        return (*base, *(("adapted_bf16",) if build.endswith("_q8") else ()), "adapter")
    return {"bf16": ("bf16",), "quant": ("bf16", "quant"), "training": ("training",)}[kind]


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) != FIELDS or request["selection"] != SELECTION
            or not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source) or request["source_sha"] != source
            or type(request["gpu"]) is not int or request["gpu"] not in (0, 1) or request["download_missing"] is not True
            or not isinstance(request["kind"], str) or request["kind"] not in KINDS):
        raise ValueError("reference variants require an exact source, GPU and reference kind")
    modes = {"bf16": ("native-bf16kv",)}
    if request["kind"] in ("quant", "adapter"):
        modes = formats.MODES | (modes if request["kind"] == "adapter" else {})
    if (not isinstance(request["build"], str) or request["build"] not in modes
            or not isinstance(request["mode"], str) or request["mode"] not in modes[request["build"]]):
        raise ValueError("reference variants require one registered build and mode")
    names = reference_names(request["kind"], request["build"])
    if not isinstance(request["references"], dict) or set(request["references"]) != set(names):
        raise ValueError(f"reference variants of this kind bind exactly {', '.join(names)}")
    for name, coordinate in request["references"].items():
        if name == "training":
            if not isinstance(coordinate, dict) or type(coordinate.get("gpu")) is not int or coordinate["gpu"] not in (0, 1):
                raise ValueError("training variants require the reference GPU")
            coordinate = {key: value for key, value in coordinate.items() if key != "gpu"}
        artifact.validate_coordinate(coordinate)
    uuid, = [card for card, index in REGISTERED_CUDA_CARDS.items() if index == request["gpu"]]
    return dict(bf16.POLICY, cudaDeviceUuid=uuid, deadlineSeconds=14400)


def adapter_request(request):
    """The fields the sealed adapter controller reads from its own request."""
    refs, origin = request["references"], adapter_formats.ORIGINS[request["build"]]
    return dict(build=request["build"], mode=request["mode"], adapter_origin=origin,
                adapter_digest=adapter_formats.FIXTURE_DIGESTS[origin], bf16_reference=refs["bf16"],
                base_reference=refs.get("quant", refs["bf16"]), adapted_bf16_reference=refs.get("adapted_bf16"))


def caller_route(text):
    dispatch = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'"
    profile = quant.mapping_block(text, "      profile:")
    options, = [line.strip() for line in profile if line.strip().startswith("options: [")]
    call = quant.mapping_block(text, f"  {SELECTION}:")
    queue = quant.mapping_block(text, "concurrency:")
    group = [f"        {dispatch} &&", "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    if (options[10:-1].split(", ").count(SELECTION) != 1 or queue.count(group[0]) != 1
            or queue[queue.index(group[0]):][:2] != group or "  cancel-in-progress: false" not in queue
            or call != [f"  {SELECTION}:", "    needs: validate-selection", f"    if: {dispatch}", "    permissions:",
                        "      contents: read", "      actions: read", f"    uses: ./{WORKFLOW}", "    with:",
                        f"      request: ${{{{ inputs.{FIELD} }}}}"]):
        raise ValueError("reference variants require the registered queued manual caller")
    return dict(call=call, queue=group, field=quant.mapping_block(text, f"      {FIELD}:"))


def closure():
    files = {name: digest(ROOT / name) for name in CLOSURE}
    route = caller_route((ROOT / CALLER).read_text(encoding="utf-8"))
    files[f"{CALLER}#{SELECTION}"] = quant.plan_sha256(route)
    return files


def verify_ancestry(source, native):
    """A consumer accepts a producer commit whose equations and route it still contains."""
    if not all(isinstance(sha, str) and re.fullmatch("[0-9a-f]{40}", sha) for sha in (source, native)):
        raise ValueError("reference variants require exact source revisions")
    subprocess.run(["git", "merge-base", "--is-ancestor", source, native], cwd=ROOT, check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", source, native, "--", *CLOSURE], cwd=ROOT, check=True)


def verify_references_ancestry(request, source):
    refs, kind = request["references"], request["kind"]
    if kind == "training":
        files, _ = training.closure()
        history.checked_files("training", files, refs["training"], refs["training"], source)
        return
    bf16_artifact.verify_ancestry(refs["bf16"]["source_sha"], source)
    if kind == "quant":
        quant_history.verify_ancestry(refs["quant"], request["build"], request["mode"], source)
    if kind == "adapter":
        target = adapter_request(request)
        adapter.verify_references_ancestry(target, source)
        history.checked_files("adapter", adapter.closure(target)[0], refs["adapter"], target, source)


def document(request, source):
    """Metadata-only plan. A consumer rebuilds it from the receipt's request and source."""
    policy = exact_request(request, source["revision"])
    manifest = json.loads((ROOT / bf16.MODEL_FILES).read_bytes())
    base, factors = bf16.pinned_build(manifest), None
    model = adapter_formats.model_for(request["build"], manifest)
    if request["kind"] == "adapter":
        target = adapter_request(request)
        factors = adapter_formats.binding(request["build"], target["adapter_origin"], target["adapter_digest"], manifest)
    return dict(schema=SELECTION + "-plan-v1", source=source, request=request, policy=policy, runner=RUNNERS["candle-cuda"],
                files=closure(), model=model, bf16_model=base, adapter=factors)


def plan(request, source):
    result = document(request, repository_identity(source))
    verify_references_ancestry(request, source)
    quant.validate_inputs()
    return result


def fetch_references(request, root, source):
    """Authenticate the sealed inputs in dependency order: {name: (coordinate, directory, receipt SHA-256)}."""
    refs, result = request["references"], {}

    def path(name):
        return result[name][1]

    for name in reference_names(request["kind"], request["build"]):
        coordinate, target = refs[name], root / f"{name}-reference"
        if name == "bf16":
            sha = bf16_artifact.fetch(coordinate, target)
        elif name == "quant":
            sha = quant_artifact.fetch(coordinate, target, path("bf16"), request["build"], request["mode"], source)
        elif name == "training":
            sha = training_artifact.fetch(coordinate, target, source)
        else:
            exact = adapter_request(request)
            pairing = tuple(exact[key] for key in ("build", "mode", "adapter_origin", "adapter_digest"))
            base, adapted = path("quant" if "quant" in result else "bf16"), result.get("adapted_bf16")
            if name == "adapted_bf16":
                pairing, base = ("bf16", "native-bf16kv", "bf16", exact["adapter_digest"]), path("bf16")
            sha = adapter_artifact.fetch(coordinate, target, base, path("bf16"), adapted and adapted[1], source, pairing)
        result[name] = coordinate, target, sha
    if request["kind"] == "adapter":
        sealed = quant_artifact.read_json(path("adapter") / "receipt.json")["request"]
        if any(sealed[key] != value for key, value in adapter_request(request).items()):
            raise ValueError("adapted reference binds different unadapted references")
    if "quant" in result:
        sealed = quant_artifact.read_json(path("quant") / "receipt.json")["request"]
        if sealed["bf16_reference"] != refs["bf16"]:
            raise ValueError("quantized reference binds a different BF16 reference")
    return result


def passes(request):
    """Decoder passes: V0, eight variants and each control on its cases."""
    if request["kind"] == "training":
        # One unadapted score, one supervised and one GRPO pass each.
        return 3 * (1 + len(artifact.VARIANTS) + len(artifact.controls(request)))
    cases = quant_artifact.cases()
    media = sum(bool(case["media"]) for case in cases)
    tiny = 4 * (1 + len(artifact.VARIANTS)) if request["kind"] == "bf16" else 0
    return tiny + len(cases) * (1 + len(artifact.VARIANTS)) + sum(
        media if name == "vision-ln-bf16" else len(cases) for name in artifact.controls(request))


def verify_execution(plan, device, supervision, argv):
    policy, model = plan["policy"], plan["model"]
    guard.verify_supervision(dict(policy=policy), supervision, argv)
    counts = [device[key] for key in ("ordinal", "visible", "total_bytes", "passes", "tensor_count", "live_tensor_bytes",
                                      "allocated_after_load_bytes", "peak_allocated_bytes", "peak_reserved_bytes")]
    if (any(type(value) is not int for value in counts)
            or [device["uuid"], *counts[:2]] != [policy["cudaDeviceUuid"], 0, 1] or device["torch"] != "2.11.0+cu130"
            or counts[3:6] != [passes(plan["request"]), model["tensor_count"], model["live_tensor_bytes"]]
            or not 0 < counts[5] <= counts[6] <= counts[7] <= counts[8] <= min(policy["childGpuCapBytes"], counts[2])):
        raise ValueError("reference variants lack the exact device, pass count or allocator evidence")


def require_caller(env, request, source):
    ref = env.get("GITHUB_REF", "")
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference" or env.get("GITHUB_SHA") != source
            or env.get("GITHUB_WORKFLOW_SHA") != source or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/{CALLER}@{ref}"):
        raise ValueError("reference variants require the exact registered manual caller")
    inputs = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["inputs"]
    if inputs.get("profile") != SELECTION or canonical(json.loads(inputs[FIELD])) != canonical(request):
        raise ValueError("reference variants caller profile or request differs")


def checkout(env, root, cwd):
    run, attempt = env.get("GITHUB_RUN_ID", ""), env.get("GITHUB_RUN_ATTEMPT", "")
    name = f"glimmer-variants-src-{run}-{attempt}"
    expected = Path(env["GITHUB_WORKSPACE"]).resolve(strict=True) / name
    if (not all(re.fullmatch("[1-9][0-9]*", value) for value in (run, attempt))
            or env.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted" or env.get("GLIMMER_VARIANTS_CWD") != name
            or expected.resolve(strict=True) != expected or root.resolve() != expected or cwd.resolve() != expected):
        raise ValueError("reference variants require an isolated self-hosted run-attempt checkout")
    return int(run), int(attempt)


def run(plan_document):
    request, source = plan_document["request"], plan_document["source"]["revision"]
    require_caller(os.environ, request, source)
    run_id, attempt = checkout(os.environ, ROOT, Path.cwd())
    if os.name != "nt" or os.environ.get("GLIMMER_VARIANTS_PLAN_SHA256") != quant.plan_sha256(plan_document):
        raise ValueError("Windows CUDA plan differs from the hosted metadata plan")
    temp = Path(os.environ["RUNNER_TEMP"])
    work = owned_output(temp / f"glimmer-variants-work-{run_id}-{attempt}", temp)
    # The failure step uploads this directory under a separate unaccepted name.
    out = owned_output(temp / f"{SELECTION}-{run_id}-{attempt}", temp)
    failure = temp / f"glimmer-variants-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
    try:
        write(work / "plan.json", plan_document)
        write(work / "policy.json", plan_document["policy"])
        references = fetch_references(request, work, source)
        sealed = references[request["kind"]][1]
        model = plan_document["model"]
        snapshot = quant.stage(model)
        env = offline_environment()
        for key in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE", "PYTORCH_NO_CUDA_MEMORY_CACHING",
                    "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(key, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        argv = [sys.executable, "-I", str(ROOT / CHILD), str(work / "plan.json"), str(snapshot), str(out), str(sealed)]
        supervision = guarded(argv, "candle-cuda", load_policy(work / "policy.json"), work, env, label="variants")
        device = quant_artifact.read_json(out / "device.json")
        verify_execution(plan_document, device, supervision, argv)
        quant.verify_source_bytes(snapshot, model, runner_hub_cache({}).resolve())
        if plan(request, source) != plan_document:
            raise ValueError("reference variant source changed during execution")
        # The card is free from here on. The report needs only the raw rows.
        report = artifact.compute_report(request, sealed, out)
        write(out / "report.json", report)
        files = {name: digest(out / name) for name in sorted({*artifact.inventory(request), *artifact.METADATA} - {"receipt.json"})}
        write(out / "receipt.json", dict(schema=artifact.SCHEMA, plan=plan_document, plan_sha256=quant.plan_sha256(plan_document),
              run_id=run_id, run_attempt=attempt, accepted=report["accepted"],
              references={name: item[2] for name, item in references.items()}, device=device, argv=argv,
              supervision=supervision, files=files))
        coordinate = dict(source_sha=source, run_id=run_id, run_attempt=attempt)
        artifact.verify_directory(out, coordinate, references, accepted=False)
        print(json.dumps(dict(accepted=report["accepted"], controls=report["controls"], device=device)))
        if report["accepted"] is not True:
            raise ValueError("v2 accepted a required must-reject control; the limits are not published as accepted")
    except Exception as error:
        failure.parent.mkdir(parents=True, exist_ok=True)
        coordinate = f"{source}/{run_id}/{attempt}"
        if isinstance(error, SupervisionError):
            write_unaccepted_record(failure, kind=SELECTION, coordinate=coordinate, error=error)
        else:
            write(failure, dict(accepted=False, kind=SELECTION, coordinate=coordinate, failure=type(error).__name__))
        raise
    finally:
        for path in work.glob("variants.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    requested = json.loads(os.environ[args.request_env])
    require_caller(os.environ, requested, args.expected_sha)
    planned = plan(requested, args.expected_sha)
    if args.plan:
        print(json.dumps(planned, allow_nan=False))
    else:
        run(planned)
