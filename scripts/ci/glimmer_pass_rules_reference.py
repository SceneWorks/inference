"""Plan and supervise one reference campaign of the locked v3 pass rules (SW-7687)."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference_formats as adapter_formats, glimmer_draft_reference as draft
from scripts.ci import glimmer_draft_reference_artifact as draft_artifact, glimmer_draft_reference_formats as draft_formats
from scripts.ci import glimmer_pass_rules as rules, glimmer_pass_rules_artifact as artifact
from scripts.ci import glimmer_quant_native as guard, glimmer_quant_reference as quant
from scripts.ci import glimmer_quant_reference_artifact as quant_artifact, glimmer_reference as bf16
from scripts.ci import glimmer_reference_history as history, glimmer_second_inputs as inputs
from scripts.ci import glimmer_variants as variants, glimmer_variants_artifact as v2
from scripts.ci.model_inference_proofs import RUNNERS, owned_output, repository_identity
from scripts.ci.model_proof_resources import REGISTERED_CUDA_CARDS
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = "glimmer-pass-rules"
SCHEMA = rules.SCHEMA
CALLER = quant.CALLER_WORKFLOW
FIELD = "glimmer_qualification_request"
WORKFLOW = artifact.WORKFLOW
CHILD = "scripts/ci/glimmer_pass_rules_model.py"
FIELDS = {"selection", "source_sha", "gpu", "download_missing", "kind", "build", "mode", "input", "references"}
# Draft bodies of section 5.3. Each head names the sealed reference that V0 must reproduce.
BODIES = {
    "bf16": {"bf16": ("candle-cuda", "bf16", "native-bf16kv")},
    "int4": {"w4a16": ("candle-cuda", "int4", "w4a16-bf16kv"), "w4a8": ("candle-cuda", "int4", "w4a8-bf16kv")},
    "nvfp4": {"nvfp4": ("candle-cuda", "nvfp4", "mixed-bf16kv")},
    "mlx_q8": {"mlx_q8": ("mlx", "mlx_q8", "native-bf16kv")},
}


def draft_head(build, mode):
    """The body and head whose limits grade one native draft build."""
    if build == "int4":
        return "int4", mode.split("-")[0]
    body = "bf16" if build == "candle_q8" else build
    if body not in BODIES:
        raise ValueError("no draft body covers this build")
    return body, body


def modes(kind):
    if kind == "training":
        return {"bf16": ("native-bf16kv",)}
    return adapter_formats.MODES if kind == "adapter" else {body: ("all",) for body in BODIES}


def reference_names(kind, build, which="first"):
    if kind == "training":
        return ("training", "limits_v2")
    return tuple(BODIES[build]) if kind == "draft" else variants.reference_names("adapter", build)


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) != FIELDS or request["selection"] != SELECTION
            or not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source) or request["source_sha"] != source
            or type(request["gpu"]) is not int or request["gpu"] not in (0, 1) or request["download_missing"] is not True
            or any(not isinstance(request[key], str) for key in ("kind", "build", "mode", "input"))
            or request["kind"] not in rules.KINDS or request["input"] not in rules.INPUTS):
        raise ValueError("a pass rule campaign requires an exact source, GPU, kind and input")
    available = modes(request["kind"])
    if request["build"] not in available or request["mode"] not in available[request["build"]]:
        raise ValueError("a pass rule campaign requires one registered build and mode")
    if request["kind"] == "training" and request["input"] == "second":
        inputs.permission(ROOT)
        # Section 9 applies the old rule with its own limits. The v2 limits come from V1..V8 on the first input only.
        raise ValueError("no v2 limits exist for the second training input, so condition 3 of section 9 cannot be computed")
    names = reference_names(request["kind"], request["build"])
    if not isinstance(request["references"], dict) or set(request["references"]) != set(names):
        raise ValueError(f"this pass rule campaign binds exactly {', '.join(names)}")
    for name, coordinate in request["references"].items():
        if name == "training":
            if not isinstance(coordinate, dict) or type(coordinate.get("gpu")) is not int or coordinate["gpu"] not in (0, 1):
                raise ValueError("a training campaign requires the reference GPU")
            coordinate = {key: value for key, value in coordinate.items() if key != "gpu"}
        v2.validate_coordinate(coordinate)
    uuid, = [card for card, index in REGISTERED_CUDA_CARDS.items() if index == request["gpu"]]
    return dict(bf16.POLICY, cudaDeviceUuid=uuid, deadlineSeconds=14400)


def caller_route(text):
    """The registered queued manual caller, in its exact form."""
    dispatch = f"github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'"
    profile = quant.mapping_block(text, "      profile:")
    options, = [line.strip() for line in profile if line.strip().startswith("options: [")]
    call, queue = quant.mapping_block(text, f"  {SELECTION}:"), quant.mapping_block(text, "concurrency:")
    group = [f"        {dispatch} &&", "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    if (options[10:-1].split(", ").count(SELECTION) != 1 or queue.count(group[0]) != 1
            or queue[queue.index(group[0]):][:2] != group or "  cancel-in-progress: false" not in queue
            or call != [f"  {SELECTION}:", "    needs: validate-selection", f"    if: {dispatch}", "    permissions:",
                        "      contents: read", "      actions: read", f"    uses: ./{WORKFLOW}", "    with:",
                        f"      request: ${{{{ inputs.{FIELD} }}}}"]):
        raise ValueError("a pass rule campaign requires the registered queued manual caller")
    return dict(call=call, queue=group, field=quant.mapping_block(text, f"      {FIELD}:"))


def closure():
    files = {name: digest(ROOT / name) for name in artifact.CLOSURE}
    files[f"{CALLER}#{SELECTION}"] = quant.plan_sha256(caller_route((ROOT / CALLER).read_text(encoding="utf-8")))
    return files


def document(request, source):
    """Metadata-only plan. A consumer rebuilds it from the receipt's request and source."""
    policy = exact_request(request, source["revision"])
    manifest = json.loads((ROOT / bf16.MODEL_FILES).read_bytes())
    kind, build = request["kind"], request["build"]
    factors = original = None
    if kind == "draft":
        model = draft_formats.target_model(build, manifest)
        original = draft_formats.pinned_draft(draft_formats.DRAFT_PAIRING[build], quant_artifact.read_json(ROOT / draft_formats.DRAFT_MANIFEST))
    else:
        model = adapter_formats.model_for(build, manifest)
    if kind == "adapter":
        target = variants.adapter_request(request)
        factors = adapter_formats.binding(build, target["adapter_origin"], target["adapter_digest"], manifest)
    return dict(schema=SELECTION + "-plan-v1", source=source, request=request, policy=policy, runner=RUNNERS["candle-cuda"],
                files=closure(), model=model, bf16_model=bf16.pinned_build(manifest), adapter=factors, draft=original,
                outputs=len(rules.roles(kind, request["mode"], request["input"])))


def verify_references_ancestry(request, source):
    refs, kind = request["references"], request["kind"]
    if kind == "draft":
        for name, (backend, build, mode) in BODIES[request["build"]].items():
            tier = draft_formats.DRAFT_PAIRING[build]
            history.checked_files("draft", draft.closure(build, tier)[0], refs[name], dict(backend=backend, build=build, mode=mode), source)
        return
    selected = {name: value for name, value in refs.items() if name != "limits_v2"}
    variants.verify_references_ancestry(dict(request, references=selected), source)
    if kind == "training":
        v2.verify_ancestry(refs["limits_v2"]["source_sha"], source)


def plan(request, source):
    result = document(request, repository_identity(source))
    verify_references_ancestry(request, source)
    quant.validate_inputs()
    return result


def passes(request):
    """Decoder or draft passes of the child, including its reproduction of the sealed bytes."""
    kind, second = request["kind"], request["input"] == "second"
    count = len(rules.roles(kind, request["mode"], request["input"]))
    if kind == "training":
        return 3 * count + (3 * 2 + 4 if second else 0)
    if kind == "draft":
        return len(draft_formats.CASES) * (count + 1 + second)
    return count + (2 if second else 0)


def fetch_references(request, root, source):
    """Authenticate the sealed inputs: {name: (directory, receipt SHA-256)}, and the v2 limits for training."""
    refs, kind, result, limits = request["references"], request["kind"], {}, None
    if kind == "draft":
        for name, (backend, build, mode) in BODIES[request["build"]].items():
            target = root / f"{name}-reference"
            sha = draft_artifact.fetch(refs[name], target, source, backend, build, mode, draft_formats.DRAFT_PAIRING[build])
            result[name] = target, sha
        return result, limits
    selected = {name: value for name, value in refs.items() if name != "limits_v2"}
    fetched = variants.fetch_references(dict(request, references=selected), root, source)
    result = {name: item[1:] for name, item in fetched.items()}
    if kind == "training":
        bound = v2.fetch(refs["limits_v2"], root / "limits-v2", "training", "bf16", "native-bf16kv", fetched, source)
        result["limits_v2"], limits = (bound["root"], bound["receipt_sha256"]), bound["report"]["units"]
    return result, limits


def verify_execution(plan_document, device, supervision, argv):
    policy, model, original = plan_document["policy"], plan_document["model"], plan_document["draft"]
    guard.verify_supervision(dict(policy=policy), supervision, argv)
    counts = [device[key] for key in ("ordinal", "visible", "total_bytes", "passes", "tensor_count", "live_tensor_bytes",
                                      "allocated_after_load_bytes", "peak_allocated_bytes", "peak_reserved_bytes")]
    if original is None:
        tensors = [model["tensor_count"], model["live_tensor_bytes"]]
    else:
        import math
        # The draft child loads the whole assistant and only the paired target embedding and head.
        paired = draft_artifact.target_geometry(plan_document["request"]["build"]).values()
        tensors = [original["tensor_count"] + len(paired), original["live_tensor_bytes"] + sum(
            math.prod(shape) * draft_formats.quant.WIDTH[dtype] for dtype, shape in paired)]
    if (any(type(value) is not int for value in counts)
            or [device["uuid"], *counts[:2]] != [policy["cudaDeviceUuid"], 0, 1] or device["torch"] != "2.11.0+cu130"
            or counts[3:6] != [passes(plan_document["request"]), *tensors]
            or not 0 < counts[5] <= counts[6] <= counts[7] <= counts[8] <= min(policy["childGpuCapBytes"], counts[2])):
        raise ValueError("a pass rule campaign lacks the exact device, pass count or allocator evidence")


def require_caller(env, request, source):
    ref = env.get("GITHUB_REF", "")
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference" or env.get("GITHUB_SHA") != source
            or env.get("GITHUB_WORKFLOW_SHA") != source or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/{CALLER}@{ref}"):
        raise ValueError("a pass rule campaign requires the exact registered manual caller")
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["inputs"]
    if event.get("profile") != SELECTION or canonical(json.loads(event[FIELD])) != canonical(request):
        raise ValueError("pass rule caller profile or request differs")


def checkout(env, root, cwd):
    run, attempt = env.get("GITHUB_RUN_ID", ""), env.get("GITHUB_RUN_ATTEMPT", "")
    name = f"glimmer-pass-rules-src-{run}-{attempt}"
    expected = Path(env["GITHUB_WORKSPACE"]).resolve(strict=True) / name
    if (not all(re.fullmatch("[1-9][0-9]*", value) for value in (run, attempt))
            or env.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted" or env.get("GLIMMER_PASS_RULES_CWD") != name
            or expected.resolve(strict=True) != expected or root.resolve() != expected or cwd.resolve() != expected):
        raise ValueError("a pass rule campaign requires an isolated self-hosted run-attempt checkout")
    return int(run), int(attempt)


def run(plan_document):
    request, source = plan_document["request"], plan_document["source"]["revision"]
    require_caller(os.environ, request, source)
    run_id, attempt = checkout(os.environ, ROOT, Path.cwd())
    if os.name != "nt" or os.environ.get("GLIMMER_PASS_RULES_PLAN_SHA256") != quant.plan_sha256(plan_document):
        raise ValueError("Windows CUDA plan differs from the hosted metadata plan")
    temp = Path(os.environ["RUNNER_TEMP"])
    work = owned_output(temp / f"glimmer-pass-rules-work-{run_id}-{attempt}", temp)
    out = owned_output(temp / f"{SELECTION}-{run_id}-{attempt}", temp)
    rows = owned_output(temp / f"{SELECTION}-rows-{run_id}-{attempt}", temp)
    failure = temp / f"glimmer-pass-rules-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
    # Section 9 lets a crashed run repeat its seeds only when no score was computed yet.
    scored = False
    try:
        write(work / "plan.json", plan_document)
        write(work / "policy.json", plan_document["policy"])
        references, limits = fetch_references(request, work, source)
        model, original = plan_document["model"], plan_document["draft"]
        snapshot = quant.stage(model)
        assistant = None if original is None else quant.stage(original)
        if assistant is not None:
            draft_formats.check_draft_headers(assistant, original)
        sealed = {name: str(item[0]) for name, item in references.items()}
        write(work / "paths.json", dict(snapshot=str(snapshot), draft=assistant and str(assistant), sealed=sealed))
        env = offline_environment()
        for key in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE", "PYTORCH_NO_CUDA_MEMORY_CACHING",
                    "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(key, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        argv = [sys.executable, "-I", str(ROOT / CHILD), str(work / "plan.json"), str(work / "paths.json"), str(out)]
        supervision = guarded(argv, "candle-cuda", load_policy(work / "policy.json"), work, env, label="pass-rules")
        device = quant_artifact.read_json(out / "device.json")
        verify_execution(plan_document, device, supervision, argv)
        for path, item in ((snapshot, model), (assistant, original)):
            if path is not None:
                quant.verify_source_bytes(path, item, runner_hub_cache({}).resolve())
        if plan(request, source) != plan_document:
            raise ValueError("pass rule source changed during execution")
        # The card is free from here on.
        child = quant_artifact.read_json(out / "child.json")
        context = dict(v2=limits, adapter=plan_document["adapter"], draft_snapshot=assistant,
                       receipts={name: item[0] / "receipt.json" for name, item in references.items()})
        scored = True
        report = artifact.compute_report(request, out, child, context)
        published = artifact.publish(request, out, rows)
        write(out / "receipt.json", dict(
            schema=SCHEMA, plan=plan_document, plan_sha256=quant.plan_sha256(plan_document), run_id=run_id,
            run_attempt=attempt, valid=report["valid"], outcome=report["outcome"],
            references={name: item[1] for name, item in references.items()}, device=device, argv=argv, supervision=supervision,
            rows=published, files={name: digest(out / name) for name in sorted(artifact.main_names(request))}))
        artifact.verify_directory(out, dict(source_sha=source, run_id=run_id, run_attempt=attempt))
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(artifact.summary(report))
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
            print("complete=true", file=stream)
        print(json.dumps(dict(valid=report["valid"], outcome=report["outcome"], device=device)))
        if report["valid"] is not True:
            raise ValueError(report["outcome"])
    except Exception as error:
        failure.parent.mkdir(parents=True)
        coordinate = f"{source}/{run_id}/{attempt}"
        if isinstance(error, SupervisionError):
            write_unaccepted_record(failure, kind=SELECTION, coordinate=coordinate, error=error)
        else:
            write(failure, dict(accepted=False, kind=SELECTION, coordinate=coordinate, failure=type(error).__name__,
                                message=str(error)[:2000]))
        write(failure.with_name("scores.json"), dict(scores_may_exist=scored, note="Section 9: the same seeds may be repeated "
                                                     "only when scores_may_exist is false."))
        for path in sorted(out.iterdir()):
            # Every number computed before a crash stays public. Raw outputs do not.
            if path.is_file():
                shutil.copyfile(path, failure.with_name(path.name))
        raise
    finally:
        for path in work.glob("pass-rules.*.log"):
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
