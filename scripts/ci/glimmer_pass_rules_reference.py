"""Plan and supervise one reference campaign of the locked v3 pass rules (SW-7687).

A request may add `rehearsal: true`, which computes no score, `report_only`, which repeats the report on raw rows that an
earlier run of the same source left on the runner, or `upload_only`, which sends its finished artifacts again. A campaign
whose seeds already gave a score does not start, and neither does one without a passed rehearsal of the same code.
"""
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
from scripts.ci import glimmer_pass_rules_rehearsal as rehearsal, glimmer_pass_rules_rows as custody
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
OPTIONAL = {"rehearsal", "report_only", "upload_only"}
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
        # Section 9 applies the old rule with its own limits. On the second input, V1..V8 of the campaign itself give them.
        return ("training", "limits_v2") if which == "first" else ("training",)
    return tuple(BODIES[build]) if kind == "draft" else variants.reference_names("adapter", build)


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) - OPTIONAL != FIELDS or request["selection"] != SELECTION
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
    if request.get("rehearsal", True) is not True:
        raise ValueError("a rehearsal says exactly rehearsal: true")
    for field, sha in (("report_only", "manifest_sha256"), ("upload_only", "receipt_sha256")):
        resume = request.get(field)
        if field in request and (
                not isinstance(resume, dict) or set(resume) != {"run_id", "run_attempt", sha}
                or any(type(resume[key]) is not int or resume[key] < 1 for key in ("run_id", "run_attempt"))
                or not isinstance(resume[sha], str) or not re.fullmatch("[0-9a-f]{64}", resume[sha])):
            raise ValueError(f"a {field} request names one run, its attempt and one {sha}")
    names = reference_names(request["kind"], request["build"], request["input"])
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


def executed_request(request):
    """The request of the child. A report_only request repeats only what follows it."""
    return {key: value for key, value in request.items() if key not in ("report_only", "upload_only")}


def computed_request(request):
    """The request of the run that made the artifacts. An upload_only request only sends them again."""
    return {key: value for key, value in request.items() if key != "upload_only"}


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
                outputs=len(rules.child_roles(kind, request["mode"], request["input"], "rehearsal" in request)))


def verify_references_ancestry(request, source):
    refs, kind = request["references"], request["kind"]
    if kind == "draft":
        for name, (backend, build, mode) in BODIES[request["build"]].items():
            tier = draft_formats.DRAFT_PAIRING[build]
            history.checked_files("draft", draft.closure(build, tier)[0], refs[name], dict(backend=backend, build=build, mode=mode), source)
        return
    selected = {name: value for name, value in refs.items() if name != "limits_v2"}
    variants.verify_references_ancestry(dict(request, references=selected), source)
    if "limits_v2" in refs:
        v2.verify_ancestry(refs["limits_v2"]["source_sha"], source)


def plan(request, source):
    result = document(request, repository_identity(source))
    verify_references_ancestry(request, source)
    quant.validate_inputs()
    return result


def passes(request):
    """Decoder or draft passes of the child, including its reproduction of the sealed bytes."""
    kind, second = request["kind"], request["input"] == "second"
    count = len(rules.child_roles(kind, request["mode"], request["input"], "rehearsal" in request))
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
    if "limits_v2" in refs:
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


def execute(plan_document, store, work, snapshot, assistant, references):
    """Run the guarded child and check it. Returns its device record and supervision."""
    request, source = plan_document["request"], plan_document["source"]["revision"]
    model, original = plan_document["model"], plan_document["draft"]
    sealed = {name: str(item[0]) for name, item in references.items()}
    write(work / "paths.json", dict(snapshot=str(snapshot), draft=assistant and str(assistant), sealed=sealed))
    env = offline_environment()
    for key in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE", "PYTORCH_NO_CUDA_MEMORY_CACHING",
                "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
        env.pop(key, None)
    env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
    argv = [sys.executable, "-I", str(ROOT / CHILD), str(work / "plan.json"), str(work / "paths.json"), str(store)]
    supervision = guarded(argv, "candle-cuda", load_policy(work / "policy.json"), work, env, label="pass-rules")
    device = quant_artifact.read_json(store / "device.json")
    verify_execution(plan_document, device, supervision, argv)
    for path, item in ((snapshot, model), (assistant, original)):
        if path is not None:
            quant.verify_source_bytes(path, item, runner_hub_cache({}).resolve())
    if plan(request, source) != plan_document:
        raise ValueError("pass rule source changed during execution")
    if (store / "check").exists():
        shutil.rmtree(store / "check")
    return dict(device=device, supervision=supervision, argv=argv)


def repeat_request(plan_document, execution):
    """The request that repeats only the report."""
    return json.dumps(dict(executed_request(plan_document["request"]), report_only=execution), separators=(",", ":"))


def upload_request(request, receipt):
    """The request that only sends the finished artifacts of one receipt again."""
    if "upload_only" not in request:
        request = dict(request, upload_only=dict(run_id=receipt["run_id"], run_attempt=receipt["run_attempt"],
                                                 receipt_sha256=custody.receipt_sha256(receipt)))
    return request


def resend(plan_document, folder, out, rows, run_id, attempt):
    """Put the finished artifacts of an earlier run in place for another upload. Computes no result."""
    receipt = custody.finished(folder, plan_document["request"]["upload_only"], out, rows)
    (out / "receipt.json").unlink()
    write(out / "receipt.json", dict(receipt, plan=plan_document, plan_sha256=quant.plan_sha256(plan_document), run_id=run_id,
                                     run_attempt=attempt))
    return artifact.verify_directory(out, dict(source_sha=plan_document["source"]["revision"], run_id=run_id, run_attempt=attempt))["report"]


def rehearse_repeats(plan_document, folder, ledger, work, receipt, run_id, attempt):
    """The two steps that protect the seeds, on this host: a second start is refused, and the upload can be repeated."""
    request = plan_document["request"]
    try:
        custody.refuse(ledger, request)
    except custody.SeedsUsed:
        pass
    else:
        raise ValueError("the ledger would let used seeds run again")
    again, repeat = work / "again", upload_request(request, receipt)
    for name in ("main", "rows"):
        (again / name).mkdir(parents=True)
    resend(document(repeat, plan_document["source"]), folder, again / "main", again / "rows", run_id, attempt)
    shutil.rmtree(again)


def announce(complete_out, summary):
    """Write the job summary, print how to repeat a failed upload, and start the uploads."""
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        stream.write(summary)
    receipt = quant_artifact.read_json(complete_out / "receipt.json")
    print("Both artifacts are kept on the runner. If an upload fails, repeat only the upload from the same commit with: "
          + json.dumps(upload_request(receipt["plan"]["request"], receipt), separators=(",", ":")), flush=True)
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as stream:
        print("complete=true", file=stream)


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
    # The raw rows live outside RUNNER_TEMP until both uploads are verified.
    folder, store, execution, complete = custody.parent(os.environ), None, None, False
    try:
        if "upload_only" in request:
            report = resend(plan_document, folder, out, rows, run_id, attempt)
            announce(out, rehearsal.summary(out) if request.get("rehearsal") else artifact.summary(report))
            complete = True
            if request.get("rehearsal"):
                rehearsal.judge(out)
            elif report["valid"] is not True:
                raise ValueError(report["outcome"])
            return
        if request.get("rehearsal"):
            # Only a rehearsal that passes puts it back.
            custody.rehearsed(folder, request, plan_document["files"]).unlink(missing_ok=True)
        else:
            custody.refuse(folder, request, request.get("report_only"))
            if "report_only" not in request:
                custody.require_rehearsal(folder, request, plan_document["files"])
        write(work / "plan.json", plan_document)
        write(work / "policy.json", plan_document["policy"])
        references, limits = fetch_references(request, work, source)
        original = plan_document["draft"]
        assistant = None if original is None else quant.stage(original)
        if assistant is not None:
            draft_formats.check_draft_headers(assistant, original)
        if "report_only" in request:
            execution = request["report_only"]
            store, manifest = custody.reopen(folder, execution, json.loads(json.dumps(document(executed_request(request), plan_document["source"]))))
            evidence = {key: manifest[key] for key in ("device", "supervision", "argv")}
        else:
            print(json.dumps(dict(removed_old_rows=custody.prune(folder))), flush=True)
            snapshot = quant.stage(plan_document["model"])
            store = custody.create(folder, run_id, attempt)
            evidence = execute(plan_document, store, work, snapshot, assistant, references)
            # The card is free from here on, and no later failure loses a row.
            execution = custody.seal(store, plan_document, run_id, attempt, **evidence)
        print("The raw rows are sealed. Repeat only the report from the same commit with: " + repeat_request(plan_document, execution), flush=True)
        device, supervision = evidence["device"], evidence["supervision"]
        for name in ("child.json", "device.json"):
            shutil.copyfile(store / name, out / name)
        raw, child = store / "raw", quant_artifact.read_json(out / "child.json")
        # The numbers of a rehearsal are synthetic, so they are no score, and its ledger is a temporary one.
        ledger, marker = (work, "rehearsed") if request.get("rehearsal") else (folder, custody.SCORED)
        context = dict(v2=limits, adapter=plan_document["adapter"], draft_snapshot=assistant,
                       scored=custody.Scored(ledger, store, request, source, execution, marker),
                       receipts={name: item[0] / "receipt.json" for name, item in references.items()})
        if request.get("rehearsal"):
            raw, child = rehearsal.run(request, store, out, child, device, supervision, plan_document["policy"])
            (out / "child.json").unlink()
            write(out / "child.json", child)
        report = artifact.compute_report(request, raw, out, child, context)
        # A finished report also uses up its seeds when set A was unusable and no limit exists.
        context["scored"].touch()
        published = artifact.publish(request, raw, out, rows)
        write(out / "receipt.json", dict(
            schema=SCHEMA, plan=plan_document, plan_sha256=quant.plan_sha256(plan_document), run_id=run_id,
            run_attempt=attempt, valid=report["valid"], outcome=report["outcome"], execution=execution,
            references={name: item[1] for name, item in references.items()}, rows=published,
            files={name: digest(out / name) for name in sorted(artifact.main_names(request))}, **evidence))
        bound = artifact.verify_directory(out, dict(source_sha=source, run_id=run_id, run_attempt=attempt))
        # From here on both artifacts outlive this job, whatever happens to the uploads.
        custody.keep(store, out, rows)
        if request.get("rehearsal"):
            print(json.dumps(dict(recomputed_from_rows=artifact.verify_rows(bound, rows, context))), flush=True)
            rehearse_repeats(plan_document, folder, ledger, work, quant_artifact.read_json(out / "receipt.json"), run_id, attempt)
        announce(out, rehearsal.summary(out) if request.get("rehearsal") else artifact.summary(report))
        complete = True
        if request.get("rehearsal"):
            print((out / artifact.REHEARSED).read_text(encoding="utf-8"))
            rehearsal.judge(out)
            return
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
        used, resumed = isinstance(error, custody.SeedsUsed), {"report_only", "upload_only"} & set(request)
        scored = used or "upload_only" in request and not request.get("rehearsal") or store is not None and (store / custody.SCORED).exists()
        write(failure.with_name("scores.json"), dict(
            scores_exist=scored, report_complete=complete, raw_rows=execution,
            may_repeat_seeds=not scored and not complete and (store is not None or not resumed),
            note="Section 9: the same seeds may be repeated only while no score exists. With raw_rows set, repeat only the report."))
        for source_folder in (out, *(() if store is None else (store,))):
            for path in sorted(source_folder.iterdir()):
                # Every number computed before a crash stays public. Raw outputs do not.
                target = failure.with_name(path.name)
                if path.is_file() and not target.exists():
                    shutil.copyfile(path, target)
        if execution is not None and not complete and not used:
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
                stream.write("## The report crashed, and the raw rows are safe on the runner\n\nDo not repeat the campaign. Dispatch this "
                             f"request on the same commit:\n\n```json\n{repeat_request(plan_document, execution)}\n```\n")
        if execution is None and store is not None:
            shutil.rmtree(store)  # The child did not finish, so its rows are incomplete.
        raise
    finally:
        for path in work.glob("pass-rules.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])


def release(request, source):
    """After the uploads: remove the raw rows once GitHub's digests equal the uploaded ones. Only then has a rehearsal passed."""
    run_id, attempt = checkout(os.environ, ROOT, Path.cwd())
    out = Path(os.environ["RUNNER_TEMP"]) / f"{SELECTION}-{run_id}-{attempt}"
    receipt, folder = quant_artifact.read_json(out / "receipt.json"), custody.parent(os.environ)
    if receipt["plan"]["request"] != request:
        raise ValueError("the uploaded campaign belongs to another request")
    try:
        custody.release(folder, receipt["execution"], source, run_id, attempt, {
            SELECTION: (os.environ["MAIN_ID"], os.environ["MAIN_SHA256"]),
            SELECTION + "-rows": (os.environ["ROWS_ID"], os.environ["ROWS_SHA256"])})
    except Exception:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write("## An upload is not verified, and the results are safe on the runner\n\nDo not repeat the campaign. Dispatch this "
                         f"request on the same commit. It sends the same files and computes nothing:\n\n```json\n"
                         f"{json.dumps(upload_request(request, receipt), separators=(',', ':'))}\n```\n")
        raise
    if request.get("rehearsal"):
        rehearsal.judge(out)
        custody.passed(folder, request, receipt["plan"]["files"], receipt["execution"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    phase.add_argument("--release-rows", action="store_true", help="remove the raw rows after verified uploads")
    args = parser.parse_args()
    requested = json.loads(os.environ[args.request_env])
    require_caller(os.environ, requested, args.expected_sha)
    if args.release_rows:
        release(requested, args.expected_sha)
    elif args.plan:
        print(json.dumps(plan(requested, args.expected_sha), allow_nan=False))
    else:
        run(plan(requested, args.expected_sha))
