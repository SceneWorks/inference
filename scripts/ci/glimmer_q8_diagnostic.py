"""Manual diagnostics only. Candle v4 fidelity or explicitly selected static CUDA schedule replay."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_adapter_reference as adapter
from scripts.ci import glimmer_adapter_reference_artifact as peft
from scripts.ci import glimmer_quant_reference as quant
from scripts.ci import glimmer_quant_reference_artifact as raw
from scripts.ci import glimmer_reference_artifact as bf16
from scripts.ci import glimmer_schedule_diagnostic as schedule
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import canonical, load_policy, SupervisionError, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

NAME = "glimmer-q8-diagnostic"
MODE = "w8a16-bf16kv"
CHILD = "scripts/ci/glimmer_q8_diagnostic_model.py"
WORKFLOW = f".github/workflows/{NAME}.yml"
POLICIES = {f"{NAME}-gpu{i}-v1": f"glimmer-adapter-reference-gpu{i}-v1" for i in (0, 1)}
BF16 = dict(source_sha="b8025f7f5ead38930859bd1f0ae575ce833af110", run_id=51218531251, run_attempt=1,
            artifact_id=17614912489, artifact_sha256="514acfe85f7710fb7de0cff2d810ecc099db6842194e04c2994722734c5ecfe5")
ADAPTED = dict(source_sha="bdac9ad52ce2cbd41e899c333a10598292b0b593", run_id=51250596694, run_attempt=1,
               artifact_id=17628636202, artifact_sha256="a3888a3fc9ed9d3116c324e786e5b6b6bc59af034ce898153a4333a92cfa4fbe")
PACKED = sorted(f"model.language_model.layers.{i}.mlp.{p}_proj" for i in range(52) for p in ("gate", "up"))
BUILD_SHA256 = "d9fd93e6d02cf0162d8ae896c10a1e6a3dc3ba02555e73915b2d1823d7f5d3c0"
ANCHORS = dict(bf16="1fea898293705e498cd15263c45154a527a203c2f83af7bfcd579a8a52fa7431",
               adapted="83f76fa747290ab34b77231e28f5e989974c9df518d6bb6b9b38698a2d297e91")


def request(source, policy):
    if not isinstance(policy, str) or policy not in POLICIES:
        raise ValueError("unknown CUDA diagnostic policy")
    return dict(selection=NAME, source_sha=source, policy=policy, build="candle_q8", mode=MODE,
                adapter_origin="bf16", adapter_digest=adapter.fmt.FIXTURE_DIGESTS["bf16"],
                download_missing=True, bf16_reference=dict(BF16), adapted_bf16_reference=dict(ADAPTED))


def require_caller(env, req, source):
    ref = env.get("GITHUB_REF", "")
    if (env.get("GITHUB_ACTIONS") != "true" or env.get("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference" or env.get("GITHUB_SHA") != source
            or env.get("GITHUB_WORKFLOW_SHA") != source or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/{adapter.CALLER}@{ref}"):
        raise ValueError("only the registered manual diagnostic may run")
    inputs = raw.read_json(Path(env["GITHUB_EVENT_PATH"]))["inputs"]
    if inputs.get("profile") != NAME or canonical(json.loads(inputs[adapter.FIELD])) != canonical(req):
        raise ValueError("wrong diagnostic profile or request")


def plan(req, source):
    if not isinstance(req, dict):
        raise ValueError("requires an exact diagnostic request")
    matched = "diagnostic" in req
    expected = (schedule.request(source, req.get("policy"), req.get("build")) if matched
                else request(source, req.get("policy")))
    if canonical(req) != canonical(expected):
        raise ValueError("requires the exact diagnostic, CUDA policy and reference coordinates")
    identity = quant.repository_identity(source)
    bf16.verify_ancestry(BF16["source_sha"], source)
    if matched:
        adapter.verify_ancestor(schedule.NATIVE_SOURCE, source)
    quant.validate_inputs()
    if matched and req["build"] == "candle_q8":
        adapter.history.verify_ancestry(schedule.Q8, req["build"], req["mode"], source)
        files, model = quant.closure(req["build"])
        files.update({key: digest(ROOT / key) for key in adapter.CLOSURE})
        factors = None
    else:
        original = dict(build="bf16", mode="native-bf16kv", adapter_origin="bf16", adapter_digest=req["adapter_digest"])
        adapter.replay.checked_files("adapter", adapter.closure(original)[0], ADAPTED, original, source)
        files, model, factors = adapter.closure(req)
    if req["build"] == "candle_q8" and (
            model["repo"] != "SceneWorks/muse-glimmer-1.5-30b-candle-q8-v4"
            or model["revision"] != "0237c16133b18089684244e36e506f8c9d8c8c7d"
            or files[adapter.fmt.MODEL_FILES+"#candle_q8"] != BUILD_SHA256):
        raise ValueError("diagnostic requires the selected immutable Candle v4 package")
    for path in (adapter.CALLER, WORKFLOW, CHILD, "scripts/ci/glimmer_q8_diagnostic.py",
                 "scripts/ci/glimmer_schedule_diagnostic.py", "scripts/ci/glimmer_nvfp4_schedule.py",
                 "scripts/tests/test_glimmer_schedule_diagnostic.py", "scripts/tests/test_glimmer_q8_diagnostic.py",
                 "scripts/ci/glimmer_quant_native.py"):
        files[path] = digest(ROOT / path)
    policy = quant.policy_for(adapter.POLICY_IDS[POLICIES[req["policy"]]])
    return dict(source=identity, request=req, model=model, adapter=factors, policy=policy,
                reference_files=files, runner=adapter.RUNNERS[quant.BACKEND], diagnostic_only=True)


def anchors(base, adapted):
    observed = dict(bf16=bf16.verify_directory(base, BF16["source_sha"], BF16["run_id"], 1),
                    adapted=peft.verify_directory(adapted, ADAPTED["source_sha"], ADAPTED["run_id"], 1, base, base, None))
    if observed != ANCHORS:
        raise ValueError("wrong BF16 anchor receipts")
    return observed


def decisions(req, base, adapted):
    # Keep the original decisions, including failure. A quality rejection
    # retains its raw matrices and never produces an ordinary reference.
    base_result = raw.fidelity_decision(req["build"], base)
    try:
        adapted_result = peft.decisions(req, adapted)
    except ValueError as exc:
        prefix = "adapted Q8 fidelity to exact independently adapted BF16 failed "
        if not str(exc).startswith(prefix):
            raise
        adapted_result = dict(adapted_bf16_fidelity=dict(passed=False, failures=json.loads(str(exc)[len(prefix):])))
    return dict(base=base_result, adapted=adapted_result)


def inventory():
    expected = {"execution.json"}
    for phase, module in (("base", raw), ("adapted", peft)):
        expected.update(f"{phase}/{p}" for p in module.inventory() - {"manifest.json", "device.json", "receipt.json"})
    return expected


def report(root, doc, run, attempt, supervision, base, adapted):
    """Rebuild every comparison from raw files, including failed diagnostic rows."""
    if "diagnostic" in doc.get("request", {}):
        return schedule.report(root, doc, run, attempt, supervision, base, adapted)
    entries = list(root.rglob("*"))
    if (any(p.is_symlink() or getattr(p, "is_junction", lambda: False)() for p in entries)
            or any(p.stat().st_nlink != 1 for p in entries if p.is_file())
            or {p.relative_to(root).as_posix() for p in entries if p.is_file()} - {"diagnostic.json"} != inventory()
            or sum(p.stat().st_size for p in entries if p.is_file()) > 2 * raw.MAX_BYTES):
        raise ValueError("invalid diagnostic inventory")
    req = doc["request"]
    execution = raw.read_json(root / "execution.json")
    policy = POLICIES[req["policy"]]
    quant.verify_execution(execution["base"], supervision, doc["model"], adapter.POLICY_IDS[policy])
    adapter.verify_execution(execution["adapted"], supervision, doc["model"], doc["adapter"], policy)
    if (execution["mode"] != MODE or execution["torch"] != "2.11.0+cu130"
            or execution["tf32"] is not False or execution["deterministic"] is not True
            or execution["base"]["operator_witnesses"] != PACKED
            or any(execution[step]["projections"] != PACKED for step in ("base", "adapted"))):
        raise ValueError("wrong arithmetic or missing projections in the weight-only diagnostic")
    adapter.fmt.quant.verify_q8_producer(execution["producer"], req["source_sha"], doc["model"])
    original, modified = [], []
    for case in raw.cases():
        first, second = dict(case), dict(case)
        for key, shape in raw.matrix_shapes(case).items():
            first[key] = raw.matrix_record(root/"base", case, key, shape, base)
            second[key] = peft.matrix_record(root/"adapted", req, case, key, shape, root/"base", adapted)
        original.append(first)
        modified.append(second)
    witnesses = peft.verify_witnesses(root/"adapted", doc["adapter"], adapter.fmt.DATA/"peft"/"bf16")
    return dict(schema="glimmer-q8-diagnostic-v1", diagnostic_only=True, accepted=False,
                run_id=run, run_attempt=attempt, plan=doc, plan_sha256=quant.plan_sha256(doc),
                anchors=anchors(base, adapted), execution=execution, supervision=supervision,
                base=original, adapted=modified, witnesses=witnesses, decisions=decisions(req, original, modified))


def verify_directory(root, req, source, run, attempt, base, adapted):
    doc = plan(req, source)
    observed = raw.read_json(root / "diagnostic.json")
    expected = report(root, doc, run, attempt, observed["supervision"], base, adapted)
    if not raw.equivalent(observed, expected):
        raise ValueError("diagnostic receipt differs from exact raw replay")
    return digest(root / "diagnostic.json")


def execute(doc):
    source, req = doc["source"]["revision"], doc["request"]
    require_caller(os.environ, req, source)
    if os.name != "nt" or os.environ.get("GLIMMER_DIAGNOSTIC_PLAN_SHA256") != quant.plan_sha256(doc):
        raise ValueError("diagnostic execution requires the exact hosted plan and Windows CUDA")
    run, attempt = adapter.checkout(os.environ, ROOT, Path.cwd())
    temp = Path(os.environ["RUNNER_TEMP"])
    work, out = temp/f"{NAME}-work-{run}-{attempt}", temp/f"{NAME}-{run}-{attempt}"
    failure = temp/f"{NAME}-failure-{run}-{attempt}"/"unaccepted.json"
    work.mkdir()
    out.mkdir()
    base, anchor = work/"bf16", work/"anchor"
    try:
        original = bf16.fetch(BF16, base)
        if "diagnostic" in req and req["build"] == "candle_q8":
            modified = raw.fetch(schedule.Q8, anchor, base, req["build"], req["mode"], source)
            if original != ANCHORS["bf16"] or modified != schedule.Q8_RECEIPT:
                raise ValueError("wrong W8A16 anchor receipts")
        else:
            modified = peft.fetch(ADAPTED, anchor, base, base, None, source,
                                  ("bf16", "native-bf16kv", "bf16", req["adapter_digest"]))
            if ANCHORS != dict(bf16=original, adapted=modified):
                raise ValueError("wrong BF16 anchor receipts")
        snapshot = quant.stage(doc["model"])
        write(work/"plan.json", doc)
        write(work/"policy.json", doc["policy"])
        env = offline_environment()
        for name in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE",
                     "PYTORCH_NO_CUDA_MEMORY_CACHING", "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(name, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        command = [sys.executable, "-I", str(ROOT/CHILD), str(work/"plan.json"), str(snapshot), str(out)]
        supervision = guarded(command, quant.BACKEND, load_policy(work/"policy.json"), work, env, label="reference")
        quant.verify_source_bytes(snapshot, doc["model"], runner_hub_cache({}).resolve())
        result = report(out, doc, run, attempt, supervision, base, anchor)
        if plan(req, source) != doc:
            raise ValueError("diagnostic inputs changed")
        write(out/"diagnostic.json", result)
        print(json.dumps(result["decisions"], allow_nan=False))
    except SupervisionError as error:
        failure.parent.mkdir()
        write_unaccepted_record(failure, kind=NAME, coordinate=f"{source}/{run}/{attempt}", error=error)
        raise
    finally:
        for log in work.glob("reference.*.log"):
            print(log.read_text(encoding="utf-8", errors="replace")[-8000:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    selection = json.loads(os.environ["MODEL_PROOF_REQUEST"])
    require_caller(os.environ, selection, args.expected_sha)
    document = plan(selection, args.expected_sha)
    if args.plan:
        print(json.dumps(document, allow_nan=False))
    else:
        execute(document)
