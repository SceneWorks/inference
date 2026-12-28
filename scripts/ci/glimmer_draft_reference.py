"""Manual-only metadata plan and owned Windows CUDA DFlash2 reference producer."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_draft_reference_formats as fmt
from scripts.ci import glimmer_quant_reference as quant
from scripts.ci import glimmer_reference as bf16
from scripts.ci import glimmer_reference_history as replay
from scripts.ci.model_inference_proofs import RUNNERS, repository_identity
from scripts.ci.sensenova_loop_assets import digest, guarded, offline_environment, write
from scripts.media_campaign_supervisor import SupervisionError, canonical, load_policy, write_unaccepted_record
from scripts.release.ensure_model_snapshot import runner_hub_cache

SELECTION = "glimmer-draft-reference"
BACKEND = "candle-cuda"
CALLER_WORKFLOW = quant.CALLER_WORKFLOW
CALLER_INPUT = "glimmer_draft_reference_request"
WORKFLOW = ".github/workflows/glimmer-draft-reference.yml"
ROUTE_KEY = CALLER_WORKFLOW + "#" + SELECTION
SCRIPT = "scripts/ci/glimmer_draft_reference_model.py"
# Original BF16 draft plus raw BF16 target embedding/head is below 11 GiB of
# stored operands. Allow >2x that for context, decoded tiles and CUDA workspace,
# and host backing plus one source matrix. These are guard caps, not fit evidence.
POLICIES = {f"glimmer-draft-gpu{index}-v1": dict(base, childGpuCapBytes=32 * bf16.GIB,
            childFootprintCapBytes=48 * bf16.GIB) for index, base in enumerate(
            (quant.POLICIES[quant.POLICY_ID], quant.POLICIES[quant.GPU1_POLICY_ID]))}
FIELDS = {"selection", "policy", "source_sha", "download_missing", "backend", "build", "mode", "draft_tier"}
CLOSURE = [WORKFLOW, "scripts/ci/glimmer_draft_reference.py", SCRIPT, replay.PATH,
           "scripts/ci/glimmer_draft_reference_formats.py", "scripts/ci/glimmer_draft_reference_artifact.py",
           "scripts/tests/test_glimmer_draft_reference.py", "crates/llm/testdata/glimmer/draft/reference.md"]


def caller_fragment(text):
    block = quant.mapping_block
    if not {"on:", "  workflow_dispatch:"} <= set(text.splitlines()):
        raise ValueError("draft reference requires the registered manual caller")
    profile = block(text, "      profile:")
    options = [line.strip() for line in profile if line.strip().startswith("options: [")]
    if (not {"        type: choice", "        required: true", '        default: ""'} <= set(profile)
            or len(options) != 1 or not options[0].endswith("]")
            or [part.strip().strip("\"'") for part in options[0][len("options: ["):-1].split(",")].count(SELECTION) != 1):
        raise ValueError("draft reference requires one explicit profile")
    field = block(text, f"      {CALLER_INPUT}:")
    if not {"        type: string", "        required: false", "        default: '{}'"} <= set(field):
        raise ValueError("invalid draft request input")
    call = block(text, f"  {SELECTION}:")
    if call != [f"  {SELECTION}:", "    needs: validate-selection",
                f"    if: github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}'",
                "    permissions:", "      contents: read", "      actions: read",
                f"    uses: ./{WORKFLOW}", "    with:", f"      request: ${{{{ inputs.{CALLER_INPUT} }}}}"]:
        raise ValueError("draft reference must call the exact reusable workflow after the selection barrier")
    selector = block(text, "  validate-selection:")
    if ("          MODEL_PROFILE: ${{ inputs.profile }}" not in selector
            or "        run: python3.12 scripts/check_model_inference_policy.py --validate-selection" not in selector):
        raise ValueError("missing explicit caller selection barrier")
    queue = block(text, "concurrency:")
    pair = [f"        github.event_name == 'workflow_dispatch' && inputs.profile == '{SELECTION}' &&",
            "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    quant_prefix = ["concurrency:", "  group: >-",
                    "    ${{ github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-quant-reference' &&",
                    "        format('inference-model-proof-{0}-{1}', github.run_id, github.run_attempt) ||"]
    # Other exact manual profiles may be inserted here. A generic branch
    # before this selection could shadow its unique run-attempt group.
    found, profiles = False, {quant.SELECTION}
    if queue[:len(quant_prefix)] == quant_prefix:
        for offset in range(len(quant_prefix), len(queue) - 1, 2):
            match = re.fullmatch(r"        github.event_name == 'workflow_dispatch' && inputs.profile == '([a-z0-9-]+)' &&", queue[offset])
            if not match or queue[offset + 1] != pair[1] or match[1] in profiles:
                break
            profiles.add(match[1])
            if match[1] == SELECTION:
                found = True
                break
    if not found or queue.count(pair[0]) != 1 or "  cancel-in-progress: false" not in queue:
        raise ValueError("draft reference requires its own queue-preserving run-attempt group")
    return dict(profile=SELECTION, field=field, call=call, selector=selector, queue=pair)


def require_manual(env, request, source):
    ref = env.get("GITHUB_REF", "")
    if (env.get("GITHUB_EVENT_NAME") != "workflow_dispatch" or env.get("GITHUB_ACTIONS") != "true"
            or env.get("GITHUB_REPOSITORY", "").lower() != "sceneworks/inference"
            or env.get("GITHUB_SHA") != source or env.get("GITHUB_WORKFLOW_SHA") != source
            or not ref.startswith(("refs/heads/", "refs/tags/"))
            or env.get("GITHUB_WORKFLOW_REF") != f"SceneWorks/inference/{CALLER_WORKFLOW}@{ref}"):
        raise ValueError("draft reference requires the exact registered manual caller")
    event = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_bytes())["inputs"]
    if event["profile"] != SELECTION or canonical(json.loads(event[CALLER_INPUT])) != canonical(request):
        raise ValueError("draft reference caller request differs from reusable workflow request")


def exact_request(request, source):
    if (not isinstance(request, dict) or set(request) != FIELDS or request["selection"] != SELECTION
            or not isinstance(source, str) or not re.fullmatch("[0-9a-f]{40}", source)
            or request["source_sha"] != source or request["download_missing"] is not True
            or any(not isinstance(request[k], str) for k in ("policy", "backend", "build", "mode", "draft_tier"))
            or request["policy"] not in POLICIES):
        raise ValueError("draft reference requires exact manual source, policy and pairing")
    fmt.exact_pair(request["backend"], request["build"], request["mode"], request["draft_tier"])


def closure(build, tier):
    # This reference imports the independent quantized and BF16 equation helpers.
    # Bind those exact source bytes without modifying either older closure.
    files, base = bf16.closure()
    files.update({name: digest(ROOT / name) for name in [*CLOSURE, *quant.CLOSURE, "scripts/ci/glimmer_quant_reference_model.py"]})
    for path in [fmt.CONFIG / (tier + ".json"), fmt.DATA / (tier + ".header.json")]:
        files[str(path.relative_to(ROOT)).replace("\\", "/")] = digest(path)
    if tier != "bf16":
        for kind in ("index", "quant"):
            path = fmt.DATA / f"{tier}.{kind}.json"
            files[str(path.relative_to(ROOT)).replace("\\", "/")] = digest(path)
    target_manifest = json.loads((ROOT / bf16.MODEL_FILES).read_bytes())
    draft_manifest = json.loads((ROOT / fmt.DRAFT_MANIFEST).read_bytes())
    target = fmt.target_model(build, target_manifest)
    draft = fmt.pinned_draft(tier, draft_manifest)
    target_row, = [r for r in target_manifest["builds"] if r["build"] == build]
    draft_row, = [r for r in draft_manifest["drafts"] if r["tier"] == tier]
    files[bf16.MODEL_FILES + "#" + build] = fmt.sha(canonical(target_row))
    files[fmt.DRAFT_MANIFEST + "#" + tier] = fmt.sha(canonical(draft_row))
    files[ROUTE_KEY] = fmt.sha(canonical(caller_fragment((ROOT / CALLER_WORKFLOW).read_text(encoding="utf-8"))))
    return files, target, draft, base


def plan(request, source):
    exact_request(request, source)
    files, target, draft, base = closure(request["build"], request["draft_tier"])
    return dict(runner=RUNNERS[BACKEND], source=repository_identity(source), request=request,
                policy=POLICIES[request["policy"]], reference_files=files, target=target, draft=draft, bf16_model=base,
                reference_script_sha256=files[SCRIPT], caller_route=dict(workflow=CALLER_WORKFLOW, profile=SELECTION,
                    source_sha=source, fragment_sha256=files[ROUTE_KEY]))


def require_checkout(env):
    run, attempt = env.get("GITHUB_RUN_ID", ""), env.get("GITHUB_RUN_ATTEMPT", "")
    if (os.name != "nt" or env.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted"
            or not re.fullmatch("[1-9][0-9]*", run) or not re.fullmatch("[1-9][0-9]*", attempt)):
        raise ValueError("draft reference requires a registered self-hosted Windows run")
    name = f"glimmer-draft-src-{run}-{attempt}"
    expected = Path(env["GITHUB_WORKSPACE"]).resolve() / name
    if (env.get("GLIMMER_DRAFT_CWD") != name or expected.is_symlink()
            or getattr(expected, "is_junction", lambda: False)() or expected.resolve(strict=True) != expected
            or ROOT.resolve(strict=True) != expected or Path.cwd().resolve(strict=True) != expected):
        raise ValueError("draft reference needs its isolated run-attempt checkout")
    return int(run), int(attempt)


def run(document):
    from scripts.ci import glimmer_draft_reference_artifact as artifact
    source, request = document["source"]["revision"], document["request"]
    require_manual(os.environ, request, source)
    run_id, attempt = require_checkout(os.environ)
    if os.environ.get("GLIMMER_DRAFT_PLAN_SHA256") != fmt.sha(canonical(document)):
        raise ValueError("draft reference plan changed across workflow jobs")
    root = Path(os.environ["RUNNER_TEMP"])
    work = root / f"glimmer-draft-work-{run_id}-{attempt}"
    out = root / f"glimmer-draft-reference-{run_id}-{attempt}"
    report = root / f"glimmer-draft-diagnostic-{run_id}-{attempt}" / "unaccepted.json"
    work.mkdir()
    out.mkdir()
    coordinate = f"{source}/{run_id}/{attempt}"
    try:
        write(work / "plan.json", document)
        write(work / "policy.json", document["policy"])
        target, draft = quant.stage(document["target"]), quant.stage(document["draft"])
        fmt.check_draft_headers(draft, document["draft"])
        env = offline_environment()
        for name in ("HF_TOKEN_PATH", "HF_HOME", "HF_MODULES_CACHE", "HF_HUB_CACHE", "PYTORCH_NO_CUDA_MEMORY_CACHING",
                     "PYTORCH_CUDA_ALLOC_CONF", "TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"):
            env.pop(name, None)
        env.update(PYTORCH_ALLOC_CONF="backend:native", CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0")
        command = [sys.executable, "-I", str(ROOT / SCRIPT), str(work / "plan.json"), str(target), str(draft), str(out)]
        supervision = guarded(command, BACKEND, load_policy(work / "policy.json"), work, env, label="reference")
        device = artifact.read_json(out / "device.json")
        for snapshot, model in ((target, document["target"]), (draft, document["draft"])):
            quant.verify_source_bytes(snapshot, model, runner_hub_cache({}).resolve())
        if plan(request, source) != document:
            raise ValueError("draft reference source or plan changed during execution")
        receipt = dict(source_sha=source, run_id=run_id, run_attempt=attempt, request=request,
                       reference_files=document["reference_files"], caller_route=document["caller_route"],
                       manifest_sha256=digest(out / "manifest.json"), policy=document["policy"], supervision=supervision,
                       device=device, target=document["target"], draft=document["draft"])
        write(out / "receipt.json", receipt)
        artifact.verify_directory(out, source, run_id, attempt, request)
    except SupervisionError as error:
        write_unaccepted_record(report, kind=SELECTION, error=error, coordinate=coordinate)
        raise
    except Exception as error:
        report.parent.mkdir(parents=True, exist_ok=True)
        write(report, dict(accepted=False, kind=SELECTION, coordinate=coordinate, failure=type(error).__name__))
        report.with_suffix(".json.sha256").write_text(f"{digest(report)}  {report.name}\n", encoding="utf-8")
        raise
    finally:
        for path in work.glob("reference.*.log"):
            print(path.read_text(encoding="utf-8", errors="replace")[-8000:])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", required=True, choices=["MODEL_PROOF_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    request = json.loads(os.environ[args.request_env])
    require_manual(os.environ, request, args.expected_sha)
    document = plan(request, args.expected_sha)
    if args.plan:
        print(json.dumps(document, allow_nan=False))
    else:
        run(document)
