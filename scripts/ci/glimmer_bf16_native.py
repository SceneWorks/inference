"""Grade the standalone Glimmer BF16 native proofs with v2 limits (SW-7687).

The sealed model-proof runner executes unchanged. This manual controller binds
it to the v2 limits, keeps every observed row and seals both in its own receipt.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.ci import glimmer_app_build as app_build, glimmer_native as base, glimmer_native_misses as misses
from scripts.ci import glimmer_reference_artifact as bf16, glimmer_variants_artifact as variants
from scripts.ci import model_inference_proofs as native
from scripts.ci.sensenova_loop_assets import digest, write
from scripts.media_campaign_supervisor import canonical

KIND = "bf16"
SELECTION = base.selection(KIND)
RUNNER = "scripts/ci/model_inference_proofs.py"
SOURCES = (*app_build.SOURCES, "scripts/ci/glimmer_bf16_native.py", base.workflow(KIND), "scripts/ci/glimmer_native.py",
           "scripts/ci/glimmer_native_misses.py", RUNNER, "scripts/ci/model-inference-proofs.json",
           "crates/llm/test-support/glimmer_reference.rs", "rust-toolchain.toml", "Cargo.lock")
FIELDS = {"selection", "source_sha", "backend", "policy", "bf16_reference", variants.FIELD}
CV_LABEL = native.NAX_ROUTES["nax-cv-validation"]["labels"][-1]
READER = "llm::test-support::glimmer_reference::Reference::load/reference"


def proof_request(request, source):
    """The request the unchanged runner receives. MLX uses its registered Mac route."""
    if (not isinstance(request, dict) or set(request) - {"configuration", "runner_label", app_build.FIELD} != FIELDS or request["selection"] != SELECTION
            or request["source_sha"] != source or request["backend"] not in list(bf16.PROOFS)):
        raise ValueError("standalone BF16 grading requires an exact source, backend, policy, reference and v2 limits")
    variants.requested(request)
    backend = request["backend"]
    if "runner_label" in request and (backend != "mlx" or request["runner_label"] != CV_LABEL):
        raise ValueError("only an MLX proof may add the registered validation runner label")
    if app_build.requested(request) is not None and (backend != "mlx" or request.get("configuration") != "resident_decoder"):
        raise ValueError("only the resident MLX proof may take the kernels of an older Mac")
    value = dict(selection=bf16.PROOFS[backend], policy=request["policy"], runner="nax" if backend == "mlx" else "hosted",
                 glimmer_reference=request["bf16_reference"])
    if "configuration" in request:
        value["configuration"] = request["configuration"]
    return native.request(json.dumps(value), backend)


def selected(document):
    proof = document["proof"]
    return native.select(native.load_registry(), proof["selection"], document["request"]["backend"], proof.get("configuration"))


def plan_for_source(request, source):
    """Metadata only. The release replay rebuilds it for a verified revision and tree."""
    revision = source["revision"]
    proof = proof_request(request, revision)
    bf16.verify_ancestry(request["bf16_reference"]["source_sha"], revision)
    paths = (*SOURCES, *variants.plan_sources(request, revision))
    route = base.caller_fragment(KIND, (ROOT / base.CALLER).read_text(encoding="utf-8"))
    labels = native.NAX_ROUTES["nax"]["labels"] if request["backend"] == "mlx" else native.RUNNERS["candle-cuda"]
    document = dict(schema=SELECTION + "-plan-v1", source=source, request=request, proof=proof,
                    runner=labels + [request["runner_label"]] if "runner_label" in request else labels,
                    files={name: digest(ROOT / name) for name in paths},
                    caller_route_sha256=hashlib.sha256(canonical(route)).hexdigest())
    row, = selected(document)
    return document | dict(binding=native.identity(row), proof_source_sha256=digest(ROOT / row["source"]))


def plan(request, expected):
    """The hosted job and the native job derive the same document from the checkout."""
    base.require_caller(KIND, os.environ, request, expected)
    return plan_for_source(request, native.repository_identity(expected))


@contextmanager
def reference_environment(folder, receipt):
    """Point the runner's evidence check at an already verified reference."""
    changes = dict(GLIMMER_REFERENCE_DIR=str(folder), GLIMMER_RECEIPT_SHA256=receipt)
    previous = {name: os.environ.get(name) for name in changes}
    try:
        os.environ.update(changes)
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_proof(document, output, **changes):
    """Call the sealed runner through its own command line, without the Actions token."""
    env = {key: value for key, value in os.environ.items() if key != "GH_TOKEN"}
    env |= dict(MODEL_PROOF_REQUEST=json.dumps(document["proof"]), **changes)
    return subprocess.run([sys.executable, "-I", str(ROOT / RUNNER), "--backend", document["request"]["backend"],
                           "--request-env", "MODEL_PROOF_REQUEST", "--expected-sha", document["source"]["revision"],
                           "--output", str(output)], cwd=ROOT, env=env).returncode


def references(document):
    """The sealed reference that the workflow already fetched and verified for the runner."""
    receipt = bf16.native_binding(document["proof"], document["source"]["revision"])["receipt_sha256"]
    return dict(bf16=(document["request"]["bf16_reference"], Path(os.environ["GLIMMER_REFERENCE_DIR"]), receipt))


def fetch_limits(document, root, sealed):
    return variants.fetch(document["request"][variants.FIELD], root, "bf16", "bf16", "native-bf16kv", sealed,
                          document["source"]["revision"])


def matrix_files(limits):
    return {f"{label}.native.f32le": matrix["shape"] for label, matrix in variants.matrices(limits["request"]).items()}


def record_rows(document, rows, sealed, limits):
    """Bind the raw rows. A proof that stopped early names the matrices it never completed."""
    shapes = matrix_files(limits)
    if not {path.name for path in rows.iterdir()} <= shapes.keys():
        raise ValueError("unexpected native matrix")
    for name, shape in shapes.items():
        if (rows / name).exists() and (rows / name).stat().st_size != 4 * math.prod(shape):
            (rows / name).unlink()  # An interrupted write.
    kept = [name for name in shapes if (rows / name).exists()]
    write(rows / "native.json", child_record(document, rows, sealed, limits, kept))


def child_record(document, rows, sealed, limits, kept):
    shapes = matrix_files(limits)
    return dict(schema=SELECTION + "-rows-v1", request=document["request"], source=document["source"],
                plan_sha256=hashlib.sha256(canonical(document)).hexdigest(), bf16_receipt_sha256=sealed["bf16"][2],
                limits_receipt_sha256=limits["receipt_sha256"], generation=None,
                missing=[name for name in shapes if name not in kept],
                rows={name: dict(shape=shapes[name], sha256=digest(rows / name)) for name in kept})


def grade(document, rows, sealed, limits):
    """Both outcomes for all eleven cases. The v2 limits decide; every v1 miss is still listed."""
    variants.require_bound(document["request"], limits)
    variants.recheck(limits)
    record = misses.quant.read_json(rows / "native.json")
    if record["missing"]:
        raise ValueError("the native proof did not complete every matrix: " + ", ".join(record["missing"]))
    if record != child_record(document, rows, sealed, limits, list(matrix_files(limits))):
        raise ValueError("native rows, plan, reference or limits differ from their record")
    folder = sealed["bf16"][1]
    versions = {label: variants.native_rows(limits, label, rows / f"{label}.native.f32le", folder, {}, None)["versions"]
                for label in variants.matrices(limits["request"])}
    return dict(rejected=variants.require_native(versions), comparisons=versions, misses=misses.bf16_rows(rows, folder, limits))


def verify_proof(document, proof, sealed, limits):
    """The runner's own evidence check, then proof that its test read exactly these two artifacts."""
    revision, rows = document["source"]["revision"], selected(document)
    with reference_environment(*sealed["bf16"][1:]):
        result = native.verify_artifacts(proof, proof.parent, document["proof"], revision, rows, document["request"]["backend"])
    if result["accepted_model_run"] is not True:
        raise ValueError("the unchanged proof runner rejected the native run")
    receipt = misses.quant.read_json(proof / "receipt.json")
    app_build.verify_case(proof, rows[0], receipt, app_build.requested(document["request"]))
    case, = receipt["cases"]
    bound = [{item["provenance"].get("sha256") for item in entry["items"]} for entry in case["actual_inputs"]
             if entry["reader"] == READER]
    # One load for the synthetic cases and one for the publisher checkpoint.
    if len(bound) != 2 or any(not {sealed["bf16"][2], limits["receipt_sha256"]} <= digests for digests in bound):
        raise ValueError("the native test did not read both the sealed reference and the v2 limits")


def tree(out):
    """Every regular file of the artifact. Links are refused."""
    files = {}
    for path in sorted(out.rglob("*")):
        if native.linked(path) or not path.is_dir() and (not path.is_file() or path.stat().st_nlink != 1):
            raise ValueError("unsafe BF16 proof entry")
        if path.is_file():
            files[path.relative_to(out).as_posix()] = path
    if sum(path.stat().st_size for path in files.values()) > misses.MAX_BYTES[SELECTION] + misses.MAX_METADATA:
        raise ValueError("oversized BF16 proof artifact")
    return files


def receipt_for(out, document, sealed, limits, run, attempt):
    """Recompute the whole receipt from the published bytes."""
    if (out / "plan.json").read_bytes() != canonical(document):
        raise ValueError("BF16 proof plan changed")
    result = grade(document, out / "rows", sealed, limits)
    verify_proof(document, out / "proof", sealed, limits)
    files = {name: digest(path) for name, path in tree(out).items() if name != "receipt.json"}
    return json.loads(json.dumps(dict(
        schema=SELECTION + "-receipt-v1", accepted=True, source=document["source"], request=document["request"],
        plan_sha256=files["plan.json"], run_id=run, run_attempt=attempt, bf16_receipt_sha256=sealed["bf16"][2],
        limits_receipt_sha256=limits["receipt_sha256"], proof_receipt_sha256=files["proof/receipt.json"], **result,
        files=files), allow_nan=False))


def fetch(coordinate, root, source, backend, architecture=None):
    """Transfer one accepted proof and replay it with both of its references."""
    out, reference = root / "native", root / "reference"
    if misses.download(coordinate, out) != (SELECTION, True, []):
        raise ValueError("not exactly one accepted standalone BF16 proof")
    receipt = misses.quant.read_json(out / "receipt.json")
    document = plan_for_source(receipt["request"], source)
    if document["request"]["backend"] != backend:
        raise ValueError("wrong standalone BF16 backend")
    if app_build.requested(document["request"]) != architecture:
        raise ValueError("a run with the kernels of an older Mac and a normal one cannot replace each other")
    target = document["request"]["bf16_reference"]
    sealed = dict(bf16=(target, reference, bf16.fetch(target, reference)))
    limits = fetch_limits(document, root / "limits", sealed)
    if canonical(receipt) != canonical(receipt_for(out, document, sealed, limits, coordinate["run_id"], coordinate["run_attempt"])):
        raise ValueError("BF16 proof receipt differs from its published evidence")
    return digest(out / "receipt.json"), out / "proof", selected(document)


def execute(document):
    base.require_caller(KIND, os.environ, document["request"], document["source"]["revision"])
    run, attempt = base.require_checkout(KIND, document, os.environ)
    if os.environ.get("GLIMMER_BF16_NATIVE_PLAN_SHA256") != hashlib.sha256(canonical(document)).hexdigest():
        raise ValueError("native plan differs from hosted metadata plan")
    root = Path(os.environ["RUNNER_TEMP"])
    out, work = (native.owned_output(root / f"{SELECTION}{part}-{run}-{attempt}", root) for part in ("", "-work"))
    rows, evidence, limits = out / "rows", root / f"{SELECTION}-proof-{run}-{attempt}", None
    rows.mkdir()
    try:
        sealed = references(document)
        limits = fetch_limits(document, work / "limits", sealed)
        (out / "plan.json").write_bytes(canonical(document))
        code = run_proof(document, evidence, GLIMMER_LIMITS_V2_DIR=str(limits["root"]),
                         GLIMMER_LIMITS_V2_RECEIPT_SHA256=limits["receipt_sha256"], GLIMMER_BF16_ROWS_DIR=str(rows),
                         **app_build.older_environment(app_build.requested(document["request"])))
        record_rows(document, rows, sealed, limits)
        # Grade first, so a limit miss is the reported reason rather than the runner's exit code.
        grade(document, rows, sealed, limits)
        if code:  # The runner can fail after it wrote an accepted receipt, so the receipt alone is not enough.
            raise ValueError("the unchanged proof runner rejected the native run")
        shutil.copytree(evidence, out / "proof")
        receipt = receipt_for(out, document, sealed, limits, run, attempt)
        write(out / "receipt.json", receipt)
        summarize(f"## Accepted with v2 limits\n\nv1 rejects {len(receipt['rejected']['v1'])} of "
                  f"{len(receipt['comparisons'])} matrices; {len(receipt['misses'])} rows miss v1.")
    except Exception as error:
        folder = root / f"{SELECTION}-diagnostic-{run}-{attempt}"
        if (rows / "native.json").exists():
            misses.explain(error, lambda: misses.bf16_rows(rows, sealed["bf16"][1], limits))
        misses.retain(error, folder, rows, document, run, attempt)
        keep_evidence(error, evidence, folder, document, sealed["bf16"] if limits else None)
        summarize(f"## Rejected\n\n{error}\n\nMissed rows: {len(getattr(error, 'limit_misses', []))}")
        raise


def keep_evidence(error, evidence, folder, document, sealed):
    """Publish the runner's logs of a rejected run when they pass its own check. Never masks the rejection."""
    folder.mkdir(parents=True, exist_ok=True)
    kept = None
    if evidence.exists():
        try:
            with reference_environment(*sealed[1:]):
                native.verify_artifacts(evidence, evidence.parent, document["proof"], document["source"]["revision"],
                                        selected(document), document["request"]["backend"])
            shutil.copytree(evidence, folder / "proof")
            kept = True
        except Exception as problem:
            kept = f"{type(problem).__name__}: {problem}"
            error.add_note(f"Runner evidence not retained: {kept}")
    write(folder / "unaccepted.json", dict(accepted=False, source=document["source"], failure=f"{type(error).__name__}: {error}",
                                           runner_evidence=kept))


def summarize(text):
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write(text + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request-env", required=True, choices=["GLIMMER_BF16_NATIVE_REQUEST"])
    parser.add_argument("--expected-sha", required=True)
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--plan", action="store_true")
    phase.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    planned = plan(json.loads(os.environ[args.request_env]), args.expected_sha)
    if args.execute:
        execute(planned)
    else:
        print(json.dumps(planned, allow_nan=False))
