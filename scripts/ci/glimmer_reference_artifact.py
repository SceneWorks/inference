"""Validate and transfer only an explicitly identified, source-bound Glimmer reference."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROOFS = {
    "mlx": "mlx-llm/mlx_llm/provider::glimmer_proof::bf16_native_reference_and_generation",
    "candle-cuda": "candle-llm/candle_llm/provider::glimmer::tests::glimmer_bf16_cuda_reference",
}
MAX_BYTES = 192 * 1024**2
WORKFLOW = ".github/workflows/model-inference-proofs.yml"


def validate_request(value, backend):
    ref = value.get("glimmer_reference")
    if value["selection"] != PROOFS.get(backend):
        if "glimmer_reference" in value:
            raise ValueError("a reference is valid only for an exact Glimmer case")
        return
    keys = {"run_id", "run_attempt", "artifact_id", "artifact_sha256", "source_sha"}
    if (not isinstance(ref, dict) or ref.keys() != keys
            or any(type(ref[k]) is not int or not 0 < ref[k] < 2**63 for k in ("run_id", "run_attempt", "artifact_id"))
            or not isinstance(ref["artifact_sha256"], str) or not re.fullmatch("[0-9a-f]{64}", ref["artifact_sha256"])
            or not isinstance(ref["source_sha"], str) or not re.fullmatch("[0-9a-f]{40}", ref["source_sha"])
            or backend == "mlx" and value.get("runner") != "nax"):
        raise ValueError("Glimmer needs a pinned reference run, attempt, artifact ID, digest and source revision")


def check_slots(rows, slots):
    from scripts.ci.glimmer_reference import closure
    model = closure()[1]
    required = {"GLIMMER_BF16_DIR": dict(repository=model["repo"], revision=model["revision"], subfolder="")}
    if len(rows) != 1 or slots != required or "GLIMMER_REFERENCE_DIR" not in rows[0]["required_environment"]:
        raise ValueError("Glimmer requires the pinned complete snapshot and independent artifact")


def native_binding(value, native):
    ref = value["glimmer_reference"]
    root = Path(os.environ["GLIMMER_REFERENCE_DIR"])
    receipt = verify_directory(root, ref["source_sha"], ref["run_id"], ref["run_attempt"])
    if receipt != os.environ["GLIMMER_RECEIPT_SHA256"]:
        raise ValueError("Glimmer receipt changed since artifact transfer")
    return dict(**ref, native_sha=native, receipt_sha256=receipt)


def verify_ancestry(source, native):
    from scripts.ci.glimmer_reference import CLOSURE, MODEL_FILES, closure, pinned_build
    if not re.fullmatch("[0-9a-f]{40}", native):
        raise ValueError("native source must be an exact revision")
    if source != native:
        # The hosted metadata job and native job both check the actual Git objects.
        # Restrict reuse to an ancestor with identical reference code and fixtures.
        subprocess.run(["git", "merge-base", "--is-ancestor", source, native], cwd=ROOT, check=True)
        subprocess.run(["git", "diff", "--exit-code", "--quiet", source, native, "--", *CLOSURE],
                       cwd=ROOT, check=True)
        old = subprocess.check_output(["git", "show", f"{source}:{MODEL_FILES}"], cwd=ROOT)
        if pinned_build(json.loads(old)) != closure()[1]:
            raise ValueError("the reference checkpoint changed")


def inventory():
    from scripts.ci.glimmer_reference import DATA
    entries = {"receipt.json", "device.json", "tiny/model.safetensors", "tiny/config.json"}
    for prefix, filename in [("", "reference_inputs.json"), ("tiny/", "reference_tiny_inputs.json")]:
        entries.add(prefix + "manifest.json")
        for case in json.loads((ROOT / DATA / filename).read_bytes()):
            for key in (["logits", "projection"] if case["media"] else ["logits"]):
                for dtype in ["bf16", "fp32"]:
                    entries.add(f"{prefix}{case['name']}.{key}.{dtype}.f32le")
    return entries


def verify_directory(root, source, run_id, attempt):
    from scripts.ci.glimmer_reference import DATA, POLICY, SCRIPT, closure, digest, verify_execution
    files, model = closure()
    actual = set()
    size = 0
    for path in root.rglob("*"):
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError("linked reference entry")
        if path == root / "tiny" and path.is_dir():
            continue
        if not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError("unsafe reference entry")
        actual.add(path.relative_to(root).as_posix())
        size += path.stat().st_size
    if actual != inventory() or size > MAX_BYTES:
        raise ValueError("unexpected or incomplete reference artifact")
    receipt = json.loads((root / "receipt.json").read_bytes())
    if ((receipt["source_sha"], receipt["run_id"], receipt["run_attempt"]) != (source, run_id, attempt)
            or receipt["reference_files"] != files or receipt["policy"] != POLICY
            or receipt["device"] != json.loads((root / "device.json").read_bytes())):
        raise ValueError("reference receipt source, device or run mismatch")
    verify_execution(receipt["device"], receipt["supervision"])
    for tiny, folder, filename in [(False, root, "reference_inputs.json"),
                                   (True, root / "tiny", "reference_tiny_inputs.json")]:
        path = folder / "manifest.json"
        if digest(path) != receipt["tiny_manifest_sha256" if tiny else "manifest_sha256"]:
            raise ValueError("manifest digest mismatch")
        manifest = json.loads(path.read_bytes())
        conditions = manifest["conditions"]
        if (manifest["schema"] != "glimmer-reference-v1" or conditions["source_sha"] != source
                or conditions["reference_script_sha256"] != files[SCRIPT]
                or conditions["device_uuid"] != POLICY["cudaDeviceUuid"]
                or manifest["sources"]["inputs_sha256"] != files[DATA + filename]):
            raise ValueError("incorrect reference conditions")
        if tiny:
            hashes = {name: digest(folder / name) for name in ["config.json", "model.safetensors"]}
            model = dict(repo="synthetic", revision=hashes["config.json"], sha256=hashes)
        if manifest["model"] != model:
            raise ValueError("unmatched reference checkpoint")
        inputs = json.loads((ROOT / DATA / filename).read_bytes())
        for row, case in zip(manifest["cases"], inputs, strict=True):
            if any(row[key] != val for key, val in case.items()):
                raise ValueError("incorrect frozen reference case")
            for kind in (["logits", "projection"] if case["media"] else ["logits"]):
                data = row[kind]
                shape = ([1 + len(case["forced_ids"]), 256 if tiny else 202048] if kind == "logits" else
                         [sum(b-a for item in case["media"] for a, b in item["token_ranges"]), 96 if tiny else 6656])
                if data["shape"] != shape or data["dtype"] != "f32le":
                    raise ValueError("incorrect reference tensor dimensions")
                for precision, entry in [("bf16", data), ("fp32", data["fp32"])]:
                    name = f"{case['name']}.{kind}.{precision}.f32le"
                    if (entry["file"] != name or (folder / name).stat().st_size != 4 * shape[0] * shape[1]
                            or digest(folder / name) != entry["sha256"]):
                        raise ValueError(f"reference tensor digest/size mismatch: {name}")
    return digest(root / "receipt.json")


def api(suffix, *, archive=False):
    request = urllib.request.Request("https://api.github.com/repos/SceneWorks/inference/actions/" + suffix)
    # Do not send the Actions token on the signed archive redirect.
    request.add_unredirected_header("Authorization", "Bearer " + os.environ["GH_TOKEN"])
    cap = MAX_BYTES if archive else 1024**2
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read(cap+1)
    if len(data) > cap:
        raise ValueError("oversized reference transfer")
    return data if archive else json.loads(data)


def fetch(ref, root):
    run_id, attempt = ref["run_id"], ref["run_attempt"]
    source, artifact = ref["source_sha"], ref["artifact_id"]
    run = api(f"runs/{run_id}/attempts/{attempt}")
    item = api(f"artifacts/{artifact}")
    if ((run["id"], run["run_attempt"], run["head_sha"], run["event"], run["path"],
         run["status"], run["conclusion"]) != (run_id, attempt, source, "workflow_dispatch", WORKFLOW,
                                             "completed", "success")
            or run["head_repository"]["full_name"].lower() != "sceneworks/inference"
            or item["id"] != artifact or item["expired"] is not False
            or item["name"] != f"glimmer-reference-{source}-{run_id}-{attempt}"
            or item["workflow_run"]["id"] != run_id or item["workflow_run"]["head_sha"] != source
            or item["digest"] != "sha256:" + ref["artifact_sha256"]):
        raise ValueError("artifact does not belong to the requested successful manual reference run")
    data = api(f"artifacts/{artifact}/zip", archive=True)
    if hashlib.sha256(data).hexdigest() != ref["artifact_sha256"]:
        raise ValueError("Actions reference archive digest mismatch")
    root.mkdir()
    (root / "tiny").mkdir()
    expected = inventory()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        items = archive.infolist()
        if (len(items) != len(expected) or set(archive.namelist()) != expected
                or sum(item.file_size for item in items) > MAX_BYTES):
            raise ValueError("unexpected reference archive contents")
        for member in items:
            (root / member.filename).write_bytes(archive.read(member))
    return verify_directory(root, source, run_id, attempt)


if __name__ == "__main__":
    from scripts.ci.model_inference_proofs import request, repository_identity
    from scripts.ci.stage_pinned_hub_snapshots import resolve_hub_root
    from scripts.release.ensure_model_snapshot import runner_hub_cache
    env = os.environ
    if env["GITHUB_EVENT_NAME"] != "workflow_dispatch" or env["GITHUB_REPOSITORY"].lower() != "sceneworks/inference":
        raise ValueError("requires a manual SceneWorks inference proof")
    value = request(env["MODEL_PROOF_REQUEST"], env["MODEL_PROOF_BACKEND"])
    ref = value["glimmer_reference"]
    native = repository_identity(env["GITHUB_SHA"])["revision"]
    verify_ancestry(ref["source_sha"], native)
    if resolve_hub_root(env).resolve() != runner_hub_cache({}).resolve():
        raise ValueError("Glimmer requires the fleet model hub")
    root = Path(env["RUNNER_TEMP"]) / f"glimmer-input-{env['GITHUB_RUN_ID']}-{env['GITHUB_RUN_ATTEMPT']}"
    receipt = fetch(ref, root)
    with open(env["GITHUB_ENV"], "a", encoding="utf-8") as output:
        print(f"GLIMMER_REFERENCE_DIR={root}", file=output)
        print(f"GLIMMER_RECEIPT_SHA256={receipt}", file=output)
