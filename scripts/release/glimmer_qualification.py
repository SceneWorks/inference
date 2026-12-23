"""Bind published Glimmer combinations to successful, content-verified native measurements."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

from scripts.ci import glimmer_reference_artifact as actions
from scripts.ci import glimmer_quant_reference_artifact as oracle
from scripts.release.glimmer_q8 import unique
from scripts.release.glimmer_release import DRAFTS, OFFICIAL, files_by_name, formats, require

REAL = ".github/workflows/real-weights.yml"
METRICS = {"resident", "optimized"}
DEVICES = {"mlx": "mlx-metal", "candle-cuda": "candle-cuda"}
CAPABILITIES = ["image", "video", "atem", "continuation", "always_on_reasoning"]
ORIGINAL = "native-bf16kv"


def coordinate(link):
    """Same immutable coordinates as the two independent numerical proof stages."""
    require(isinstance(link, dict) and isinstance(link.get("receipt_sha256"), str)
            and re.fullmatch("[a-f0-9]{64}", link["receipt_sha256"]), "missing receipt seal")
    ref = {k: v for k, v in link.items() if k != "receipt_sha256"}
    actions.validate_request({"selection": actions.PROOFS["candle-cuda"], "glimmer_reference": ref}, "candle-cuda")


def check_revision(sha, backend):
    # An observation predates the commit recording its coordinates. Require
    # ancestry and identical deployed sources, never transfer across a repin.
    platform = "macos" if backend == "mlx" else "cuda"
    engine = "mlx" if backend == "mlx" else "candle"
    paths = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo", "vendor",
             "crates/contracts/core-llm", f"crates/llm/{engine}-llm", "crates/llm/testdata/glimmer",
             f"crates/layers/{engine}-layers", "crates/kernels", f"crates/bundles/runtime-{platform}",
             "crates/bundles/runtime-catalog", OFFICIAL, DRAFTS]
    subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], cwd=formats.ROOT, check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", sha, "HEAD", "--", *paths],
                   cwd=formats.ROOT, check=True)


def artifact(link, workflow, prefix, receipt_name, raw=()):
    source, run, attempt, aid = (link[k] for k in ("source_sha", "run_id", "run_attempt", "artifact_id"))
    job = actions.api(f"runs/{run}/attempts/{attempt}")
    item = actions.api(f"artifacts/{aid}")
    require((job["id"], job["run_attempt"], job["head_sha"], job["event"], job["path"],
             job["status"], job["conclusion"]) ==
            (run, attempt, source, "workflow_dispatch", workflow, "completed", "success")
            and job["head_repository"]["full_name"].lower() == "sceneworks/inference"
            and item["id"] == aid and item["expired"] is False
            and item["name"] == f"{prefix}-{run}-{attempt}"
            and item["workflow_run"]["id"] == run and item["workflow_run"]["head_sha"] == source
            and item["digest"] == "sha256:" + link["artifact_sha256"],
            "not the exact successful Glimmer artifact")
    data = actions.api(f"artifacts/{aid}/zip", archive=True)
    require(hashlib.sha256(data).hexdigest() == link["artifact_sha256"], "Actions ZIP digest mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        # Only read named entries, never extract a path supplied by the archive.
        names = (receipt_name, *raw)
        require(len(set(archive.namelist())) == len(archive.namelist()) and set(names) <= set(archive.namelist())
                and sum(archive.getinfo(n).file_size for n in names) <= actions.MAX_BYTES,
                "missing, repeated or oversized evidence member")
        content = archive.read(receipt_name)
        require(hashlib.sha256(content).hexdigest() == link["receipt_sha256"], "receipt digest mismatch")
        return json.loads(content, object_pairs_hook=unique), {n: archive.read(n) for n in raw}


def memory_receipt(link, row, build, draft):
    # SW-7636 owns the raw schema and replay. Do not accept a summary alone.
    from scripts.release import glimmer_memory as memory
    source = link["source_sha"]
    prefix = f'glimmer-memory-{row["backend"]}-{row["build"]}-{source}'
    raw = ["plan.json"] + [f"{endpoint}/{name}.json" for endpoint in METRICS
                          for name in ("request", "scenario", "run", "record", "policy")]
    receipt, members = artifact(link, memory.WORKFLOW, prefix, "glimmer-memory-receipt.json", raw)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for name, content in members.items():
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_bytes(content)
        require(memory.verify_pair(root) == receipt, "memory anchors differ from raw observations")
    require(receipt["evidence"] == "measured" and receipt["source_sha"] == source
            and receipt["backend"] == row["backend"] and receipt["build"] == row["build"]
            and receipt["base"]["revision"] == build["revision"]
            and (receipt["adapter"] or {}).get("digest") == row["adapter_digest"]
            and (receipt["draft"] or {}).get("revision") == (draft and draft["revision"])
            and receipt["endpoints"].keys() == METRICS
            and all(e["run_id"] == str(link["run_id"]) and e["run_attempt"] == str(link["run_attempt"])
                    for e in receipt["endpoints"].values()), "memory observation belongs to another configuration")


def native_receipt(link, row, build):
    source, backend = link["source_sha"], row["backend"]
    if row["build"] == "bf16":
        receipt, _ = artifact(link, actions.WORKFLOW, f"model-proof-{source}-{backend}", "receipt.json")
        case, = receipt["cases"]
        require(receipt["accepted"] is True and receipt["source"]["revision"] == source
                and receipt["request_selection"] == case["binding"] == actions.PROOFS[backend]
                and receipt["glimmer_reference"]["native_sha"] == source and case["accepted"] is True
                and case["body_proof_accepted"] is True and case["physical_execution"]["post_execution_verified"] is True
                and case["actual_devices"] == [DEVICES[backend]], "missing native BF16 acceptance")
        return
    # SW-7634 authenticates the independent matrices during the original native
    # run. Reuse its successful receipt and validators without running a model.
    from scripts.ci import glimmer_quant_native as native
    receipt, _ = artifact(link, native.CALLER, f"glimmer-quant-native-{source}", "receipt.json")
    request, result = receipt["request"], receipt["result"]
    proof, policy = native.exact_request(request, source)
    require(receipt["schema"] == "glimmer-quant-native-receipt-v1" and receipt["accepted"] is True
            and receipt["source"]["revision"] == source
            and all(receipt[k] == link[k] for k in ("run_id", "run_attempt"))
            and all(request[k] == row[k] for k in ("build", "backend", "mode"))
            and receipt["model"]["repo"] == build["repository"] and receipt["model"]["revision"] == build["revision"]
            and receipt["proof"] == proof and receipt["policy"] == policy
            and receipt["execution"]["actual_devices"] == [DEVICES[backend]]
            and [c["name"] for c in result["cases"]] == [c["name"] for c in oracle.cases()]
            and (not row["build"].endswith("_q8") or result["bf16_fidelity_decision"]["passed"] is True),
            "missing exact packed provider acceptance")
    native.verify_runtime(receipt, result["runtime"], result["generation"])
    native.verify_supervision(receipt, receipt["supervision"], receipt["body_argv"])


def combination_receipt(kind, link, row, build, draft):
    # Explicit interface for the adapter and drafter qualification producers.
    # Successful memory observations never grant either capability.
    source, backend = link["source_sha"], row["backend"]
    receipt, _ = artifact(link, REAL, f"glimmer-{kind}-{source}", "receipt.json")
    require(receipt["schema"] == f"glimmer-{kind}-receipt-v1" and receipt["accepted"] is True
            and all(receipt[k] == link[k] for k in ("source_sha", "run_id", "run_attempt"))
            and all(receipt[k] == row[k] for k in ("build", "backend", "mode", "adapter_digest"))
            and receipt["base_revision"] == build["revision"]
            and receipt["base_config_sha256"] == files_by_name(build["files"])["config.json"]["sha256"]
            and receipt["draft_revision"] == (draft and draft["revision"])
            and receipt["device"] == DEVICES[backend] and receipt["target_parity"] is True
            and receipt["cache_isolation"] is True and receipt["body_completed"] is True,
            f"missing native Glimmer {kind} acceptance")
    if kind == "adapter":
        require(receipt["exact_base_reference"] is True and receipt["peft_parity"] is True
                and receipt["bf16_transfer"] in ("refused", "qualified")
                and (receipt["bf16_transfer"] != "qualified" or receipt["transfer_parity"] is True),
                "missing separate exact-base and BF16 transfer decision")
    else:
        require(receipt["draft_parity"] is True and receipt["rollback"] is True, "missing draft parity")


def validate(doc, builds, assistants, *, online):
    """Validate every advertised row. Offline validation never grants qualification."""
    result = {}
    for row in doc["qualifications"]:
        require(set(row) == {"backend", "build", "mode", "draft", "adapter_digest", "capabilities", "proofs"},
                "invalid Glimmer release combination")
        backend, key = row["backend"], row["build"]
        require(backend in DEVICES and key in builds and (key != "nvfp4" or backend == "candle-cuda")
                and (not key.endswith("_q8") or key == backend.removesuffix("-cuda") + "_q8")
                and row["mode"] in formats.MODES.get(key, (ORIGINAL,)), "unsupported Glimmer backend, build or mode")
        origin = "bf16" if key.endswith("_q8") else key
        require(row["draft"] in (None, origin)
                and row["adapter_digest"] in (None, doc["adapters"][origin]["digest"]),
                "foreign Glimmer assistant or adapter")
        draft = assistants[origin] if row["draft"] else None
        optional = (["adapter"] if row["adapter_digest"] else []) + (["draft"] if draft else [])
        require(row["capabilities"] == CAPABILITIES + optional and row["proofs"].keys() == {"native", "memory", *optional},
                "missing qualification or unsupported capability")
        identity = (backend, key, row["mode"], row["draft"], row["adapter_digest"])
        require(identity not in result, "duplicate Glimmer qualification")
        for link in row["proofs"].values():
            coordinate(link)
        if online:
            for sha in {link["source_sha"] for link in row["proofs"].values()}:
                check_revision(sha, backend)
            native_receipt(row["proofs"]["native"], row, builds[key])
            memory_receipt(row["proofs"]["memory"], row, builds[key], draft)
            for kind in optional:
                combination_receipt(kind, row["proofs"][kind], row, builds[key], draft)
        result[identity] = row if online else None
    return result
