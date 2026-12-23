"""Bind published Glimmer combinations to successful, content-verified native measurements."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import sys
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci import glimmer_reference_artifact as actions
from scripts.ci import glimmer_quant_reference_artifact as oracle
from scripts.release.glimmer_q8 import unique
from scripts.release.glimmer_release import DRAFTS, OFFICIAL, SUPPLEMENT, file_sha, files_by_name, formats, inventory, require

REAL = ".github/workflows/real-weights.yml"
METRICS = {"resident", "optimized"}
DEVICES = {"mlx": "mlx-metal", "candle-cuda": "candle-cuda"}
CAPABILITIES = ["image", "video", "atem", "continuation", "always_on_reasoning"]
ORIGINAL = "native-bf16kv"


def coordinate(link, *, packed=False):
    """Same immutable coordinates as the two independent numerical proof stages."""
    require(isinstance(link, dict) and isinstance(link.get("receipt_sha256"), str)
            and re.fullmatch("[a-f0-9]{64}", link["receipt_sha256"]), "missing receipt seal")
    ref = dict(link)
    del ref["receipt_sha256"]
    if packed:
        require(isinstance(ref.pop("request", None), dict), "missing exact packed dispatch request")
    actions.validate_request({"selection": actions.PROOFS["candle-cuda"], "glimmer_reference": ref}, "candle-cuda")
    return ref


def check_revision(sha):
    # Freeze both the runtime and the producer, including the actual workflow,
    # resource guards, acceptance code and test fixtures. Release metadata can
    # record proof coordinates later without changing those inputs.
    paths = ["Cargo.toml", "Cargo.lock", "rust-toolchain.toml", ".cargo", "vendor", "crates",
             ".github", "scripts", "tests/fixtures", OFFICIAL, DRAFTS, SUPPLEMENT]
    subprocess.run(["git", "merge-base", "--is-ancestor", sha, "HEAD"], cwd=formats.ROOT, check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", sha, "HEAD", "--", *paths],
                   cwd=formats.ROOT, check=True)
    tree = subprocess.check_output(["git", "rev-parse", f"{sha}^{{tree}}"], cwd=formats.ROOT, text=True)
    return {"revision": sha, "tree": tree.strip()}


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
        include_receipt = raw is None
        if include_receipt:
            # The model proof verifier below checks all mandatory and optional
            # outputs. Never write an arbitrary archive-supplied path.
            raw = set(archive.namelist()) - {receipt_name}
            allowed = {"summary.md", "00000/result.json"} | {
                f"00000/{phase}.{suffix}" for phase in ("body", "discovery")
                for suffix in ("stdout.log", "stderr.log", "events.jsonl")}
            require(raw <= allowed, "foreign BF16 proof member")
        names = (receipt_name, *raw)
        require(len(set(archive.namelist())) == len(archive.namelist()) and set(names) <= set(archive.namelist())
                and sum(archive.getinfo(n).file_size for n in names) <= actions.MAX_BYTES,
                "missing, repeated or oversized evidence member")
        content = archive.read(receipt_name)
        require(hashlib.sha256(content).hexdigest() == link["receipt_sha256"], "receipt digest mismatch")
        members = {n: archive.read(n) for n in raw}
        if include_receipt:
            members[receipt_name] = content
        return json.loads(content, object_pairs_hook=unique), members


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


def bf16_receipt(link, backend, build, source, root):
    from scripts.ci import model_inference_proofs as native
    sha, selection = source["revision"], actions.PROOFS[backend]
    receipt, raw = artifact(link, actions.WORKFLOW, f"model-proof-{sha}-{backend}", "receipt.json", None)
    ref = dict(receipt["glimmer_reference"])
    reference_digest = ref.pop("receipt_sha256")
    require(ref.pop("native_sha") == sha and receipt["source"] == source, "wrong BF16 proof source")
    request = native.request(json.dumps(dict(selection=selection, policy=receipt["resource_policy"],
                                             runner="nax" if backend == "mlx" else "hosted",
                                             glimmer_reference=ref)), backend)
    actions.verify_ancestry(ref["source_sha"], sha)
    reference = root / "reference"
    require(actions.fetch(ref, reference) == reference_digest, "wrong BF16 numerical reference")
    out = root / "native"
    out.mkdir()
    (out / "00000").mkdir()
    for name, content in raw.items():
        (out / name).write_bytes(content)
    rows = native.select(native.load_registry(), selection, backend)
    overrides = {"GLIMMER_REFERENCE_DIR": str(reference), "GLIMMER_RECEIPT_SHA256": reference_digest}
    previous = {k: os.environ.get(k) for k in overrides}
    try:
        os.environ.update(overrides)
        result = native.verify_artifacts(out, root, request, sha, rows, backend)
    finally:
        for k, old in previous.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    case, = receipt["cases"]
    slot = case["hub_snapshots"]["GLIMMER_BF16_DIR"]
    require(result["accepted_model_run"] is True and case["actual_devices"] == [DEVICES[backend]]
            and case["source_file_sha256"] == file_sha(formats.ROOT / rows[0]["source"])
            and slot["status"] == "hub_content_verified"
            and all(slot[k] == build[k] for k in ("repository", "revision", "subfolder")),
            "missing native BF16 acceptance")


def native_receipt(link, row, build, source):
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        if row["build"] == "bf16":
            return bf16_receipt(link, row["backend"], build, source, root)
        from scripts.ci import glimmer_quant_native as native
        request = link["request"]
        require(all(request[k] == row[k] for k in ("build", "backend", "mode")),
                "wrong native packed proof selection")
        plan = native.plan_for_source(request, source)
        require(plan["model"]["repo"] == build["repository"] and plan["model"]["revision"] == build["revision"],
                "wrong packed proof base")
        bf16, quant = root / "bf16", root / "quant"
        actions.fetch(request["bf16_reference"], bf16)
        oracle.fetch(request["quant_reference"], quant, bf16, row["build"], row["mode"], source["revision"])
        digest = native.fetch(coordinate(link, packed=True), root / "native", plan, quant, bf16)
        require(digest == link["receipt_sha256"], "replayed native receipt digest differs")


def combination_replay(kind, link):
    # Only the producer knows the raw matrix and rollback member schema.
    # A summary cannot substitute for the producer's authenticated replay.
    require(kind in ("adapter", "draft"), "unknown native proof")
    try:
        producer = importlib.import_module(f"scripts.ci.glimmer_{kind}_native")
        fetch = producer.fetch_verified_receipt
    except (ModuleNotFoundError, AttributeError) as exc:
        raise ValueError(f"missing Glimmer {kind} native artifact verifier") from exc
    with tempfile.TemporaryDirectory() as temporary:
        out = Path(temporary) / "verified"
        receipt = fetch(coordinate(link), out)
        data = (out / "receipt.json").read_bytes()
        require(hashlib.sha256(data).hexdigest() == link["receipt_sha256"]
                and json.loads(data, object_pairs_hook=unique) == receipt, "native combination seal changed")
        return receipt


def combination_receipt(kind, link, row, build, draft):
    # Explicit interface for the adapter and drafter qualification producers.
    # Successful memory observations never grant either capability.
    source, backend = link["source_sha"], row["backend"]
    receipt = combination_replay(kind, link)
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
                and (receipt["bf16_transfer"] == "qualified"
                     or (row["build"] in ("int4", "nvfp4") and receipt["bf16_transfer"] == "refused"))
                and (receipt["bf16_transfer"] != "qualified" or receipt["transfer_parity"] is True),
                "missing separate exact-base and BF16 transfer decision")
    else:
        require(receipt["draft_parity"] is True and receipt["rollback"] is True, "missing draft parity")


def required_identities(doc):
    # Independent of rows supplied by the release. Q8 uses the explicitly
    # paired BF16 assistant and adapter. Neither QAD build can inherit them.
    for backend, q8 in (("mlx", "mlx_q8"), ("candle-cuda", "candle_q8")):
        for build in ["bf16", q8, "int4"] + (["nvfp4"] if backend == "candle-cuda" else []):
            origin = "bf16" if build == q8 else build
            for mode in formats.MODES.get(build, (ORIGINAL,)):
                for draft in (None, origin):
                    for adapter in (None, doc["adapters"][origin]["digest"]):
                        yield backend, build, mode, draft, adapter


def validate(doc, builds, assistants, *, online):
    """Validate every advertised row. Offline validation never grants qualification."""
    result = {}
    required = set(required_identities(doc))
    for row in doc["qualifications"]:
        require(set(row) == {"backend", "build", "mode", "draft", "adapter_digest", "capabilities", "proofs"},
                "invalid Glimmer release combination")
        backend, key = row["backend"], row["build"]
        identity = (backend, key, row["mode"], row["draft"], row["adapter_digest"])
        require(identity in required, "unsupported Glimmer release combination")
        draft = assistants[row["draft"]] if row["draft"] else None
        optional = (["adapter"] if row["adapter_digest"] else []) + (["draft"] if draft else [])
        require(row["capabilities"] == CAPABILITIES + optional and row["proofs"].keys() == {"native", "memory", *optional},
                "missing qualification or unsupported capability")
        require(identity not in result, "duplicate Glimmer qualification")
        for kind, link in row["proofs"].items():
            coordinate(link, packed=kind == "native" and key != "bf16")
        result[identity] = row if online else None
    if not online:
        return result
    require(result.keys() == required, f"unqualified Glimmer release, missing {len(required - result.keys())} combinations")
    sources = {sha: check_revision(sha) for sha in sorted({link["source_sha"] for row in result.values()
                                                         for link in row["proofs"].values()})}
    verified = set()
    for identity, row in result.items():
        backend, key, mode, tier, adapter = identity
        draft = assistants[tier] if tier else None
        for kind, link in row["proofs"].items():
            # Many modes share one measured weight pair and a single native
            # base comparison serves all adapter/draft variants of that mode.
            scope = ((backend, key, mode) if kind == "native" else
                     (backend, key, tier, adapter) if kind == "memory" else identity)
            proof = (kind, scope, json.dumps(link, sort_keys=True))
            if proof in verified:
                continue
            if kind == "native":
                native_receipt(link, row, builds[key], sources[link["source_sha"]])
            elif kind == "memory":
                memory_receipt(link, row, builds[key], draft)
            else:
                combination_receipt(kind, link, row, builds[key], draft)
            verified.add(proof)
    return result


def verify_release(expected):
    from scripts.ci.model_inference_proofs import repository_identity
    source = repository_identity(expected)
    doc, builds, assistants, _ = inventory(formats.ROOT)
    rows = validate(doc, builds, assistants, online=True)
    require(repository_identity(expected) == source, "release source changed during proof replay")
    return {"source": source, "verified_combinations": len(rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-sha", required=True)
    print(json.dumps(verify_release(parser.parse_args().expected_sha)))
