"""Replay the two Glimmer trainer qualifications without retrieving private native inputs."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

from scripts.ci import glimmer_native_training as native, glimmer_pass_rules_native as pass_rules
from scripts.ci import glimmer_mac, glimmer_training_contract as contract
from scripts.release import glimmer_qualification as gate
from scripts.release.glimmer_release import EVIDENCE, require

MODES = {"numerical", "supervised", "grpo"}


def serving_keys(doc, backend):
    return [(backend, "bf16", gate.ORIGINAL, None, adapter)
            for adapter in (None, doc["adapters"]["bf16"]["digest"])]


def select(doc, serving, *, complete):
    """Allow serving-only preparation, never partial evidence for a trainer."""
    rows = doc.get("training_qualifications")
    require(isinstance(rows, list), "missing Glimmer training inventory")
    selected = {}
    used = {link["artifact_id"] for row in serving.values() for link in row["proofs"].values()}
    for row in rows:
        require(isinstance(row, dict) and row.keys() == {"backend", "base", "reference_receipt_sha256", "proofs"}
                and row["backend"] in gate.DEVICES and row["backend"] not in selected
                and isinstance(row["proofs"], dict) and row["proofs"].keys() == MODES
                and native.canonical(row["base"]) == native.canonical(contract.contract()["base"]),
                "wrong, repeated or incomplete Glimmer training qualification")
        backend = row["backend"]
        native.bridge.exact_sha(row["reference_receipt_sha256"], 64)
        require(all(key in serving for key in serving_keys(doc, backend)),
                "missing standalone Glimmer BF16 base or adapter")
        sources = set()
        for link in row["proofs"].values():
            gate.coordinate(link)
            require(link["artifact_id"] not in used, "reused training artifact")
            used.add(link["artifact_id"])
            sources.add(link["source_sha"])
        require(len(sources) == 1, "mixed trainer source revisions")
        selected[backend] = row
    require(not complete or selected.keys() == gate.DEVICES.keys(), "unqualified native Glimmer trainers")
    return selected


def consumer_checkout(path, revision):
    """Read the exact public producer. Never build the consumer or pass the Actions credential."""
    native.bridge.exact_sha(revision)
    env = {k: v for k, v in os.environ.items() if k.upper() not in {"GITHUB_TOKEN", "GH_TOKEN"}}
    env["GIT_TERMINAL_PROMPT"] = "0"
    path.mkdir()
    for args in (["init", "-q"], ["remote", "add", "origin", native.bridge.DEVWORKS_URL],
                 ["fetch", "-q", "--depth=1", "--no-tags", "origin", revision],
                 ["-c", "core.autocrlf=false", "checkout", "-q", "--detach", revision]):
        subprocess.run(["git", *args], env=env, cwd=path, timeout=180, check=True)
    return path


def check_caller(link, plan):
    """The top-level caller also contains skipped jobs. Resolve every page of this attempt."""
    run, attempt = link["run_id"], link["run_attempt"]
    jobs = []
    while True:
        page = gate.actions.api(f"runs/{run}/attempts/{attempt}/jobs?per_page=50&page={len(jobs)//50+1}")
        jobs.extend(page["jobs"])
        if len(jobs) == page["total_count"]:
            break
        require(len(page["jobs"]) == 50 and len(jobs) < 1000, "incomplete training workflow history")
    job, = (job for job in jobs if job["name"].endswith("Native training and independent reference comparison"))
    steps = {step["name"] for step in job["steps"] if step["conclusion"] == "success"}
    name = "MLX" if plan["request"]["backend"] == "mlx" else "Candle CUDA"
    # A dispatch may ask for one particular Mac. The receipt does not say so, but the job's labels do.
    choices = (glimmer_mac.ANY, glimmer_mac.CV_VALIDATION) if name == "MLX" else (glimmer_mac.ANY,)
    require(job["head_sha"] == link["source_sha"] and job["run_id"] == run and job["run_attempt"] == attempt
            and job["conclusion"] == "success" and job["runner_id"] > 0
            and sorted(job["labels"]) in [sorted(glimmer_mac.labels(plan["runner"], choice)) for choice in choices]
            and {f"Execute exact {name} proof with independent oracle", "Publish verified status and digests only"} <= steps,
            "wrong native training caller, device or publish step")


def verify_pass_rules(result, request, bound):
    """A numerical proof that sealed v3 limits decided: both halves passed, under exactly those limits."""
    graded = result["pass_rules"]
    require(isinstance(graded, dict) and graded.keys() == {"training"} and bound is not None, "missing v3 training grade")
    row, limits = graded["training"], bound["training"]
    comparison = row["comparison"]
    # A build with a confirmed refusal never shows a plain pass (section 10.2).
    require((row["status"] == pass_rules.CONFIRMED) == bool(limits.get("confirmed")), "the status hides or invents a confirmation")
    require(pass_rules.mode(request) == "grade" and row["kind"] == "training" and row["input"] == "first"
            and row["refused"] is False and row["status"] in ("accepted", pass_rules.ONLY_NEW, pass_rules.CONFIRMED)
            and comparison["refused"] is False and not comparison["reasons"] and not comparison["exceeded"]
            and row["fp32"]["refused"] is False and len(row["others"]) == pass_rules.TRAINING_CHECKS
            and not any(row["others"].values()) and row["old_rule"] is not None
            and row["limits_coordinate"] == limits["coordinate"] == request[pass_rules.FIELD]["limits"]["training"]
            and row["limits_receipt_sha256"] == limits["receipt_sha256"]
            and native.canonical(comparison["limits"]) == native.canonical(limits["frozen"]["limits"])
            and all(comparison["scores"][name]["value"] <= limit for name, limit in limits["frozen"]["limits"].items()),
            "refused or foreign v3 training grade")
    sha = native.bridge.exact_sha
    return dict(comparison=pass_rules.rules.SCHEMA, comparison_sha256=native.bridge.sha(graded), pass_rules=graded,
                **{name: sha(result[name], 64) for name in ("fp32_native_sha256", "fp32_child_sha256", "fp32_supervision_sha256",
                                                             "fp32_inputs_sha256")})


def verify_result(result, plan, expected, job_id, bound=None):
    mode = plan["request"]["mode"]
    sha = native.bridge.exact_sha
    tag = native.tagged
    fields = dict(child_sha256=sha(result["child_sha256"], 64),
                  comparison_sha256=sha(result["comparison_sha256"], 64))
    if mode == "numerical":
        fields.update(comparison="verified", native_sha256=sha(result["native_sha256"], 64))
        if pass_rules.requested(plan["request"]) is not None:
            fields.update(verify_pass_rules(result, plan["request"], bound))
    else:
        fields.update(adapter=tag(result["adapter"]), checkpoint=tag(result["checkpoint"]), updates=2,
                      comparison_sha256=native.bridge.sha(dict(receipt_sha256=expected)))
        if mode == "supervised":
            fields.update(cancellation="verified", resumed="verified")
        else:
            grant = result["grant"]
            scope = tag(grant["dataset_manifest_digest"])
            permission = hashlib.sha256(f"dw-688/disposable/v1/{scope}".encode()).hexdigest()
            frozen = native.artifact.document(contract.read_input("training/grpo_job.json"))
            producer = "sha256:" + plan["draw"]["consumer_files"][native.CAPTURE]
            job = native.bridge.draw_job(frozen, job_id, scope, producer)
            fields["grant"] = dict(job_digest=tag(grant["job_digest"]), dataset_manifest_digest=scope,
                                   permission_digest="sha256:" + permission, job_sha256=native.bridge.sha(job))
            commits = []
            seen = set()
            previous = None
            for index, step in enumerate(result["commits"]):
                bundles = step["bundles"]
                require(isinstance(bundles, list) and 1 <= len(bundles) <= 8, "wrong fresh draw count")
                for digest in bundles:
                    require(tag(digest) not in seen, "reused rollout digest")
                    seen.add(digest)
                adapter = tag(step["adapter"])
                require(adapter != previous, "unchanged committed adapter")
                commits.append(dict(policy_version="base" if not index else "base-step-1", policy_adapter=previous,
                                    adapter=adapter, checkpoint=tag(step["checkpoint"]), bundles=bundles))
                previous = adapter
            require(len(commits) == 2 and commits[0]["checkpoint"] != commits[1]["checkpoint"]
                    and all(commits[-1][key] == fields[key] for key in ("adapter", "checkpoint")),
                    "wrong resumed training checkpoint")
            fields.update(commits=commits, draws=len(seen), flat_groups=len(seen)-2)
    require(native.canonical(fields) == native.canonical(result), "unverified native training result")
    return fields


def verify_receipt(packet, link, plan, reference, bound=None):
    request, policy = plan["request"], plan["policy"]
    mode = request["mode"]
    sha = native.bridge.exact_sha
    if request["backend"] == "mlx":
        claim = dict(protocol=native.guard.METAL_PROTOCOL, post_execution_verified=True, borrowed=False)
    else:
        uuid = policy["cudaDeviceUuid"]
        claim = dict(device_uuid=uuid, physical_index=native.guard.REGISTERED_CUDA_CARDS[uuid],
                     lease_released=True, post_execution_verified=True)
    hashes = {key: sha(packet[key], 64) for key in
              ("executable_sha256", "inputs_sha256", "supervision_sha256", "evidence_sha256")}
    job_id = f"train-{link['run_id']}-{link['run_attempt']}"
    expected = dict(schema="glimmer-native-training-receipt-v2", accepted=True, run_id=link["run_id"],
                    run_attempt=link["run_attempt"], source=plan["source"], request=request,
                    plan_sha256=native.bridge.sha(plan), proof=plan["proof"]["fqn"],
                    execution=dict(actual_devices=plan["proof"]["expected_devices"], body_completed=1,
                                   parent_completed=None, successful_libtest_summaries=1),
                    device_claim=claim, admission_policy_sha256=native.bridge.sha(policy),
                    policy_sha256=native.bridge.sha(policy), reference_receipt_sha256=reference,
                    draw_sha256=sha(packet["draw_sha256"], 64) if mode == "grpo" else None,
                    result=verify_result(packet["result"], plan, reference, job_id, bound), **hashes)
    require(native.canonical(packet) == native.canonical(expected), "wrong native training receipt")


def replay(trainers, serving, assistants):
    """Authenticate each native summary and recheck the complete independent numerical reference."""
    if not trainers:
        return
    head = native.bridge.git(native.ROOT, "rev-parse", "HEAD")
    checked = {}
    for backend, trainer in trainers.items():
        source = trainer["proofs"]["grpo"]["source_sha"]
        identity = gate.check_revision(source)
        # Qualification adds data after execution. Authenticate the serving
        # coordinates against the producing commit, never the later file hash.
        original = native.artifact.document(subprocess.check_output(
            ["git", "show", f"{source}:{EVIDENCE}"], cwd=native.ROOT))
        rows, _ = gate._select_rows(original, assistants, candidate=True)
        for key in serving_keys(original, backend):
            require(key in rows and key in serving and all(
                native.canonical(link) == native.canonical(serving[key]["proofs"][kind])
                for kind, link in rows[key]["proofs"].items() if kind != "memory"),
                "trainer was built without the admitted BF16 serving proofs")
        for mode, link in trainer["proofs"].items():
            packet, _ = gate.artifact(link, gate.REAL, f"{native.NAME}-{source}", "receipt.json", receipt_only=True)
            req = packet["request"]
            native.exact_request(req, source)
            require((req["backend"], req["mode"]) == (backend, mode), "swapped training proof")
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                consumer = consumer_checkout(folder / "consumer", req["devworks_sha"]) if mode == "grpo" else None
                plan = native.plan_for_source(req, identity, replay_consumer=consumer)
                check_caller(link, plan)
                ref = req["training_reference"]
                key = native.canonical(ref)
                if key not in checked:
                    checked[key] = native.artifact.fetch(ref, folder / "oracle", head)
                require(checked[key] == trainer["reference_receipt_sha256"], "training reference mismatch")
                verify_receipt(packet, link, plan, checked[key], pass_rules.fetch_limits(req, folder / "pass-rules", head))
