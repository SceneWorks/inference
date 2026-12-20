#!/usr/bin/env python3
"""One candidate-only, explicitly guarded SCAIL-2 plural qualification campaign per native backend."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.ci import flux1_comparison as paired, model_inference_proofs as proof
from scripts.ci import video_tier1_comparison as tier1, video_tier1_evidence as evidence
from scripts.ci import wddm_process_memory as wddm
from scripts.ci.model_proof_resources import (CARD_SELECTION_RULE, SELECTION_REFUSAL, choose_card,
                                              claim_chosen_card, record_selection_refusal,
                                              executed_card_policy, require_claimed_card,
                                              execution_claim, proof_cuda_shared_release,
                                              validate_shared_release_record)
from scripts.ci.scail_plural import contract as c
from scripts.ci.scail_plural.cuda_stage import KeepSystemGrowth, RenderEnd
from scripts.ci.scail_plural.wddm_retry import SameTickSamples
from scripts.media_campaign_supervisor import SupervisionError, SystemProbe


def row(backend):
    return dict(tier1.case_row(backend, "scail2"), fqn=c.FQN)


def source(backend, cuda_uuid=None):
    directory = ROOT / "scripts/ci/scail_plural"
    shim = (directory / ("mlx.rs.in" if backend == "mlx" else "cuda.rs.in")).read_text(encoding="utf-8")
    if backend == "candle-cuda":
        shim = shim.replace("@POOL@", (ROOT / "scripts/ci/wan_pair/cuda_pool.rs.in").read_text(encoding="utf-8"))
    # GPU 0 and the card-free campaign (either card) check the native ordinal's identity.
    gpu0 = backend == "candle-cuda" and cuda_uuid in (c.GPU0, c.ANY_CARD)
    return (
        (directory / "probe.rs.in")
        .read_text(encoding="utf-8")
        .replace("@CHECK_CUDA_DEVICE@", "    let cuda_device = cuda_identity()?;\n" if gpu0 else "")
        .replace("@RECORD_CUDA_DEVICE@", '    let mut result = result;\n    result["cuda_device"] = cuda_device;\n' if gpu0 else "")
        .replace("@BACKEND@", shim)
        .replace("@CARRIERS@", json.dumps(c.CARRIERS, separators=(",", ":")))
        .replace("@PINS@", ",\n".join(f'("{n}","{d}")' for n, (_, d) in c.ARTIFACTS[backend].files.items()))
    ) + ((directory / "cuda_identity.rs.in").read_text(encoding="utf-8") if gpu0 else "")


def plan(backend, request, head):
    identity = proof.repository_identity(head)
    artifact = c.ARTIFACTS[backend]
    devices = (*c.CUDA_INDICES, None) if backend == "candle-cuda" else (None,)
    retry = backend == "candle-cuda" and c.digest_json(request) == c.digest_json({
        "selection": c.SELECTION, "policy": c.policy(backend, cuda_uuid=c.GPU), "retry": c.CANDLE_SIX_RETRY,
    })
    if not retry and not any(
        c.digest_json(request) == c.digest_json({"selection": c.SELECTION, "policy": c.policy(backend, cuda_uuid=uuid)})
        for uuid in devices
    ):
        raise ValueError(
            "plural campaign requires its complete fixed count set and exact guard policy"
        )
    device = request["policy"].get("cudaDeviceUuid", c.ANY_CARD if backend == "candle-cuda" else None)
    owned_job = backend == "candle-cuda" and (retry or device in (c.GPU0, c.ANY_CARD))
    return {
        "protocol": c.PROTOCOL,
        "head": identity["revision"],
        "tree": identity["tree"],
        "request": request,
        "backend": backend,
        "runner": tier1.LANES[backend],
        "counts": [6] if retry else c.COUNTS[backend],
        **({"retry_of": c.CANDLE_SIX_RETRY_OF} if retry else {}),
        **({"cuda_completion": "supervisor-owned-windows-job"} if owned_job else {}),
        **({"cuda_card_selection": CARD_SELECTION_RULE}
           if backend == "candle-cuda" and "cudaDeviceUuid" not in request["policy"] else {}),
        "asset_setup": "hub-snapshots",
        "hub_snapshots": {c.SLOT: artifact.pin()},
        "fixture_module_sha256": hashlib.sha256(source(backend, c.ANY_CARD if owned_job else device).encode()).hexdigest(),
        "inventory_sha256": artifact.inventory,
        "files": artifact.files,
        "case": row(backend),
    }


class Observer:
    def __init__(self, cuda, approved):
        self.base = cuda if cuda is not None else SystemProbe(approved)
        self.host_baseline = None
        self.host_samples = []
        self.card_samples = []
        self.windows_peak = {}
        self.render_end = RenderEnd() if cuda else None
        self.shared = None
        if cuda is not None:
            cuda.system = KeepSystemGrowth(cuda.system)
            cuda.dedicated = SameTickSamples(cuda.dedicated, approved.poll_millis)
            self.shared = SameTickSamples(
                wddm.DedicatedSamples(cuda.dedicated_adapter, approved.cuda_device_uuid, shared=True),
                approved.poll_millis,
            )

    def __getattr__(self, name):
        return getattr(self.base, name)

    def tree_footprint(self, owner):
        value = self.base.tree_footprint(owner)
        if value and self.host_baseline is None:
            self.host_baseline = value
        if value:
            self.host_samples.append([time.monotonic_ns(), value])
            if self.shared:
                counters = owner.last_memory_counters
                if counters["owned_process_count"] != 1:
                    raise ValueError("plural render spawned an unexpected process")
                for key, observed in counters.items():
                    self.windows_peak[key] = max(self.windows_peak.get(key, 0), observed)
        return value

    def gpu_free_and_tree_bytes(self, owner):
        before = self.render_end.before(owner)
        attempted_before = self.base.unknown_pid_polls
        dedicated = self.base.dedicated.record["samples"]
        shared = self.shared.record["samples"]
        dedicated_before, shared_before = len(dedicated), len(shared)
        try:
            free, used = self.base.gpu_free_and_tree_bytes(owner)
        except SupervisionError as error:
            # The watchdog can tolerate a failed NVIDIA tick. Account for the
            # shared gauge on that tick just as PairCudaProbe does for dedicated.
            if self.shared is not None:
                self.shared.poll(owner, cuda_active=True)
            if self.base.unknown_pid_polls != attempted_before:
                self.render_end.reject(owner, self.base, before, len(self.card_samples), error)
            elif error.reason == "probe-failure":
                self.render_end.failed_read(
                    len(self.card_samples),
                    dedicated[dedicated_before:],
                    shared[shared_before:],
                )
            raise
        self.shared.poll(owner, cuda_active=bool(self.base.dedicated.record["samples"]))
        at_ns = time.monotonic_ns()
        self.render_end.observe(owner, self.base, before, len(self.card_samples), at_ns, used)
        self.card_samples.append([at_ns, free, used])
        return free, used

    def close(self):
        if self.shared:
            self.shared.close()
            self.base.close()

    def fit_observation(self):
        return {
            "host_baseline": self.host_baseline,
            "host_samples_monotonic_ns_bytes": self.host_samples,
            "card_samples_monotonic_ns_free_owned_or_fallback_bytes": self.card_samples,
            "windows_peak": self.windows_peak,
            "wddm_shared_counter": "GPU Process Memory/Shared Usage" if self.shared else None,
            "wddm_shared": self.shared.record if self.shared else None,
            **({"cuda_render_end": self.render_end.record, "wddm_retry": {"dedicated": self.base.dedicated.diagnostics,
                               "shared": self.shared.diagnostics}} if self.shared else {}),
        }


def build(work, contract, policy):
    backend = contract["backend"]
    scratch = work / "src"
    subprocess.run(
        ["git", "clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(scratch)],
        check=True,
    )
    subprocess.run(
        ["git", "checkout", "--quiet", "--detach", contract["head"]], cwd=scratch, check=True
    )
    if paired.git(scratch, "rev-parse", "HEAD^{tree}") != contract["tree"]:
        raise ValueError("wrong checkout tree")
    package = contract["case"]["package"]
    lib = (
        scratch
        / "crates/media"
        / ("mlx-gen" if backend == "mlx" else "candle-gen")
        / package
        / "src/lib.rs"
    )
    with lib.open("a", encoding="utf8") as f:
        f.write("\n#[cfg(test)]\nmod plural_fit;\n")
    native = lib.with_name("plural_fit.rs")
    native.write_bytes(source(backend, c.ANY_CARD if "cuda_completion" in contract
                              else policy.cuda_device_uuid).encode())
    if tier1.sha(native) != contract["fixture_module_sha256"]:
        raise ValueError("wrong native fixture")
    env = tier1.build_env(policy)
    env["CARGO_TARGET_DIR"] = str(work / "target")  # dev-host: allow-path proof builds in its own run-scoped target so the binary it runs is the one it built
    toolchain = proof.verified_toolchain(env, root=scratch)
    cmd = proof.command(contract["case"], discover=True)
    cmd.insert(2, "--release")
    result = subprocess.run(
        cmd, cwd=scratch, env=env, stdout=subprocess.PIPE, encoding="utf8", check=True
    )
    discovery = proof.verify_discovery(contract["case"], result.stdout)
    binary = Path(discovery["executable"])
    if not binary.resolve().is_relative_to((work / "target").resolve()):  # dev-host: allow-path proof builds in its own run-scoped target so the binary it runs is the one it built
        raise ValueError("test executable escaped owned build root")
    return (
        scratch,
        binary,
        env,
        {
            "command": cmd,
            "discovery": discovery,
            "binary_sha256": tier1.sha(binary),
            "toolchain": toolchain,
        },
    )


def measured_outcome(native, guard, pool, adapter, hw, backend, count, approved, head, *, completed_job=None, fresh_cuda=False,
                     card_free=False, artifact=None):
    if fresh_cuda and (completed_job is None or completed_job[1] != "owned-job-completion"):
        raise ValueError("fresh GPU 0 qualification requires the supervised Windows Job")
    if completed_job is not None:
        claim, basis = completed_job
        # A card-free campaign (fresh_cuda) may run on either registered card; others are GPU 0.
        if backend != "candle-cuda" or approved.cuda_device_uuid not in (c.CUDA_INDICES if fresh_cuda else (c.GPU0,)):
            raise ValueError("completed Job proof requires its registered physical GPU")
        if fresh_cuda and "cuda_device" not in native:
            raise ValueError("fresh qualification lacks the native CUDA identity")
        require_release(claim, backend, hw, approved, fresh=fresh_cuda, card_free=card_free)
        if basis == "owned-job-completion" and count in (c.COUNTS["candle-cuda"] if fresh_cuda else (2, 3, 4, 5)):
            validate_shared_release_record(claim, [{"supervision": guard}],
                dict(backend=backend, **c.cuda_constraints(approved.cuda_device_uuid)))
            if claim["owned_execution_completion"]["waited_returncode"] != 0:
                raise ValueError("owned Windows Job did not exit successfully")
        elif not (basis == "archived-supervisor-return" and count == 6 and head == c.RECOVERED_SIX["inference_revision"]):
            raise ValueError("unexpected completed Job evidence source")
    try:
        candidate = c.measured_row(native, guard, pool, adapter, hw, backend, count, approved, head, completed_job=completed_job,
                                   fresh_cuda=fresh_cuda, artifact=artifact)
    except c.IncompleteWddmSamples:
        return {"accepted": False, "telemetry_failure": "incomplete_wddm_samples"}
    return {"accepted": True, "candidate_row_pending_physical_review": candidate}


def require_release(claim, backend, hardware, policy, *, fresh=False, card_free=False):
    if claim.get("post_execution_verified") is not True or (
        backend == "candle-cuda" and claim.get("lease_released") is not True
    ):
        raise ValueError("physical resource release unverified")
    if backend == "candle-cuda":
        c.validate_cuda_hardware(hardware, policy.cuda_device_uuid)
        if claim.get("device_uuid") != policy.cuda_device_uuid or type(claim.get("physical_index")) is not int or (
            claim["physical_index"] != c.CUDA_INDICES[policy.cuda_device_uuid]
        ):
            raise ValueError("release belongs to a different physical CUDA device")
        # The claim stated this campaign's device estimate (a claim from before claims recorded
        # one carries none; a card-free campaign's claims always do).
        if card_free and claim.get("claim_gpu_estimate") is None:
            raise ValueError("card-free claim lacks its stated device estimate")
        require_claimed_card(claim, {"cudaDeviceUuid": policy.cuda_device_uuid}, CARD_ESTIMATE)
        # Replay the prospective GPU 0 (or fresh either-card) admission and release samples.
        # Earlier GPU 1 archives keep their original release contract.
        if policy.cuda_device_uuid == c.GPU0 or fresh:
            tier1.verify_cuda_claim(claim, hardware, policy)
            release = claim["release_background_activity"]
            samples = release["samples"]
            verification = claim["release_metadata_verification"]
            status = verification["status"]
            if not (release["sample_count"] == len(samples) and (
                (status == "verified" and len(samples) == 5)
                or (status == "inconclusive-driver-query-timing" and 1 <= len(samples) <= 5
                    and verification["diagnostic"] == release)
            )):
                raise ValueError("missing selected CUDA release samples")
            for number, sample in enumerate(samples, 1):
                if not (sample["sample_number"] == number and sample["predicates"]["unique_uuid"] is True
                        and sample["selected_index_matches_admission"] is True
                        and sample["post_owned_exit_primary_metadata_valid"] is True
                        and proof_cuda_shared_release({"uuid":policy.cuda_device_uuid, **sample["selected_card"]},
                            policy.cuda_device_uuid, claim["physical_index"], int(hardware["memory.total"]))):
                    raise ValueError("release sample belongs to a different physical CUDA device")


CARD_ESTIMATE = (c.CUDA_DEVICE_ESTIMATE_SOURCE, c.CUDA_DEVICE_ESTIMATE_BYTES)


def select_card(backend, work, **selector):
    """No named card: every count runs on the registered card with the most free memory covering
    the SCAIL device estimate plus reserve, chosen once so all counts share one card's hardware
    (a card taken before the first count is claimed is switched; see claim_chosen_card)."""
    payload, record = choose_card(c.policy(backend), work, estimate=CARD_ESTIMATE, **selector)
    return payload["cudaDeviceUuid"], record


def run_count(binary, root, out, build_env, snapshot, count, expected_device, approved, adapter, claim, fresh_cuda,
              deadline):
    """Render one count in a fresh supervised child under its held claim."""
    backend = "mlx" if approved.backend == "darwin-mlx" else "candle-cuda"
    env = {k: v for k, v in build_env.items() if k.upper() in tier1.RUNTIME_ENV}
    # The paired timing harness fixes cuBLAS's workspace for bit comparison.
    # Normal resident worker qualification uses the native default allocator.
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    env.update({c.SLOT: str(snapshot), "SCAIL_PLURAL_COUNT": str(count), "MODEL_INFERENCE_CASE_FQN": c.FQN})
    if expected_device is not None:
        env["SCAIL_EXPECTED_CUDA_DEVICE"] = json.dumps(expected_device)
    if backend == "mlx":
        env["WAN_VAE_BUDGET_GIB"] = "28"
    _, stdout = paired.invoke(
        binary, root, out, env, approved, build_env,
        last_child_start=deadline - 2430,
        arguments=["--exact", c.FQN, "--ignored", "--nocapture", "--test-threads=1"],
        capture_cuda_basis=backend == "candle-cuda", dedicated_adapter=adapter,
        observer=Observer, completion_claim=claim if fresh_cuda else None,
        admission_estimate=c.admission_estimate(backend),
    )
    native = json.loads(evidence.owned_file(out, "native.json", c.MIB).read_bytes())
    guard = json.loads(evidence.owned_file(out, "supervisor.json", 16 * c.MIB).read_bytes())
    pool = json.loads(evidence.owned_file(out, "cuda-pool.json", 4096).read_bytes()) if adapter else None
    return native, stdout, guard, pool


def execute(args, contract):
    backend = contract["backend"]
    proof.require_host(backend, os.environ, "nax")
    if os.environ.get("MODEL_PROOF_RUNNER_ENVIRONMENT") != "self-hosted":
        raise ValueError("plural fits require an owned physical execution lease")
    temp = Path(os.environ["RUNNER_TEMP"])
    dest = proof.owned_output(args.output, temp)
    work = temp / f"scail-plural-{os.environ['GITHUB_RUN_ID']}-{os.environ['GITHUB_RUN_ATTEMPT']}"
    proof.unlinked_path(work, temp)
    work.mkdir()
    phases = [f"count-{n}" for n in contract["counts"]]
    fresh_cuda = "cuda_completion" in contract
    receipt = {
        "contract": contract,
        "request": contract["request"],
        "accepted": False,
        "counts": {},
        "logs": {},
        "run_id": os.environ["GITHUB_RUN_ID"],
        "run_attempt": os.environ["GITHUB_RUN_ATTEMPT"],
        "runner": os.environ["RUNNER_NAME"],
        "coverage": {
            "status": "native observations; coordinator physical review required before import",
            "allocator": "native lifetime high-water",
            "host": "Darwin kernel lifetime footprint or Windows Job private commit and process working set",
            "cuda_nonpool": "owned WDDM dedicated/shared and tenant-aware child growth; absolute card occupancy includes external pressure",
            "cuda_nonpool_unsampled_overshoot_upper_bytes": None,
        },
    }
    card_free = "cuda_card_selection" in contract

    def bind(payload):
        """The policy, hardware, adapter and native identity of the card the campaign runs on."""
        bound = tier1.read_policy(work, "policy.json", payload)
        found = receipt["hardware"] = paired.hardware(backend, bound, pci_bus=bound.cuda_device_uuid == c.GPU0 or fresh_cuda)
        dedicated = receipt["adapter"] = tier1.cuda_adapter(bound) if backend == "candle-cuda" else None
        # The runs-on labels choose the Mac; RUNNER_NAME is recorded provenance only.
        if backend == "mlx" and found["chip"] != "Apple M5 Max":
            raise ValueError("wrong proof Mac hardware")
        if backend == "candle-cuda":
            c.validate_cuda_hardware(found, bound.cuda_device_uuid)
        identity = (c.cuda_identity(found, dedicated, bound.cuda_device_uuid)
                    if bound.cuda_device_uuid == c.GPU0 or fresh_cuda else None)
        return bound, found, dedicated, identity

    try:
        policy_payload = contract["request"]["policy"]
        stage = json.loads(Path(os.environ["MODEL_PROOF_HUB_SNAPSHOT_RECEIPT"]).read_text(encoding="utf-8"))[
            "snapshots"
        ][c.SLOT]
        snapshot = Path(os.environ[c.SLOT])
        c.validate_stage(stage, snapshot, backend)
        receipt["stage"] = stage
        # The build never touches a GPU; a card-free campaign builds before choosing its card so
        # the selection and the first claim share one admission window.
        build_payload = c.policy(backend, cuda_uuid=next(iter(c.CUDA_INDICES))) if card_free else policy_payload
        root, binary, build_env, receipt["build"] = build(
            work, contract, tier1.read_policy(work, "build-policy.json", build_payload))
        first_deadline = time.monotonic() + 2520
        if card_free:
            # A child may start until 2430 s before its claim deadline; selection shares that window.
            chosen, receipt["cuda_card_selection"] = select_card(backend, work, deadline_monotonic=first_deadline - 2430)
            policy_payload = c.policy(backend, cuda_uuid=chosen)
        approved, hw, adapter, expected_device = bind(policy_payload)
        if backend == "candle-cuda":
            build_env.update(CUDA_VISIBLE_DEVICES=approved.cuda_device_uuid)
        bound = {"payload": policy_payload, "approved": approved, "hw": hw, "adapter": adapter,
                 "expected_device": expected_device}

        def rebind(payload):
            """A card taken before the first count: run on the switched card's hardware instead."""
            bound["payload"] = payload
            bound["approved"], bound["hw"], bound["adapter"], bound["expected_device"] = bind(payload)
            build_env.update(CUDA_VISIBLE_DEVICES=bound["approved"].cuda_device_uuid)

        for count, name in zip(contract["counts"], phases):
            claim_dir = work / (name + "-claim")
            claim_dir.mkdir()
            record = receipt["counts"][str(count)] = {"accepted": False}
            deadline = first_deadline if count == contract["counts"][0] else time.monotonic() + 2520

            def claim_policy(payload, claim_dir=claim_dir):
                held = tier1.read_policy(claim_dir, "policy.json", dict(payload, deadlineSeconds=2520))
                return c.claim_estimate(held) if backend == "candle-cuda" else held

            # Until the first count holds its card, a taken card is swapped for the other one when
            # that fits now; afterwards every count stays on that card (shared hardware).
            first = card_free and count == contract["counts"][0]
            with claim_chosen_card(
                backend, contract["request"]["policy"], bound["payload"],
                receipt["cuda_card_selection"] if first else None, claim_dir, build_env,
                claim_policy=claim_policy, rebind=rebind, record=receipt, estimate=CARD_ESTIMATE,
                constraints=(lambda payload: c.cuda_constraints(payload["cudaDeviceUuid"]))
                if backend == "candle-cuda" else None,
                original_deadline_monotonic=deadline, require_owned_completion=fresh_cuda,
            ) as claim:
                approved, hw, adapter = bound["approved"], bound["hw"], bound["adapter"]
                record["claim"] = claim
                native, stdout, guard, pool = run_count(
                    binary, root, work / name, build_env, snapshot, count, bound["expected_device"],
                    approved, adapter, claim, fresh_cuda, deadline)
                record["native"] = native
                record["body"] = proof.verify_execution(contract["case"], stdout)
            require_release(claim, backend, hw, approved, fresh=fresh_cuda, card_free=card_free)
            record.update(measured_outcome(
                native, guard, pool, adapter, hw, backend, count, approved, contract["head"],
                completed_job=(claim, "owned-job-completion") if fresh_cuda else None, fresh_cuda=fresh_cuda,
                card_free=card_free,
            ))
        receipt["accepted"] = all(record["accepted"] for record in receipt["counts"].values())
        if not receipt["accepted"]:
            receipt["failure"] = "incomplete owned WDDM poll series"
    except BaseException as exc:
        record_selection_refusal(receipt, exc)
        receipt["failure"] = proof.redact(str(exc), dict(os.environ))
        raise
    finally:
        errors = paired.retain_logs(work, dest, receipt, phases)
        if errors:
            receipt.update(accepted=False, log_errors=errors)
        paired.remove_work(work, temp)
        proof.write_json(dest / "receipt.json", receipt)
        with open(os.environ["GITHUB_ENV"], "a", encoding="utf8") as f:
            f.write("SCAIL_PLURAL_RECEIPT_SHA256=" + tier1.sha(dest / "receipt.json") + "\n")
    if not receipt["accepted"]:
        raise ValueError("incomplete plural memory measurements")


def executed_policy(contract, receipt):
    """The policy the campaign ran under: the request's, or for a card-free request the policy of
    the registered card the producer selected (the most free card that fit, as recorded, after
    any switch made before the first count was claimed)."""
    if "cuda_card_selection" not in contract:
        if "cuda_card_selection" in receipt:
            raise ValueError("a named-card campaign records no card selection")
        return contract["request"]["policy"]
    payload = executed_card_policy(contract["request"]["policy"], receipt.get("cuda_card_selection"),
                                   estimate=CARD_ESTIMATE, refusal=receipt.get(SELECTION_REFUSAL),
                                   unstarted=receipt.get("accepted") is False and not receipt.get("counts"))
    if payload is None:
        return None  # no card fit before the deadline, or the campaign failed before choosing one
    if receipt["hardware"]["uuid"] != payload["cudaDeviceUuid"] or payload["cudaDeviceUuid"] not in c.CUDA_INDICES:
        raise ValueError("card-free campaign lacks its recorded most-free registered card selection")
    return payload


def verify(args, contract):
    dest = args.output
    proof.unlinked_path(dest, Path(os.environ["RUNNER_TEMP"]))
    file = evidence.owned_file(dest, "receipt.json", 8 * c.MIB)
    if tier1.sha(file) != os.environ.get("SCAIL_PLURAL_RECEIPT_SHA256"):
        raise ValueError("unsealed producer receipt")
    receipt = json.loads(file.read_bytes())
    if (
        c.digest_json(contract) != c.digest_json(receipt["contract"])
        or receipt["request"] != contract["request"]
        or receipt["run_id"] != os.environ["GITHUB_RUN_ID"]
        or receipt["run_attempt"] != os.environ["GITHUB_RUN_ATTEMPT"]
    ):
        raise ValueError("receipt belongs to another plan")
    backend = contract["backend"]
    limits = paired.retained_log_limits(receipt["request"]["policy"])
    if backend == "candle-cuda":
        limits["cuda-pool.json"] = 4096
    allowed = {
        f"count-{n}.{suffix}": cap for n in contract["counts"] for suffix, cap in limits.items()
    }
    if not set(receipt["logs"]).issubset(allowed) or set(p.name for p in dest.iterdir()) != set(
        receipt["logs"]
    ) | {"receipt.json"}:
        raise ValueError("unexpected evidence files")
    for name, published in receipt["logs"].items():
        if tier1.sha(evidence.owned_file(dest, name, allowed[name])) != published["sha256"]:
            raise ValueError("changed published evidence")
    records = receipt["counts"]
    # The producer serializes JSON keys in sorted order; replay the declared
    # schedule rather than treating the order of a JSON object as evidence.
    attempted = contract["counts"][:len(records)]
    if set(records) != {str(count) for count in attempted}:
        raise ValueError("attempted counts are not a prefix of the physical campaign")
    prefixes = {f"count-{count}" for count in attempted}
    if any(name.partition(".")[0] not in prefixes for name in receipt["logs"]):
        raise ValueError("evidence belongs to an unattempted count")
    if receipt["accepted"]:
        if attempted != contract["counts"] or not all(record["accepted"] is True for record in records.values()):
            raise ValueError("incomplete campaign")
    elif not (receipt.get("failure") or receipt.get("log_errors")):
        raise ValueError("unexplained partial campaign")
    from tempfile import TemporaryDirectory

    executed = executed_policy(contract, receipt)
    if executed is None:
        # A refused (or never-made) card selection: an unsuccessful campaign that attempted no count.
        if attempted or receipt["accepted"] or not receipt.get("failure"):
            raise ValueError("a refused or unselected card cannot report attempted counts")
        return
    with TemporaryDirectory() as d:
        approved = tier1.read_policy(Path(d), "policy.json", executed)
    fresh_cuda = "cuda_completion" in contract
    for count in attempted:
        record = records[str(count)]
        if type(record["accepted"]) is not bool:
            raise ValueError("invalid count outcome")
        if record["accepted"] is False and "telemetry_failure" not in record:
            if count != attempted[-1]:
                raise ValueError("attempted another count after a hard failure")
            if "candidate_row_pending_physical_review" in record:
                raise ValueError("unverified count exposes a physical price")
            continue  # hard failure before a verified measurement
        name = f"count-{count}"
        required = {f"{name}.{suffix}" for suffix in limits if suffix != "guard.jsonl"}
        if not required.issubset(receipt["logs"]):
            raise ValueError("missing completed child evidence")
        require_release(record["claim"], backend, receipt["hardware"], approved, fresh=fresh_cuda,
                        card_free="cuda_card_selection" in contract)
        guard = json.loads((dest / (name + ".supervisor.json")).read_bytes())
        pool = (
            json.loads((dest / (name + ".cuda-pool.json")).read_bytes())
            if receipt["adapter"]
            else None
        )
        body = proof.verify_execution(contract["case"], (dest / (name + ".stdout.log")).read_text(encoding="utf-8"))
        actual = measured_outcome(
            record["native"], guard, pool, receipt["adapter"], receipt["hardware"],
            backend, count, approved, contract["head"], completed_job=(record["claim"], "owned-job-completion")
            if fresh_cuda else None, fresh_cuda=fresh_cuda, card_free="cuda_card_selection" in contract,
        )
        stored = {key: record[key] for key in (
            "accepted", "telemetry_failure", "candidate_row_pending_physical_review"
        ) if key in record}
        if record["body"] != body or actual != stored:
            raise ValueError("physical/model receipt changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--verify-artifacts", action="store_true")
    parser.add_argument("--backend", choices=c.COUNTS, required=True)
    parser.add_argument("--expected-sha", required=True)
    parser.add_argument("--request-env", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    contract = plan(args.backend, json.loads(os.environ[args.request_env]), args.expected_sha)
    if args.plan:
        print(json.dumps(contract))
        return
    if not args.output or c.digest_json(contract) != os.environ.get("VIDEO_TIER1_PLAN_SHA256"):
        raise ValueError("campaign differs from hosted plan")
    (verify if args.verify_artifacts else execute)(args, contract)


if __name__ == "__main__":
    main()
