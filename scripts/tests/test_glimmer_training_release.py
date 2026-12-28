"""Metadata-only release admission and receipt mutations. No downloads or native execution."""
from copy import deepcopy
import hashlib
import io
import json
import unittest
from unittest.mock import patch
import zipfile

from scripts.ci import glimmer_native_training as native
from scripts.release import glimmer_qualification as gate, glimmer_training as training
from scripts.tests.test_glimmer_release import LINK, ROOT, SHA, release, row, trainer

REFERENCE = "c"*64


def tag(n):
    return f"sha256:{str(n)*64}"


def fixture(mode, backend):
    cuda = backend == "candle-cuda"
    key = "gpu0" if cuda else "mlx-nax"
    source = dict(revision=SHA, tree="b"*40)
    reference = {k: v for k, v in LINK.items() if k != "receipt_sha256"} | {"gpu": 1}
    request = dict(backend=backend, source_sha=SHA, mode=mode, training_reference=reference,
                   download_missing=True, policy=key, selection=native.NAME)
    proof, = (r for r in native.registry() if r["backend"] == backend)
    plan = dict(source=source, proof=proof, request=request, policy=native.POLICIES[key])
    result = dict(child_sha256="a"*64, comparison_sha256=native.bridge.sha(dict(receipt_sha256=REFERENCE)))
    if mode == "numerical":
        result.update(comparison="verified", native_sha256="e"*64)
    else:
        result.update(updates=2, adapter=tag(5), checkpoint=tag(6))
        if mode == "supervised":
            result.update(cancellation="verified", resumed="verified")
        else:
            request.update(devworks_sha="d"*40, runtime_sha=SHA)
            plan["draw"] = dict(consumer_files={native.CAPTURE: "7"*64})
            scope = tag(1)
            permission = hashlib.sha256(f"dw-688/disposable/v1/{scope}".encode()).hexdigest()
            # Independent representation of the typed DevWorks JSON wire.
            job = json.loads(training.contract.read_input("training/grpo_job.json"))
            job.update(job_id="glimmer-train-31-2", dataset_digest=scope, producer_revision=tag(7), max_seq_len=4096)
            job["lora"]["alpha_pattern"] = {r"mlp\.gate_proj": 3.0}
            result.update(draws=3, flat_groups=1,
                          grant=dict(permission_digest="sha256:"+permission, dataset_manifest_digest=scope,
                                     job_digest=tag(2), job_sha256=native.bridge.sha(job)),
                          commits=[dict(policy_version="base", policy_adapter=None, adapter=tag(3),
                                        checkpoint=tag(4), bundles=[tag(1), tag(2)]),
                                   dict(policy_version="base-step-1", policy_adapter=tag(3), adapter=tag(5),
                                        checkpoint=tag(6), bundles=[tag(3)])])
    claim = (dict(device_uuid=plan["policy"]["cudaDeviceUuid"], physical_index=0, lease_released=True)
             if cuda else dict(protocol=native.guard.METAL_PROTOCOL, borrowed=False))
    packet = dict(schema="glimmer-native-training-receipt-v2", accepted=True, run_id=31, run_attempt=2,
                  request=request, source=source, policy_sha256=native.bridge.sha(plan["policy"]),
                  plan_sha256=native.bridge.sha(plan), device_claim=dict(claim, post_execution_verified=True),
                  admission_policy_sha256=native.bridge.sha(plan["policy"]), reference_receipt_sha256=REFERENCE,
                  proof=proof["fqn"], evidence_sha256="e"*64, supervision_sha256="f"*64, inputs_sha256="1"*64,
                  execution=dict(actual_devices=proof["expected_devices"], body_completed=1,
                                 parent_completed=None, successful_libtest_summaries=1),
                  draw_sha256="4"*64 if mode=="grpo" else None, executable_sha256="d"*64, result=result)
    return plan, packet


class ReleaseTrainingTests(unittest.TestCase):
    def test_training_rows_require_both_serving_combinations_and_independent_proofs(self):
        doc, _, assistants, _ = release.inventory(ROOT)
        adapter = doc["adapters"]["bf16"]["digest"]
        doc = dict(doc, qualifications=[row("mlx", "bf16"), row("mlx", "bf16", adapter)])
        serving, _ = gate._select_rows(doc, assistants, candidate=True)
        def select(rows, selected=serving):
            return training.select(dict(doc, training_qualifications=rows), selected, complete=False)
        value = trainer("mlx")
        self.assertEqual(select([value]), {"mlx": value})
        with self.assertRaises(ValueError):
            select([value], dict(list(serving.items())[1:]))
        with self.assertRaises(ValueError):
            select([value, value])
        for change in (dict(backend="cuda"), dict(base=dict(value["base"], proof_base=0)),
                       dict(reference_receipt_sha256="invalid"), dict(proofs={})):
            with self.assertRaises(ValueError):
                select([value | change])
        for change in (dict(source_sha="e"*40), dict(run_id=True), dict(artifact_id=41),
                       dict(artifact_id=value["proofs"]["numerical"]["artifact_id"])):
            bad = deepcopy(value)
            bad["proofs"]["grpo"].update(change)
            with self.assertRaises(ValueError):
                select([bad])

    def test_strict_production_guard_receiver_and_result(self):
        for backend in gate.DEVICES:
            for mode in training.MODES:
                plan, packet = fixture(mode, backend)
                def check(value):
                    training.verify_receipt(value, LINK, plan, REFERENCE)
                check(packet)
                for change in (dict(raw="forbidden"), dict(accepted=1), dict(source={}), dict(run_attempt=True),
                               dict(plan_sha256="1"*64), dict(admission_policy_sha256="d"*64),
                               dict(policy_sha256="a"*64), dict(device_claim={}), dict(execution={}),
                               dict(reference_receipt_sha256="f"*64), dict(proof="another"),
                               dict(draw_sha256=None if mode=="grpo" else "1"*64),
                               dict(result=dict(packet["result"], raw={})),
                               dict(result=dict(packet["result"], updates=1))):
                    with self.subTest(mode=mode, change=change), self.assertRaises(ValueError):
                        check(packet | change)
                if mode == "grpo":
                    for key, bad in (("policy_adapter", tag(8)), ("bundles", [tag(2)]),
                                     ("policy_version", "base"), ("checkpoint", tag(4))):
                        wrong = deepcopy(packet)
                        wrong["result"]["commits"][1][key] = bad
                        with self.assertRaises(ValueError):
                            check(wrong)
                    for key in ("dataset_manifest_digest", "job_sha256", "permission_digest"):
                        wrong = deepcopy(packet)
                        wrong["result"]["grant"][key] = tag(8) if key != "job_sha256" else "8"*64
                        with self.assertRaises(ValueError):
                            check(wrong)

    def test_replay_binds_serving_history_consumer_checkout_and_reference(self):
        doc, _, assistants, _ = release.inventory(ROOT)
        original = dict(doc, qualifications=[row("mlx", "bf16"), row("mlx", "bf16", doc["adapters"]["bf16"]["digest"])])
        serving, _ = gate._select_rows(deepcopy(original), assistants, candidate=True)
        plans, packets = {}, {}
        entry = trainer("mlx")
        for mode, link in entry["proofs"].items():
            plan, packet = fixture(mode, "mlx")
            link["run_id"] = 31
            plans[mode], packets[link["artifact_id"]] = plan, packet
        def replay():
            training.replay({"mlx": entry}, serving, assistants)
        with patch.object(gate, "check_revision", return_value=plans["grpo"]["source"]) as identity, \
             patch.object(gate, "artifact", side_effect=lambda link, *_a, **_k: (packets[link["artifact_id"]], {})), \
             patch.object(native.bridge, "git", return_value=SHA), \
             patch.object(training.subprocess, "check_output", return_value=json.dumps(original).encode()) as read, \
             patch.object(native, "plan_for_source", side_effect=lambda req, *_a, **_k: plans[req["mode"]]) as build, \
             patch.object(training, "check_caller") as caller, patch.object(training, "consumer_checkout") as fetch, \
             patch.object(native.artifact, "fetch", return_value=REFERENCE) as oracle:
            replay()
            identity.assert_called_once_with(SHA)
            self.assertEqual(read.call_args.args[0][-1], SHA+":"+release.EVIDENCE)
            self.assertEqual(fetch.call_args.args[1], "d"*40)
            self.assertEqual((caller.call_count, oracle.call_count, build.call_count), (3, 1, 3))
            self.assertEqual([call.args[0]["mode"] for call in build.call_args_list
                              if call.kwargs["replay_consumer"] is not None], ["grpo"])
            oracle.return_value = "0"*64
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                replay()
            oracle.return_value = REFERENCE
            original["qualifications"][0]["proofs"]["native"]["artifact_id"] += 100
            read.return_value = json.dumps(original).encode()
            with self.assertRaisesRegex(ValueError, "without the admitted"):
                replay()

    def test_exact_attempt_pagination_and_publication(self):
        plan = dict(request=dict(backend="mlx"), runner=["self-hosted", "macOS"])
        steps = [dict(name=name, conclusion="success") for name in
                 ("Execute exact MLX proof with independent oracle", "Publish verified status and digests only")]
        job = dict(name="Native training and independent reference comparison", head_sha=SHA, run_id=31,
                   run_attempt=2, conclusion="success", runner_id=1, labels=plan["runner"], steps=steps)
        def verify(data):
            pages = [dict(total_count=51, jobs=[dict(name="skipped")]*50), dict(total_count=51, jobs=[data])]
            with patch.object(gate.actions, "api", side_effect=pages):
                training.check_caller(LINK, plan)
        verify(job)
        # A dispatch with `glimmer_mac` asks for one Mac. The plan does not record that.
        verify(job | dict(labels=[*plan["runner"], "nax", "cv-validation"]))
        for change in (dict(runner_id=0), dict(run_attempt=1), dict(head_sha="d"*40), dict(steps=steps[:1]),
                       dict(labels=["self-hosted"]), dict(labels=[*plan["runner"], "cv-validation"]),
                       dict(labels=[*plan["runner"], "nax", "cv-validation", "signing"]), dict(conclusion="failure")):
            with self.assertRaises(ValueError):
                verify(job | change)
        plan = dict(request=dict(backend="candle-cuda"), runner=["self-hosted", "windows"])
        steps[0]["name"] = "Execute exact Candle CUDA proof with independent oracle"
        verify(job | dict(labels=plan["runner"]))
        with self.assertRaises(ValueError):
            verify(job | dict(labels=[*plan["runner"], "nax", "cv-validation"]))

    def test_training_rejects_any_extra_archive_member(self):
        body = io.BytesIO()
        with zipfile.ZipFile(body, "w") as archive:
            archive.writestr("receipt.json", b"{}")
            archive.writestr("raw", b"not approved")
        link = dict(LINK, receipt_sha256=hashlib.sha256(b"{}").hexdigest(),
                    artifact_sha256=hashlib.sha256(body.getvalue()).hexdigest())
        run = dict(id=31, run_attempt=2, head_sha=SHA, event="workflow_dispatch", path=gate.REAL,
                   status="completed", conclusion="success", head_repository=dict(full_name="SceneWorks/inference"))
        artifact = dict(id=41, name="proof-31-2", expired=False, digest="sha256:"+link["artifact_sha256"],
                        workflow_run=dict(id=31, head_sha=SHA))
        with patch.object(gate.actions, "api", side_effect=[run, artifact, body.getvalue()]), \
                self.assertRaisesRegex(ValueError, "archive member"):
            gate.artifact(link, gate.REAL, "proof", "receipt.json", receipt_only=True)
