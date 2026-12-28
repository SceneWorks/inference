"""Metadata-only plan, guard and source-staging checks for the quantized reference."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import os
import struct
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import yaml

from scripts.ci import glimmer_quant_reference as ctrl
from scripts.ci import glimmer_quant_reference_formats as formats
from scripts.ci import glimmer_quant_reference_artifact as artifact
from scripts.check_model_inference_policy import automatic_jobs
from scripts.media_campaign_supervisor import (
    canonical, load_policy, runtime_guarded_admission, SupervisionError,
)


class GlimmerQuantReferenceTests(unittest.TestCase):
    def setUp(self):
        self.ref = dict(source_sha="a" * 40, run_id=321, run_attempt=1, artifact_id=543,
                        artifact_sha256="b" * 64)
        self.source = dict(revision="c" * 40, tree="d" * 40)
        self.request = dict(selection=ctrl.SELECTION, policy=ctrl.POLICY_ID,
                            source_sha=self.source["revision"], download_missing=True,
                            build="int4", mode="w4a8-q4kv", bf16_reference=self.ref)
        self.manifest = json.loads((ctrl.ROOT / ctrl.MODEL_FILES).read_bytes())
        self.model = formats.pinned_model("int4", self.manifest)

    def test_exact_modes_and_coordinate_request(self):
        for build, modes in formats.MODES.items():
            for mode in modes:
                for policy in (ctrl.POLICY_ID, ctrl.GPU1_POLICY_ID):
                    with self.subTest(build=build, mode=mode, policy=policy):
                        ctrl.exact_request(dict(self.request, build=build, mode=mode, policy=policy), self.source["revision"])
        for change in (dict(selection="all"), dict(policy="unbounded"), dict(policy=[]), dict(policy="glimmer-bf16-gpu0-v2"),
                       dict(source_sha="main"),
                       dict(download_missing=False), dict(download_missing=1), dict(build="bf16"),
                       dict(mode="native-bf16kv"), dict(build="nvfp4", mode="w4a8-q4kv"),
                       dict(build="candle_q8", mode="native-bf16kv"), dict(build="mlx_q8", mode="w8a16-bf16kv"),
                       dict(build="mlx_q8", mode="mixed-bf16kv"), dict(mode=[]), dict(build=[]),
                       dict(extra=True), dict(bf16_reference=None),
                       dict(bf16_reference=dict(self.ref, run_id=True)),
                       dict(bf16_reference=dict(self.ref, run_attempt=0)),
                       dict(bf16_reference=dict(self.ref, artifact_sha256="B" * 64)),
                       dict(bf16_reference=dict(self.ref, source_sha="main")),
                       dict(bf16_reference=dict(self.ref, url="https://example.com"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                ctrl.exact_request(dict(self.request, **change), self.source["revision"])
        with self.assertRaises(ValueError):
            ctrl.exact_request(self.request, "e" * 40)

    def test_registered_quant_policies_preserve_bf16_gpu0_contract(self):
        self.assertEqual(ctrl.POLICY_ID, "glimmer-quantized-gpu0-v1")
        self.assertEqual(ctrl.GPU1_POLICY_ID, "glimmer-quantized-gpu1-v1")
        self.assertEqual(ctrl.GPU0, "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0")
        self.assertEqual(ctrl.GPU1, "GPU-e4b79931-7be6-f216-460a-f5405cfafffe")
        self.assertEqual(ctrl.REGISTERED_CUDA_CARDS[ctrl.GPU0], 0)
        self.assertEqual(ctrl.REGISTERED_CUDA_CARDS[ctrl.GPU1], 1)
        self.assertEqual(ctrl.policy_for(ctrl.POLICY_ID), ctrl.bf16.POLICY)
        self.assertEqual(ctrl.policy_for(ctrl.GPU1_POLICY_ID), dict(ctrl.bf16.POLICY, cudaDeviceUuid=ctrl.GPU1))
        self.assertEqual(ctrl.bf16.POLICY["cudaDeviceUuid"], ctrl.GPU0)
        with self.assertRaises(ValueError):
            ctrl.bf16.plan("candle-cuda", dict(selection="glimmer-reference", policy=ctrl.GPU1_POLICY_ID,
                                                 source_sha=self.source["revision"], download_missing=True),
                           self.source["revision"])

    def test_plan_requires_ancestral_bf16_source_and_exact_mode(self):
        files = {ctrl.SCRIPT: "e" * 64, ctrl.ROUTE_KEY: "f" * 64}
        with mock.patch.object(ctrl, "repository_identity", return_value=self.source) as identity, \
                mock.patch.object(ctrl.bf16_artifact, "verify_ancestry") as ancestry, \
                mock.patch.object(ctrl, "closure", return_value=(files, self.model)) as closure, \
                mock.patch.object(ctrl, "stage") as stage:
            document = ctrl.plan(self.request, self.source["revision"])
            identity.assert_called_once_with(self.source["revision"])
            ancestry.assert_called_once_with(self.ref["source_sha"], self.source["revision"])
            closure.assert_called_once_with("int4")
            stage.assert_not_called()
            self.assertEqual(document["model"], self.model)
            self.assertEqual(document["source"], self.source)
            self.assertEqual(document["policy"], ctrl.bf16.POLICY)
            self.assertEqual(document["runner"], ctrl.RUNNERS["candle-cuda"])
            self.assertEqual(document["reference_script_sha256"], files[ctrl.SCRIPT])
            self.assertEqual(document["caller_route"], ctrl.route_identity(self.source["revision"], files))
            self.assertEqual(ctrl.plan_sha256(document), hashlib.sha256(canonical(document)).hexdigest())
            ancestry.side_effect = ValueError("changed BF16 source")
            with self.assertRaisesRegex(ValueError, "changed BF16 source"):
                ctrl.plan(self.request, self.source["revision"])
            self.assertEqual(closure.call_count, 1)

    def test_gpu1_plan_binds_request_and_selected_policy(self):
        files = {ctrl.SCRIPT: "e" * 64, ctrl.ROUTE_KEY: "f" * 64}
        with mock.patch.object(ctrl, "repository_identity", return_value=self.source), \
                mock.patch.object(ctrl.bf16_artifact, "verify_ancestry"), \
                mock.patch.object(ctrl, "closure", return_value=(files, self.model)):
            original = ctrl.plan(self.request, self.source["revision"])
            request = dict(self.request, policy=ctrl.GPU1_POLICY_ID)
            gpu1 = ctrl.plan(request, self.source["revision"])
        self.assertEqual(gpu1, dict(original, request=request, policy=ctrl.policy_for(ctrl.GPU1_POLICY_ID)))
        self.assertNotEqual(ctrl.plan_sha256(gpu1), ctrl.plan_sha256(original))

    def test_quant_closure_fingerprints_selected_row_without_whole_manifest(self):
        inherited = {ctrl.bf16.SCRIPT: "1" * 64, ctrl.MODEL_FILES + "#bf16": "2" * 64}
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-closure-") as directory:
            root = Path(directory)
            manifest_path = root / ctrl.MODEL_FILES
            manifest_path.parent.mkdir(parents=True)
            manifest_path.write_text(json.dumps(self.manifest), encoding="utf-8")
            for name in ctrl.CLOSURE:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name, encoding="utf-8")
            caller = (ctrl.ROOT / ctrl.CALLER_WORKFLOW).read_text(encoding="utf-8")
            caller_path = root / ctrl.CALLER_WORKFLOW
            caller_path.write_text(caller, encoding="utf-8")
            with mock.patch.object(ctrl, "ROOT", root), \
                    mock.patch.object(ctrl.bf16, "closure", side_effect=lambda: (dict(inherited), {})):
                initial, model = ctrl.closure("int4")
                self.assertEqual(model, self.model)
                self.assertTrue(all(initial[k] == v for k, v in inherited.items()))
                self.assertNotIn(ctrl.MODEL_FILES, initial)
                self.assertTrue(set(ctrl.CLOSURE) <= initial.keys())
                self.assertIn(ctrl.ROUTE_KEY, initial)
                self.assertNotIn(ctrl.CALLER_WORKFLOW, initial)
                unrelated = caller.replace("glimmer-q8, glimmer-quant-reference", "glimmer-q8, unrelated-future, glimmer-quant-reference")
                self.assertNotEqual(caller, unrelated)
                caller_path.write_text(unrelated, encoding="utf-8")
                self.assertEqual(ctrl.closure("int4"), (initial, model))
                for changed_route in (caller.replace("request: ${{ inputs.glimmer_quant_reference_request }}",
                                                     "request: ${{ inputs.glimmer_bridge_request }}"),
                                      caller.replace("needs: validate-selection\n    if: github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-quant-reference'",
                                                     "if: github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-quant-reference'"),
                                      caller.replace("    ${{ github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-quant-reference' &&",
                                                     "    ${{ github.event_name == 'workflow_dispatch' && inputs.profile == 'glimmer-q8' &&")):
                    self.assertNotEqual(caller, changed_route)
                    caller_path.write_text(changed_route, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        ctrl.closure("int4")
                caller_path.write_text(caller, encoding="utf-8")
                another_build = deepcopy(self.manifest)
                another_build["builds"].append(dict(build="mlx_q8"))
                manifest_path.write_text(json.dumps(another_build), encoding="utf-8")
                self.assertEqual(ctrl.closure("int4"), (initial, model))
                selected, = [row for row in another_build["builds"] if row["build"] == "int4"]
                selected["reference_adapter_digest"] = "sha256:" + "a" * 64
                manifest_path.write_text(json.dumps(another_build), encoding="utf-8")
                changed, _ = ctrl.closure("int4")
                self.assertNotEqual(initial[ctrl.MODEL_FILES + "#int4"], changed[ctrl.MODEL_FILES + "#int4"])
                self.assertEqual(initial[ctrl.MODEL_FILES + "#bf16"], changed[ctrl.MODEL_FILES + "#bf16"])
                (root / ctrl.WORKFLOW).write_text("changed", encoding="utf-8")
                self.assertNotEqual(changed[ctrl.WORKFLOW], ctrl.closure("int4")[0][ctrl.WORKFLOW])

    def test_missing_q8_manifest_row_refuses_before_staging(self):
        manifest = {"builds": [row for row in self.manifest["builds"] if row["build"] not in {"mlx_q8", "candle_q8"}]}
        for build in ("mlx_q8", "candle_q8"):
            with self.subTest(build=build), self.assertRaisesRegex(ValueError, "exactly one immutable"):
                formats.pinned_model(build, manifest)

    def test_stage_exact_snapshot_streams_member_hashes_and_detects_changes(self):
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-stage-") as directory:
            hub = Path(directory).resolve() / "hub"
            hub.mkdir()
            model = dict(build="int4", repo="meta-models/fixture", revision="f" * 40,
                         sha256={"config.json": hashlib.sha256(b"{}").hexdigest(),
                                 "model.safetensors": hashlib.sha256(b"packed").hexdigest()})
            expected = hub / "models--meta-models--fixture" / "snapshots" / model["revision"]

            def materialize(source, snapshot, download, *, download_root):
                self.assertEqual(source["repository"], model["repo"])
                self.assertEqual(source["revision"], model["revision"])
                self.assertEqual(set(source["expected_files"]), set(model["sha256"]))
                self.assertEqual(source["expected_files"], source["download_files"])
                self.assertEqual(snapshot, expected)
                self.assertEqual(download_root, hub)
                self.assertIs(download, ctrl.download_snapshot)
                expected.mkdir(parents=True)
                (expected / "config.json").write_bytes(b"{}")
                (expected / "model.safetensors").write_bytes(b"packed")

            with mock.patch.object(ctrl, "runner_hub_cache", return_value=hub), \
                    mock.patch.object(ctrl, "ensure_snapshot", side_effect=materialize) as stage:
                self.assertEqual(ctrl.stage(model), expected)
                stage.assert_called_once()
                (expected / "model.safetensors").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "unsealed quantized checkpoint"):
                    ctrl.verify_source_bytes(expected, model, hub)
                with mock.patch.object(ctrl, "runner_cache_snapshot", return_value=hub.parent / "escape"):
                    with self.assertRaisesRegex(ValueError, "escapes the fleet Hub cache"):
                        ctrl.stage(model)
                with self.assertRaisesRegex(ValueError, "invalid quantized checkpoint member"):
                    ctrl.stage(dict(model, sha256={"../outside": "1" * 64}))
                stage.assert_called_once()

    def test_stage_rejects_member_resolved_outside_fleet_cache(self):
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-link-") as directory:
            root = Path(directory).resolve()
            hub = root / "hub"
            snapshot = hub / "snapshot"
            snapshot.mkdir(parents=True)
            outside = root / "outside"
            outside.write_text("outside", encoding="utf-8")
            try:
                (snapshot / "config.json").symlink_to(outside)
            except OSError:
                self.skipTest("host does not permit symbolic links")
            model = dict(sha256={"config.json": ctrl.digest(outside)})
            with self.assertRaisesRegex(ValueError, "unsealed quantized checkpoint"):
                ctrl.verify_source_bytes(snapshot, model, hub)

    def environment(self, root, request_plan):
        workspace = root / "workspace"
        workspace.mkdir()
        checkout = workspace / "glimmer-quant-src-12345-2"
        checkout.mkdir()
        event = root / "event.json"
        event.write_text(json.dumps({"inputs": {"profile": ctrl.SELECTION, ctrl.CALLER_INPUT: json.dumps(self.request)}}), encoding="utf-8")
        ref = "refs/heads/feature/sw-f411-glimmer-1-5"
        env = dict(GITHUB_REF=ref, GITHUB_EVENT_PATH=str(event), GITHUB_WORKFLOW_SHA=self.source["revision"],
                   GITHUB_WORKFLOW_REF=f"SceneWorks/inference/{ctrl.CALLER_WORKFLOW}@{ref}", GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_ACTIONS="true", GITHUB_REPOSITORY="SceneWorks/inference",
                   MODEL_PROOF_RUNNER_ENVIRONMENT="self-hosted", GITHUB_RUN_ID="12345", GITHUB_RUN_ATTEMPT="2",
                   GITHUB_WORKSPACE=str(workspace), GLIMMER_QUANT_CWD=checkout.name, RUNNER_TEMP=str(root),
                   GITHUB_SHA=self.source["revision"], GLIMMER_QUANT_PLAN_SHA256=ctrl.plan_sha256(request_plan))
        return checkout, env

    def test_run_checkout_requires_fresh_run_attempt_and_self_hosted_route(self):
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-route-") as directory:
            checkout, env = self.environment(Path(directory).resolve(), {})
            self.assertEqual(ctrl.require_run_checkout(checkout, env, checkout), (12345, 2))
            for change in (dict(GITHUB_RUN_ATTEMPT="1"), dict(GITHUB_REPOSITORY="foreign/repo"),
                           dict(GITHUB_EVENT_NAME="pull_request"), dict(MODEL_PROOF_RUNNER_ENVIRONMENT="github-hosted"),
                           dict(GLIMMER_QUANT_CWD="."), dict(GITHUB_RUN_ID="0")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    ctrl.require_run_checkout(checkout, dict(env, **change), checkout)
            with self.assertRaises(ValueError):
                ctrl.require_run_checkout(checkout, env, checkout.parent)

    def test_dispatch_caller_binds_actual_workflow_ref_source_profile_and_request(self):
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-caller-") as directory:
            _, env = self.environment(Path(directory).resolve(), {})
            ctrl.require_dispatch_caller(env, self.request, self.source["revision"])
            for change in (dict(GITHUB_EVENT_NAME="workflow_call"), dict(GITHUB_WORKFLOW_SHA="a" * 40),
                           dict(GITHUB_WORKFLOW_REF=env["GITHUB_WORKFLOW_REF"].replace(ctrl.CALLER_WORKFLOW, ctrl.WORKFLOW)),
                           dict(GITHUB_REF="refs/pull/99/merge"), dict(GITHUB_WORKFLOW_REF=""),
                           dict(GITHUB_EVENT_PATH="")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    ctrl.require_dispatch_caller(dict(env, **change), self.request, self.source["revision"])
            event_file = Path(env["GITHUB_EVENT_PATH"])
            for profile, request in (("glimmer-q8", self.request), (ctrl.SELECTION, dict(self.request, build="nvfp4")),
                                     (ctrl.SELECTION, dict(self.request, policy=ctrl.GPU1_POLICY_ID))):
                event_file.write_text(json.dumps({"inputs": {"profile": profile, ctrl.CALLER_INPUT: json.dumps(request)}}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "profile/request differs"):
                    ctrl.require_dispatch_caller(env, self.request, self.source["revision"])

    def valid_evidence(self, directory, policy_id=ctrl.POLICY_ID):
        policy = ctrl.policy_for(policy_id)
        uuid = policy["cudaDeviceUuid"]
        policy_path = directory / "policy-fixture.json"
        policy_path.write_text(json.dumps(policy), encoding="utf-8")
        admission = runtime_guarded_admission(load_policy(policy_path))
        admission.update(hostAvailableBytes=policy["childFootprintCapBytes"] + policy["hostFreeReserveBytes"],
                         gpuAvailableBytes=policy["childGpuCapBytes"] + policy["gpuFreeReserveBytes"])
        owned = dict(scope="supervisor-owned-windows-job", root_pid=543, root_returncode=0, waited_returncode=0,
                     job_member_pids=[], owned_pids=[])
        supervision = dict(device_claim=dict(device_uuid=uuid, physical_index=ctrl.REGISTERED_CUDA_CARDS[uuid], lease_released=True,
                                             post_execution_verified=True, owned_execution_completion=owned),
                           process=dict(pid=543, returncode=0, owned_completion=owned, admission=admission,
                                        peak_host_bytes=40 * bf16_gib(), host_free_at_launch=admission["hostAvailableBytes"],
                                        gpu_free_at_launch=admission["gpuAvailableBytes"], peak_gpu_bytes=None,
                                        samples=[dict(phase="process-sample", peak_bytes=36 * bf16_gib()),
                                                 dict(phase="cuda-global-used-upper-bound-sample", cudaDeviceUuid=uuid,
                                                      gpuFreeBytes=62 * bf16_gib(), globalUsedUpperBoundBytes=34 * bf16_gib(),
                                                      childGlobalUsedGrowthBytes=32 * bf16_gib())]))
        device = dict(uuid=uuid, ordinal=0, visible=1, name="fixture GPU", cuda="13.0",
                      total_bytes=96 * bf16_gib(), peak_allocated_bytes=26 * bf16_gib(),
                      peak_reserved_bytes=32 * bf16_gib(), operator_witnesses=["fixture"],
                      real=dict(passes=14, tensor_count=self.model["tensor_count"], live_tensor_bytes=self.model["live_tensor_bytes"],
                                allocated_after_load_bytes=20 * bf16_gib()))
        return device, supervision

    def test_execution_requires_owned_completion_and_complete_format_evidence(self):
        for policy_id, other_id in ((ctrl.POLICY_ID, ctrl.GPU1_POLICY_ID), (ctrl.GPU1_POLICY_ID, ctrl.POLICY_ID)):
            with self.subTest(policy=policy_id):
                self.check_execution_evidence(policy_id, other_id)

    def check_execution_evidence(self, policy_id, other_id):
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-receipt-") as directory:
            device, supervision = self.valid_evidence(Path(directory), policy_id)
            other_uuid = ctrl.policy_for(other_id)["cudaDeviceUuid"]

            def verify(device, supervision):
                ctrl.verify_execution(device, supervision, self.model, policy_id)

            verify(device, supervision)
            with self.assertRaises(ValueError):
                ctrl.verify_execution(device, supervision, self.model, other_id)
            for change in (dict(uuid="GPU-foreign"), dict(uuid=other_uuid), dict(visible=2), dict(ordinal=True), dict(ordinal=1),
                           dict(operator_witnesses=[]), dict(peak_reserved_bytes=ctrl.POLICY["childGpuCapBytes"] + 1),
                           dict(real=dict(device["real"], passes=13)), dict(real=dict(device["real"], tensor_count=1)),
                           dict(real=dict(device["real"], live_tensor_bytes=1))):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify(dict(device, **change), supervision)
            for change in (dict(lease_released=False), dict(post_execution_verified=False), dict(device_uuid=other_uuid),
                           dict(physical_index=ctrl.REGISTERED_CUDA_CARDS[other_uuid]),
                           dict(owned_execution_completion=dict(supervision["device_claim"]["owned_execution_completion"],
                                                                owned_pids=[123]))):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify(device, dict(supervision, device_claim=dict(supervision["device_claim"], **change)))
            mutated = deepcopy(supervision)
            mutated["process"]["admission"]["cudaDeviceUuid"] = other_uuid
            with self.assertRaises(ValueError):
                verify(device, mutated)
            mutated = deepcopy(supervision)
            mutated["process"]["admission"]["policySha256"] = hashlib.sha256(canonical(ctrl.policy_for(other_id))).hexdigest()
            with self.assertRaises(SupervisionError):
                verify(device, mutated)
            mutated = deepcopy(supervision)
            mutated["process"]["admission"]["deadlineSeconds"] += 1
            with self.assertRaises(ValueError):
                verify(device, mutated)
            mutated = deepcopy(supervision)
            mutated["process"]["peak_host_bytes"] = ctrl.POLICY["childFootprintCapBytes"] + 1
            with self.assertRaises(ValueError):
                verify(device, mutated)
            for change in (dict(cudaDeviceUuid="GPU-foreign"), dict(cudaDeviceUuid=other_uuid), dict(gpuFreeBytes=0),
                           dict(childGlobalUsedGrowthBytes=ctrl.POLICY["childGpuCapBytes"] + 1)):
                mutated = deepcopy(supervision)
                mutated["process"]["samples"][1].update(change)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    verify(device, mutated)
            mutated = deepcopy(supervision)
            mutated["process"]["samples"].pop()
            with self.assertRaises(ValueError):
                verify(device, mutated)

    def document(self):
        files = {ctrl.SCRIPT: "1" * 64, ctrl.ROUTE_KEY: "2" * 64}
        return dict(source=self.source, policy=ctrl.policy_for(self.request["policy"]), request=self.request, model=self.model,
                    reference_files=files, reference_script_sha256=files[ctrl.SCRIPT],
                    caller_route=ctrl.route_identity(self.source["revision"], files))

    def test_plan_hash_mismatch_stops_before_reference_or_checkpoint_download(self):
        document = self.document()
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-plan-refusal-") as directory:
            checkout, env = self.environment(Path(directory).resolve(), document)
            env["GLIMMER_QUANT_PLAN_SHA256"] = "a" * 64
            with mock.patch.object(ctrl, "ROOT", checkout), mock.patch.object(ctrl.Path, "cwd", return_value=checkout), \
                    mock.patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), \
                    mock.patch.object(ctrl, "stage") as stage, mock.patch.object(ctrl.bf16_artifact, "fetch") as fetch:
                with self.assertRaisesRegex(ValueError, "hosted metadata plan"):
                    ctrl.run(document)
                stage.assert_not_called()
                fetch.assert_not_called()

    def test_cross_gpu_plan_policy_refuses_even_with_resealed_plan_hash(self):
        document = self.document()
        document["policy"] = ctrl.policy_for(ctrl.GPU1_POLICY_ID)
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-policy-refusal-") as directory:
            checkout, env = self.environment(Path(directory).resolve(), document)
            with mock.patch.object(ctrl, "ROOT", checkout), mock.patch.object(ctrl.Path, "cwd", return_value=checkout), \
                    mock.patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), \
                    mock.patch.object(ctrl, "stage") as stage, mock.patch.object(ctrl.bf16_artifact, "fetch") as fetch:
                with self.assertRaisesRegex(ValueError, "selected CUDA policy"):
                    ctrl.run(document)
                stage.assert_not_called()
                fetch.assert_not_called()

    def test_supervision_refusal_only_publishes_unaccepted_diagnostic(self):
        document = self.document()
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-guard-refusal-") as directory:
            root = Path(directory).resolve()
            checkout, env = self.environment(root, document)
            error = SupervisionError("child-footprint", "owned child exceeded cap")
            error.pid = 321
            with mock.patch.object(ctrl, "ROOT", checkout), mock.patch.object(ctrl.Path, "cwd", return_value=checkout), \
                    mock.patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), \
                    mock.patch.object(ctrl.bf16_artifact, "fetch", return_value="6" * 64) as fetch, \
                    mock.patch.object(ctrl, "stage", return_value=root) as stage, \
                    mock.patch.object(ctrl, "offline_environment", return_value={}), \
                    mock.patch.object(ctrl, "guarded", side_effect=error):
                with self.assertRaises(SupervisionError):
                    ctrl.run(document)
                fetch.assert_called_once_with(self.ref, root / "glimmer-quant-work-12345-2" / "bf16-reference")
                stage.assert_called_once_with(self.model)
            report = root / "glimmer-quant-diagnostic-12345-2" / "unaccepted.json"
            self.assertFalse(json.loads(report.read_bytes())["accepted"])
            self.assertTrue(report.with_suffix(".json.sha256").is_file())
            self.assertFalse((root / "glimmer-quant-reference-12345-2" / "receipt.json").exists())

    def test_successful_producer_binds_bf16_source_child_and_verified_receipt(self):
        for policy_id in (ctrl.POLICY_ID, ctrl.GPU1_POLICY_ID):
            with self.subTest(policy=policy_id):
                self.request["policy"] = policy_id
                self.check_successful_producer(policy_id)

    def check_successful_producer(self, policy_id):
        document = self.document()
        selected = ctrl.policy_for(policy_id)
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-guard-accepted-") as directory:
            root = Path(directory).resolve()
            checkout, env = self.environment(root, document)
            device, supervision = self.valid_evidence(root, policy_id)
            work = root / "glimmer-quant-work-12345-2"
            out = root / "glimmer-quant-reference-12345-2"
            snapshot = root / "snapshot"
            sealed_bf16 = "6" * 64
            seal = mock.Mock()

            def child(argv, backend, policy, scratch, offline, *, label):
                self.assertEqual(argv, [sys.executable, "-I", str(checkout / ctrl.SCRIPT),
                                        str(work / "plan.json"), str(snapshot), str(out), str(work / "bf16-reference")])
                self.assertEqual(backend, "candle-cuda")
                self.assertEqual(policy.cuda_device_uuid, selected["cudaDeviceUuid"])
                self.assertEqual(policy.canonical_bytes, canonical(selected))
                self.assertEqual(scratch, work)
                self.assertEqual(label, "reference")
                self.assertEqual(offline["NVIDIA_TF32_OVERRIDE"], "0")
                ctrl.write(out / "manifest.json", {"fixture": True})
                ctrl.write(out / "device.json", device)
                return supervision

            # The artifact verifier is the separate format-owned implementation. This
            # wiring test establishes the invocation and sealed receipt without loading a tensor.
            verifier = SimpleNamespace(verify_directory=seal)
            with mock.patch.dict(sys.modules, {"scripts.ci.glimmer_quant_reference_artifact": verifier}), \
                    mock.patch.object(ctrl, "ROOT", checkout), mock.patch.object(ctrl.Path, "cwd", return_value=checkout), \
                    mock.patch.object(ctrl, "os", SimpleNamespace(name="nt", environ=env)), \
                    mock.patch.object(ctrl.bf16_artifact, "fetch", return_value=sealed_bf16) as fetch, \
                    mock.patch.object(ctrl.bf16_artifact, "verify_directory", return_value=sealed_bf16) as reverify, \
                    mock.patch.object(ctrl, "stage", return_value=snapshot), \
                    mock.patch.object(ctrl, "verify_source_bytes") as source_bytes, \
                    mock.patch.object(ctrl, "runner_hub_cache", return_value=root), \
                    mock.patch.object(ctrl, "plan", return_value=document) as replay, \
                    mock.patch.object(ctrl, "offline_environment", return_value={}), \
                    mock.patch.object(ctrl, "guarded", side_effect=child), mock.patch("builtins.print"):
                ctrl.run(document)
                fetch.assert_called_once_with(self.ref, work / "bf16-reference")
                reverify.assert_called_once_with(work / "bf16-reference", self.ref["source_sha"], 321, 1)
                replay.assert_called_once_with(self.request, self.source["revision"])
                source_bytes.assert_called_once_with(snapshot, self.model, root)
                seal.assert_called_once_with(out, self.source["revision"], 12345, 2, work / "bf16-reference")
            receipt = json.loads((out / "receipt.json").read_bytes())
            self.assertEqual(receipt["source_sha"], self.source["revision"])
            self.assertEqual(receipt["request"], self.request)
            self.assertEqual(receipt["caller_route"], document["caller_route"])
            self.assertEqual(receipt["bf16_receipt_sha256"], sealed_bf16)
            self.assertEqual(receipt["manifest_sha256"], ctrl.digest(out / "manifest.json"))
            self.assertEqual(receipt["model"], self.model)
            self.assertEqual(receipt["policy"], selected)
            self.assertEqual(receipt["device"], device)
            self.assertEqual(receipt["supervision"], supervision)
            self.assertFalse((root / "glimmer-quant-diagnostic-12345-2").exists())

    def test_workflow_hosted_plan_hash_matches_producer_canonicalization(self):
        workflow = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding="utf-8"))
        hosted = next(s for s in workflow["jobs"]["plan"]["steps"] if s.get("id") == "plan")
        # Evaluate only the hosted step's metadata-output snippet against a fixture.
        script = hosted["run"].split("<<'PYTHON'\n", 1)[1].rsplit("\nPYTHON", 1)[0]
        with tempfile.TemporaryDirectory(prefix="glimmer-quant-workflow-hash-") as directory:
            root = Path(directory)
            plan = dict(self.document(), runner=ctrl.RUNNERS["candle-cuda"])
            ctrl.write(root / "glimmer-quant-plan.json", plan)
            output = root / "outputs"
            with mock.patch.dict(os.environ, {"RUNNER_TEMP": directory, "GITHUB_OUTPUT": str(output)}):
                exec(compile(script, str(ctrl.WORKFLOW), "exec"), {})
            fields = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
            self.assertEqual(fields["sha256"], ctrl.plan_sha256(plan))
            self.assertEqual(json.loads(fields["runner"]), ctrl.RUNNERS["candle-cuda"])

    def test_workflow_is_manual_and_binds_isolated_checkout_and_plan(self):
        workflow = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text(encoding="utf-8"))
        self.assertEqual(set(workflow[True]), {"workflow_call"})
        request_input = workflow[True]["workflow_call"]["inputs"]["request"]
        self.assertEqual(request_input["type"], "string")
        self.assertIs(request_input["required"], True)
        caller = yaml.safe_load((ctrl.ROOT / ctrl.CALLER_WORKFLOW).read_text(encoding="utf-8"))
        inputs = caller[True]["workflow_dispatch"]["inputs"]
        self.assertLessEqual(len(inputs), 25)
        self.assertIn(ctrl.SELECTION, inputs["profile"]["options"])
        call = caller["jobs"][ctrl.SELECTION]
        self.assertEqual(call["needs"], "validate-selection")
        self.assertEqual(call["uses"], "./" + ctrl.WORKFLOW)
        self.assertEqual(call["with"], {"request": "${{ inputs.glimmer_quant_reference_request }}"})
        self.assertEqual(call["permissions"], {"contents": "read", "actions": "read"})
        selected = automatic_jobs(caller, "workflow_dispatch", {"inputs.profile": {ctrl.SELECTION}})
        self.assertEqual({job for job, runs in selected.items() if runs}, {"validate-selection", ctrl.SELECTION})
        for event in ("push", "pull_request", "schedule"):
            self.assertFalse(automatic_jobs(caller, event).get(ctrl.SELECTION, True))
        self.assertNotIn("concurrency", workflow)
        jobs = workflow["jobs"]
        self.assertEqual(jobs["plan"]["runs-on"], "ubuntu-latest")
        for job in jobs.values():
            self.assertEqual(job["if"], "github.event_name == 'workflow_dispatch'")
        self.assertEqual(jobs["reference"]["runs-on"], "${{ fromJSON(needs.plan.outputs.runner) }}")
        self.assertEqual(jobs["reference"]["needs"], "plan")
        producer = next(s for s in jobs["reference"]["steps"] if s.get("name", "").startswith("Generate pinned"))
        self.assertEqual(producer["working-directory"], "${{ env.GLIMMER_QUANT_CWD }}")
        self.assertEqual(producer["env"]["GLIMMER_QUANT_PLAN_SHA256"], "${{ needs.plan.outputs.sha256 }}")
        self.assertIn("--execute --request-env MODEL_PROOF_REQUEST", producer["run"])
        for job in jobs.values():
            checkout = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@"))
            self.assertEqual(checkout["with"]["ref"], "${{ github.sha }}")
            self.assertEqual(checkout["with"]["fetch-depth"], 0)
            self.assertIs(checkout["with"]["persist-credentials"], False)
        reference_checkout = next(s for s in jobs["reference"]["steps"] if s.get("uses", "").startswith("actions/checkout@"))
        self.assertEqual(reference_checkout["with"]["path"], "${{ env.GLIMMER_QUANT_CWD }}")
        self.assertNotIn(ctrl.WORKFLOW, ctrl.bf16.CLOSURE)
        self.assertNotIn(ctrl.CALLER_WORKFLOW, ctrl.bf16.CLOSURE)


def bf16_gib():
    return ctrl.bf16.GIB


class QuantFormatMetadataTests(unittest.TestCase):
    def test_frozen_exact_header_counts_and_distinct_kv_modes(self):
        expected = {"int4": (2772, 16019885056), "nvfp4": (2778, 17401086400),
                    "mlx_q8": (2664, 40852170752), "candle_q8": (1436, 46594820096)}
        for build, (count, payload) in expected.items():
            headers = formats.expected_headers(build)
            self.assertEqual(len(headers), count)
            self.assertEqual(sum(formats.WIDTH[dt] * math.prod(shape)
                                 for dt, shape in headers.values()), payload)
        self.assertEqual(formats.INDEX_TOTAL_SIZE["nvfp4"], 17401429896)
        self.assertEqual(formats.expected_headers("mlx_q8")["lm_head.weight"], ["U32", [202048, 1664]])
        dense = formats.expand("bf16")
        mlx = formats.expected_headers("mlx_q8")
        self.assertEqual(sum(dt == "U32" for dt, _ in mlx.values()), 614)
        for layer in range(52):
            for matrix in ("self_attn.o_proj", "mlp.down_proj"):
                name = f"model.language_model.layers.{layer}.{matrix}"
                self.assertEqual(mlx[name + ".weight"], dense[name + ".weight"])
                self.assertNotIn(name + ".scales", mlx)
                self.assertNotIn(name + ".biases", mlx)
        candle = formats.expected_headers("candle_q8")
        for name in ("lm_head.weight", "model.language_model.embed_tokens.weight"):
            self.assertEqual(candle[name], ["BF16", [202048, 6656]])
        self.assertEqual(sum(dt == "U8" for dt, _ in candle.values()), 104)
        self.assertEqual(formats.expected_headers("mlx_q8")["lm_head.scales"], ["BF16", [202048, 208]])
        for name, (dtype, _) in candle.items():
            if dtype == "U8":
                self.assertTrue(name.endswith((".mlp.gate_proj.weight", ".mlp.up_proj.weight")))
        self.assertTrue(all(dt == "BF16" for key, (dt, _) in candle.items() if key.startswith("model.vision")))
        self.assertEqual(len(formats.MODES["int4"]), 4)
        self.assertIn("mixed-bf16kv", formats.MODES["nvfp4"])

    def test_header_only_bounds_duplicate_and_extent_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            def make(header, payload):
                path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
            make(b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}', b"\x01\x02")
            self.assertEqual(formats.read_shard_header(path), {"w": ["U8", [2]]})
            for header in (b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,3]}}',
                           b'{"w":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}',
                           b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"w":{}}'):
                make(header, b"\x01\x02")
                with self.assertRaises((ValueError, KeyError)):
                    formats.read_shard_header(path)

    def test_exact_prepared_q8_identity_and_format_documents(self):
        manifest = json.loads((ctrl.ROOT / ctrl.MODEL_FILES).read_bytes())
        base = ctrl.bf16.pinned_build(manifest)
        for build in ("mlx_q8", "candle_q8"):
            backend = build.removesuffix("_q8")
            geometry = formats.q8_precision(build)
            names = {k for k in base['sha256'] if k.endswith(".safetensors")} | set(formats.SOURCE_SIDECARS) | {
                "config.json", "model.safetensors.index.json", "PRECISION.json", "SOURCE_REVISION.json", "README.md"}
            rows = [dict(path=name, sha256=formats.SOURCE_SIDECARS.get(name, "a" * 64), size=1) for name in sorted(names)]
            repo = "candle-q8-v4" if backend == "candle" else "mlx-q8-v3"
            fake = {"builds": [r for r in manifest["builds"] if r["build"] != build] + [
                dict(build=build, repository=f"SceneWorks/muse-glimmer-1.5-30b-{repo}", revision="b" * 40, files=rows)]}
            selected = formats.pinned_model(build, fake)
            for suffix in (("", "-v2", "-v3") if backend == "candle" else ("", "-v2")):
                fake["builds"][-1]["repository"] = f"SceneWorks/muse-glimmer-1.5-30b-{backend}-q8{suffix}"
                with self.assertRaisesRegex(ValueError, "foreign Q8"):
                    formats.pinned_model(build, fake)
            cfg = deepcopy(json.loads((formats.DATA / "geometry.json").read_bytes())["publisher"]["bf16"]["config"])
            cfg["quantization"] = {"bits": 8, "group_size": 32} if backend == "mlx" else {"bits": 8, "storage": "ggml"}
            census = ((104, 1332, 13822328832, 15954297856) if backend == "candle" else (614, 822, 21372665856, 8403960832))
            precision = dict(backend=backend, recipe=formats.Q8_RECIPES[backend], packed=census[0], retained=census[1],
                             packed_values=census[2], retained_values=census[3], tensors=geometry)
            self.assertEqual(formats.digest(precision), formats.pinned_model(build, manifest)["sha256"]["PRECISION.json"])
            receipt = dict(schema_version=1, build=build, backend=backend, tier="q8", producer="SceneWorks/inference",
                           source_repo=base["repo"], source_revision=base["revision"], source_config_sha256=base["sha256"]["config.json"],
                           source_index_sha256=base["sha256"]["model.safetensors.index.json"],
                           source_files={**base["sha256"], **formats.SOURCE_SIDECARS}, producer_revision="c"*40,
                           producer_tree="d"*40, cargo_lock_sha256="e"*64, license="Apache-2.0", usage_policy="USAGE_POLICY.md",
                           command=("GLIMMER_Q8_RECIPE=mlx-q8-v3 prepare_glimmer_mlx_q8 <source> <output>"
                                    if backend == "mlx" else "prepare_glimmer_candle_q8 <source> <output>"),
                           recipe=precision["recipe"],
                           files=[r for r in rows if r["path"] != "SOURCE_REVISION.json"])
            if backend == "mlx":
                legacy = dict(receipt, command="prepare_glimmer_mlx_q8 <source> <output>")
                with self.assertRaises(ValueError):
                    formats.verify_q8_documents(build, precision, legacy, cfg, base, selected)
            producer = formats.verify_q8_documents(build, precision, receipt, cfg, base, selected)
            revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=formats.ROOT).decode().strip()
            tree = subprocess.check_output(["git", "rev-parse", "HEAD^{tree}"], cwd=formats.ROOT).decode().strip()
            lock = subprocess.check_output(["git", "show", "HEAD:Cargo.lock"], cwd=formats.ROOT)
            producer.update(producer_revision=revision, producer_tree=tree, cargo_lock_sha256=hashlib.sha256(lock).hexdigest())
            formats.verify_q8_producer(producer, revision, selected)
            with self.assertRaises(ValueError):
                formats.verify_q8_producer(dict(producer, producer_tree="1"*40), revision, selected)
            for mutation in (dict(receipt, source_revision="f" * 40), dict(receipt, recipe="alternate"),
                             dict(receipt, files=receipt["files"][:-1])):
                with self.assertRaises(ValueError):
                    formats.verify_q8_documents(build, precision, mutation, cfg, base, selected)
            malformed = deepcopy(precision)
            malformed["tensors"]["lm_head.weight"]["source"][1][0] += 1
            with self.assertRaises(ValueError):
                formats.verify_q8_documents(build, malformed, receipt, cfg, base, selected)

    def test_exact_shape_inventory_and_operator_equation_digests(self):
        self.assertEqual(formats.MODES["candle_q8"], ("w8a16-bf16kv",))
        witness, = formats.operator_expected("candle_q8")
        self.assertEqual(witness["name"], "ggml_q8_0_w8a16")
        fixture = witness["fixture"]
        self.assertEqual(fixture["input"][2:5], [127., .125, .5])
        self.assertEqual(fixture["stored_fp16_scale"], 1025 / 4096)
        self.assertEqual(fixture["dot"], 15.9375)
        observed = artifact.cases()
        self.assertEqual(sum(artifact.matrix_shapes(c)["logits"][0] for c in observed), 48)
        for c in observed:
            shapes = artifact.matrix_shapes(c)
            self.assertEqual([k for k in shapes if k.startswith("tap")], [f"tap{i}" for i in formats.TAP_LAYERS])
            self.assertEqual(shapes["tap49"], [shapes["logits"][0], 6656])
        bytes_ = 8 * sum(math.prod(shape) for c in observed for shape in artifact.matrix_shapes(c).values())
        self.assertLess(bytes_, artifact.MAX_BYTES)
        for build in formats.MODES:
            for w in formats.operator_expected(build):
                if "projections" in w:
                    self.assertEqual([item["shape"][0] for item in w["projections"]], [1, 8, 9, 1025])
                    self.assertEqual(w["projections"][0]["sha256"], hashlib.sha256(struct.pack("<f", w["fixture"]["dot"]) * 16).hexdigest())

    def test_format_parity_and_bf16_fidelity_independent_comparisons(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            primary, shadow, base = (root / label for label in ("primary", "shadow", "bf16"))
            p = [1., 2., 3., 4., 5.] * 2
            primary.write_bytes(struct.pack("<10f", *p))
            shadow.write_bytes(struct.pack("<10f", *p))
            base.write_bytes(struct.pack("<10f", *[2., 4., 6., 8., 10.] * 2))
            limits, top, margin, quality = artifact.analyze_matrix(primary, shadow, [2, 5], base, [4])
            self.assertEqual(limits, {"max_abs": 0., "rmse": 0., "cosine_distance": 0.})
            self.assertEqual(top, [4, 4])
            self.assertEqual(margin, [1., 1.])
            self.assertAlmostEqual(quality["max_relative_rmse"], .5)
            self.assertAlmostEqual(quality["max_relative_abs"], .5)
            self.assertGreater(quality["max_case_mean_kl_nats"], 0.)
            case = artifact.cases()[0]
            result = dict(case)
            result.update({k: (dict(bf16_fidelity=quality) if k == "logits" else {}) for k in artifact.matrix_shapes(case)})
            self.assertFalse(artifact.fidelity_decision("mlx_q8", [result])["passed"])
            self.assertIsNone(artifact.fidelity_decision("int4", [result])["passed"])
            shadow.write_bytes(struct.pack("<10f", *p[:-1], float("nan")))
            with self.assertRaises(ValueError):
                artifact.analyze_matrix(primary, shadow, [2, 5])

    def test_reference_artifact_refuses_resealed_limits_and_native_rows(self):
        for policy_id, other_id in ((ctrl.POLICY_ID, ctrl.GPU1_POLICY_ID), (ctrl.GPU1_POLICY_ID, ctrl.POLICY_ID)):
            with self.subTest(policy=policy_id):
                self.check_reference_artifact(policy_id, other_id)

    def check_reference_artifact(self, policy_id, other_id):
        policy = ctrl.policy_for(policy_id)
        other_policy = ctrl.policy_for(other_id)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "quant"
            bf16 = Path(directory) / "bf16"
            root.mkdir()
            bf16.mkdir()
            case = dict(name="small", forced_ids=[4], media=[])
            source = "c" * 40
            coordinate = dict(source_sha="a"*40, run_id=31, run_attempt=1, artifact_id=32, artifact_sha256="b"*64)
            request = dict(selection=ctrl.SELECTION, policy=policy_id, source_sha=source, download_missing=True,
                           build="int4", mode="w4a8-q4kv", bf16_reference=coordinate)
            model = formats.pinned_model("int4", json.loads((ctrl.ROOT / ctrl.MODEL_FILES).read_bytes()))
            files = {ctrl.SCRIPT: "d" * 64, ctrl.ROUTE_KEY: "f" * 64}
            shape = [2, 5]
            raw = struct.pack("<10f", *([1.,2.,3.,4.,5.] * 2))
            (root / "small.logits.primary.f32le").write_bytes(raw)
            (root / "small.logits.shadow.f32le").write_bytes(raw)
            (bf16 / "small.logits.bf16.f32le").write_bytes(raw)
            native = Path(directory) / "native.f32le"
            native.write_bytes(raw)
            with mock.patch.object(artifact, "cases", return_value=[case]), \
                    mock.patch.object(artifact, "matrix_shapes", return_value={"logits": shape}):
                self.assertEqual(artifact.verify_native_rows(native, root, case, "logits", shape, bf16)["stable_top_ids"], 2)
                native.write_bytes(struct.pack("<10f", *([1.,2.,3.,4.,6.] * 2)))
                with self.assertRaisesRegex(ValueError, "native row"):
                    artifact.verify_native_rows(native, root, case, "logits", shape, bf16)

            witnesses = formats.operator_expected("int4")
            device = dict(operator_witnesses=witnesses, compute_capability=[12,0])
            conditions = dict(source_sha=source, dtype="bfloat16", shadow_dtype="float32", build="int4", mode="w4a8-q4kv",
                              torch="2.11.0+cu130", device="cuda:0", device_uuid=policy["cudaDeviceUuid"], tf32=False,
                              teacher_forced=True, query_tile=128, output_row_tile=1024, reference_script_sha256=files[ctrl.SCRIPT])
            bf16_receipt = "e" * 64
            record = artifact.matrix_record(root, case, "logits", shape, bf16)
            parsed = dict(**case, logits=record)
            manifest = dict(schema=artifact.SCHEMA, model=model, request=request, sources=artifact.source_metadata(),
                            bf16_receipt_sha256=bf16_receipt, calibration=formats.CALIBRATION, conditions=conditions,
                            operator_witnesses=witnesses, nvfp4_scalar_bits={}, q8_producer_identity=None, cases=[parsed],
                            bf16_fidelity_decision=artifact.fidelity_decision("int4", [parsed]))
            (root / "device.json").write_bytes(formats.canonical(device))

            def seal():
                (root / "manifest.json").write_bytes(formats.canonical(manifest))
                receipt = dict(source_sha=source, run_id=41, run_attempt=1, model=model, request=request,
                               reference_files=files, reference_script_sha256=files[ctrl.SCRIPT], supervision={},
                               manifest_sha256=artifact.file_digest(root / "manifest.json"), policy=policy,
                               bf16_receipt_sha256=bf16_receipt, device=device, caller_route=ctrl.route_identity(source, files))
                (root / "receipt.json").write_bytes(formats.canonical(receipt))
            seal()
            with mock.patch.object(artifact, "cases", return_value=[case]), \
                    mock.patch.object(artifact, "matrix_shapes", return_value={"logits": shape}), \
                    mock.patch.object(ctrl, "closure", return_value=(files, model)), \
                    mock.patch.object(ctrl, "verify_execution") as verify, \
                    mock.patch.object(artifact.bf16_artifact, "verify_directory", return_value=bf16_receipt):
                self.assertEqual(artifact.verify_directory(root, source, 41, 1, bf16), artifact.file_digest(root / "receipt.json"))
                verify.assert_called_once_with(device, {}, model, policy_id)
                receipt_path = root / "receipt.json"
                receipt = json.loads(receipt_path.read_bytes())
                receipt["policy"] = other_policy
                receipt_path.write_bytes(formats.canonical(receipt))
                with self.assertRaisesRegex(ValueError, "receipt identity differs"):
                    artifact.verify_directory(root, source, 41, 1, bf16)
                seal()
                conditions["device_uuid"] = other_policy["cudaDeviceUuid"]
                seal()
                with self.assertRaisesRegex(ValueError, "wrong quantized reference manifest conditions"):
                    artifact.verify_directory(root, source, 41, 1, bf16)
                conditions["device_uuid"] = policy["cudaDeviceUuid"]
                seal()
                receipt = json.loads(receipt_path.read_bytes())
                receipt["caller_route"]["workflow"] = ctrl.WORKFLOW
                receipt_path.write_bytes(formats.canonical(receipt))
                with self.assertRaises(ValueError):
                    artifact.verify_directory(root, source, 41, 1, bf16)
                record["limits"]["max_abs"] = 1.
                seal()
                with self.assertRaisesRegex(ValueError, "altered quantized reference rows or limits"):
                    artifact.verify_directory(root, source, 41, 1, bf16)
                (root / "foreign").write_bytes(b"unexpected")
                with self.assertRaisesRegex(ValueError, "unexpected or incomplete"):
                    artifact.verify_directory(root, source, 41, 1, bf16)

    def test_quant_reference_download_authenticates_outer_manual_caller(self):
        source, run_id, attempt, artifact_id = "c" * 40, 31, 2, 32
        ref = dict(source_sha=source, run_id=run_id, run_attempt=attempt, artifact_id=artifact_id,
                   artifact_sha256="b" * 64)
        run = dict(id=run_id, run_attempt=attempt, head_sha=source, event="workflow_dispatch",
                   path=ctrl.WORKFLOW, status="completed", conclusion="success",
                   head_repository={"full_name": "SceneWorks/inference"})
        meta = dict(id=artifact_id, expired=False, workflow_run={"id": run_id, "head_sha": source},
                    name=f"glimmer-quant-reference-{source}-{run_id}-{attempt}", digest="sha256:" + ref["artifact_sha256"])
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(artifact.subprocess, "run"), \
                mock.patch.object(artifact.bf16_artifact, "api", side_effect=[run, meta]) as api:
            root, bf16 = Path(directory) / "quant", Path(directory) / "bf16"
            with self.assertRaisesRegex(ValueError, "exact successful manual run"):
                artifact.fetch(ref, root, bf16, "int4", "w4a8-q4kv", source)
            self.assertEqual(api.call_count, 2)
            run["path"] = ctrl.CALLER_WORKFLOW
            api.reset_mock(side_effect=True)
            api.side_effect = [run, meta, b"wrong zip bytes"]
            with self.assertRaisesRegex(ValueError, "archive digest mismatch"):
                artifact.fetch(ref, root, bf16, "int4", "w4a8-q4kv", source)
            api.assert_called_with(f"artifacts/{artifact_id}/zip", archive=True)
            self.assertFalse(root.exists())

    def test_native_rows_reject_unfrozen_case_matrix_key_and_same_byte_count_shape(self):
        case = next(c for c in artifact.cases() if c["name"] == "image")
        projection = artifact.matrix_shapes(case)["projection"]
        self.assertEqual(projection, [2, 6656])
        altered = deepcopy(case)
        altered["forced_ids"][0] += 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Byte count alone cannot distinguish a single concatenated row
            # from the two frozen projection rows. Refuse before reading rows
            # or recomputing the numerical bounds.
            with mock.patch.object(artifact, "matrix_record") as record:
                with self.assertRaisesRegex(ValueError, "exact frozen reference case"):
                    artifact.verify_native_rows(root / "native", root, altered, "projection", projection, root)
                with self.assertRaisesRegex(ValueError, "not a frozen reference matrix"):
                    artifact.verify_native_rows(root / "native", root, case, "tap0", projection, root)
                with self.assertRaisesRegex(ValueError, "shape does not match the frozen reference matrix"):
                    artifact.verify_native_rows(root / "native", root, case, "projection", [1, 13312], root)
                record.assert_not_called()


if __name__ == "__main__":
    unittest.main()
