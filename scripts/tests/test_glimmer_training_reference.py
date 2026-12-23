"""Metadata, byte layout and refusal tests only. Never import the learned child."""
import ast
from hashlib import sha256
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock

import yaml

from scripts.ci import glimmer_training_contract as spec
from scripts.ci import glimmer_training_reference as ctrl
from scripts.ci import glimmer_training_artifact as reader
from scripts.check_model_inference_policy import automatic_jobs
from scripts.media_campaign_supervisor import load_policy, runtime_guarded_admission


class TrainingReference(unittest.TestCase):
    def setUp(self):
        self.sha = "a"*40
        self.request = dict(selection=ctrl.NAME, policy="glimmer-training-v1", source_sha=self.sha,
                            gpu=1, download_missing=True)

    def test_both_cards_exact_metadata_plans_no_model_activity(self):
        with mock.patch.object(ctrl, "repository_identity", return_value={"revision": self.sha}), \
                mock.patch.object(ctrl.bf16, "stage") as stage, mock.patch.object(ctrl, "guarded") as guard:
            for gpu in (0, 1):
                plan = ctrl.plan(dict(self.request, gpu=gpu), self.sha)
                self.assertEqual(ctrl.REGISTERED_CUDA_CARDS[plan["policy"]["cudaDeviceUuid"]], gpu)
                self.assertEqual(plan["policy"]["childGpuCapBytes"], 80 << 30)
                self.assertEqual(plan["policy"]["gpuFreeReserveBytes"], 6 << 30)
                self.assertTrue(set(ctrl.bf16.CLOSURE) | set(ctrl.CLOSURE) <= plan["reference_files"].keys())
                self.assertNotIn(ctrl.CALLER, plan["reference_files"])
                self.assertEqual(plan["model"]["revision"], "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
                self.assertEqual(plan["runner"], ctrl.RUNNERS["candle-cuda"])
            for change in (dict(gpu=True), dict(gpu=2), dict(gpu=-1), dict(policy="custom"),
                           dict(source_sha="d"*40), dict(download_missing=1), dict(case="short"),
                           dict(selection="glimmer-reference"), dict(cmd="train")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    ctrl.plan(dict(self.request, **change), self.sha)
            stage.assert_not_called()
            guard.assert_not_called()

    def test_only_explicit_call_at_exact_source(self):
        text = (ctrl.ROOT / ctrl.CALLER).read_text()
        caller = yaml.safe_load(text)
        workflow = yaml.safe_load((ctrl.ROOT / ctrl.WORKFLOW).read_text())
        self.assertEqual(set(workflow[True]), {"workflow_call"})
        self.assertLessEqual(len(caller[True]["workflow_dispatch"]["inputs"]), 25)
        selected = automatic_jobs(caller, "workflow_dispatch", {"inputs.profile": {ctrl.NAME}})
        self.assertEqual({k for k, enabled in selected.items() if enabled}, {"validate-selection", ctrl.NAME})
        for event in ("push", "pull_request", "schedule"):
            self.assertFalse(automatic_jobs(caller, event).get(ctrl.NAME, True))
        for job in workflow["jobs"].values():
            self.assertEqual(job["if"], "github.event_name == 'workflow_dispatch'")
            checkout = next(s["with"] for s in job["steps"] if s.get("uses", "").startswith("actions/checkout@"))
            self.assertEqual(checkout["ref"], "${{ github.sha }}")
            self.assertIs(checkout["persist-credentials"], False)
        native = workflow["jobs"]["reference"]
        self.assertEqual(native["needs"], "plan")
        self.assertEqual(native["runs-on"], "${{ fromJSON(needs.plan.outputs.runner) }}")
        step = next(step for step in native["steps"] if "--execute" in step.get("run", ""))
        self.assertEqual(step["working-directory"], "${{ env.GLIMMER_TRAINING_CWD }}")
        self.assertEqual(step["env"]["GLIMMER_TRAINING_PLAN_SHA256"], "${{ needs.plan.outputs.sha256 }}")
        self.assertIn("--require-hashes", step["run"])
        self.assertEqual(ctrl.caller_route(text), ctrl.caller_route(text.replace("glimmer-q8,", "glimmer-q8, another,")))
        for altered in (text.replace("inputs." + ctrl.FIELD, "inputs.foreign"),
                        text.replace("    uses: ./" + ctrl.WORKFLOW, "    uses: other"),
                        text.replace("inputs.profile == 'glimmer-training-reference' &&", "true &&")):
            with self.assertRaises(ValueError):
                ctrl.caller_route(altered)

    def test_dispatch_identity_and_run_checkout(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            path = root / "glimmer-training-src-9-1"
            path.mkdir()
            event = root / "event.json"
            event.write_text(json.dumps(dict(inputs={"profile": ctrl.NAME, ctrl.FIELD: json.dumps(self.request)})))
            env = dict(GITHUB_REF="refs/heads/test", GITHUB_REPOSITORY="SceneWorks/inference",
                       GITHUB_EVENT_PATH=str(event), GITHUB_EVENT_NAME="workflow_dispatch",
                       GITHUB_SHA=self.sha, GITHUB_WORKFLOW_SHA=self.sha, GITHUB_ACTIONS="true",
                       GITHUB_WORKFLOW_REF=f"SceneWorks/inference/{ctrl.CALLER}@refs/heads/test",
                       GITHUB_WORKSPACE=str(root), GLIMMER_TRAINING_CWD=path.name,
                       GITHUB_RUN_ID="9", GITHUB_RUN_ATTEMPT="1", MODEL_PROOF_RUNNER_ENVIRONMENT="self-hosted")
            ctrl.require_caller(env, self.request, self.sha)
            self.assertEqual(ctrl.checkout(env, path, path), (9, 1))
            for key in ("GITHUB_REF", "GITHUB_WORKFLOW_REF", "GITHUB_WORKFLOW_SHA", "GITHUB_EVENT_NAME"):
                with self.assertRaises(ValueError):
                    ctrl.require_caller(dict(env, **{key: "foreign"}), self.request, self.sha)
            with self.assertRaises(ValueError):
                ctrl.require_caller(env, dict(self.request, gpu=0), self.sha)
            with self.assertRaises(ValueError):
                ctrl.checkout(dict(env, GITHUB_RUN_ATTEMPT="2"), path, path)

    def test_exact_inputs_grant_scales_and_byte_layout(self):
        job = spec.contract()
        self.assertEqual(job["loss_mask"], [0]*155 + [1]*15)
        self.assertEqual(len(job["shapes"]), 16)
        self.assertEqual(job["shapes"][spec.PREFIX + "0.self_attn.gate_proj.lora_B.weight"], [4096, 2])
        self.assertEqual(spec.TARGETS["51.mlp.gate_proj"], (19968, 6656, 1, 3))
        self.assertEqual(len(spec.layout()), 143)
        self.assertEqual(reader.WIDTH, 18113912)
        self.assertEqual(spec.layout()["grpo.logits"]["offset"], 15*202048)
        self.assertEqual(spec.layout()["grpo.base"]["offset"], 16*202048)
        self.assertEqual(job["optimizer"]["max_grad_norm"], 1e-4)
        self.assertEqual(job["conditions"]["depth"], 52)
        self.assertEqual(job["calibration"]["cosine_distance_factor"], 4)
        with mock.patch.dict(spec.GRANT["inputs"], {spec.ADAPTER: "0"*64}), self.assertRaises(ValueError):
            spec.contract()
        module = ast.parse((ctrl.ROOT / ctrl.CHILD).read_text())
        self.assertFalse(any(isinstance(node, ast.FunctionDef) and node.name == "main" and node.decorator_list
                             for node in ast.walk(module)))

    def test_wrong_or_nonfinite_evidence_never_qualifies(self):
        for data in (b'{"x":1,"x":2}', b'{"x":NaN}'):
            with self.assertRaises(ValueError):
                reader.document(data)
        with self.assertRaises(ValueError):
            reader.unpack(struct.pack("<f", float("inf")))
        with self.assertRaises(ValueError):
            reader.decode(b"")
        with self.assertRaises(ValueError):
            spec.actions([{1: -2.0}]*4)
        with self.assertRaises(ValueError):
            reader.compare_rows([1., 2.], [1., 2.], [-1., -2.], "wrong direction")
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with self.assertRaisesRegex(ValueError, "inventory"):
                reader.verify_directory(root, self.sha, 1, 1, 1)
            for path in reader.FILES:
                (root / path).write_bytes(b"{}")
            (root / "extra").touch()
            with self.assertRaisesRegex(ValueError, "inventory"):
                reader.verify_directory(root, self.sha, 1, 1, 1)

    def test_preflight_and_device_release_evidence(self):
        policy = ctrl.exact_request(self.request, self.sha)
        uid = policy["cudaDeviceUuid"]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "policy.json"
            ctrl.write(p, policy)
            admission = runtime_guarded_admission(load_policy(p))
        admission.update(hostAvailableBytes=140 << 30, gpuAvailableBytes=90 << 30)
        done = dict(scope="supervisor-owned-windows-job", root_pid=45, root_returncode=0,
                    waited_returncode=0, job_member_pids=[], owned_pids=[])
        claim = dict(device_uuid=uid, physical_index=1, owned_execution_completion=done,
                     lease_released=True, post_execution_verified=True)
        process = dict(pid=45, returncode=0, owned_completion=done, admission=admission, peak_host_bytes=68 << 30,
                       peak_gpu_bytes=None, host_free_at_launch=140 << 30, gpu_free_at_launch=90 << 30,
                       samples=[dict(phase="process-sample", peak_bytes=67 << 30),
                                dict(phase="cuda-global-used-upper-bound-sample", cudaDeviceUuid=uid,
                                     gpuFreeBytes=25 << 30, globalUsedUpperBoundBytes=70 << 30,
                                     childGlobalUsedGrowthBytes=65 << 30)])
        device = dict(uuid=uid, ordinal=0, visible=1, cuda="13.0", torch="2.11.0+cu130", name="fixture",
                      total_bytes=96 << 30, peak_allocated_bytes=61 << 30, peak_reserved_bytes=65 << 30,
                      real=dict(passes=8, backwards=4, allocated_after_load_bytes=60 << 30, tensor_count=1436,
                                live_tensor_bytes=59553253376, frozen_versions=1436))
        supervision = dict(device_claim=claim, process=process)
        ctrl.verify_execution(device, supervision, policy)
        for change in (dict(uuid=ctrl.bf16.GPU0), dict(ordinal=1), dict(peak_reserved_bytes=81 << 30),
                       dict(real=dict(device["real"], backwards=0)), dict(real=dict(device["real"], frozen_versions=1))):
            with self.assertRaises(ValueError):
                ctrl.verify_execution(dict(device, **change), supervision, policy)
        for change in (dict(physical_index=0), dict(lease_released=False), dict(post_execution_verified=False),
                       dict(owned_execution_completion=dict(done, owned_pids=[44]))):
            with self.assertRaises(ValueError):
                ctrl.verify_execution(device, dict(supervision, device_claim=dict(claim, **change)), policy)
        for change in (dict(pid=46), dict(peak_gpu_bytes=84 << 30), dict(samples=process["samples"][:1])):
            with self.assertRaises(ValueError):
                ctrl.verify_execution(device, dict(supervision, process=dict(process, **change)), policy)

    def test_reader_enforces_same_buffer_hashes_before_comparison(self):
        source = dict(revision=self.sha, tree="b"*40)
        with mock.patch.object(ctrl, "repository_identity", return_value=source):
            plan = ctrl.plan(self.request, self.sha)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(reader.subprocess, "check_output",
                return_value=source["tree"]), mock.patch.object(ctrl, "verify_execution"):
            root = Path(d)
            for name in reader.FILES:
                (root / name).write_bytes(b"{}")
            receipt = dict(plan=plan, run_id=9, run_attempt=1, plan_sha256=ctrl.plan_sha256(plan),
                           supervision={}, device={}, manifest_sha256=reader.sha(b"{}"))
            path = root / "receipt.json"
            for change in (dict(run_id=10), dict(run_attempt=2), dict(plan_sha256="f"*64),
                           dict(plan=dict(plan, reference_files={})), dict(manifest_sha256="c"*64)):
                path.write_text(json.dumps(dict(receipt, **change)))
                with self.assertRaisesRegex(ValueError, "source, request, plan or manifest"):
                    reader.verify_directory(root, self.sha, 9, 1, 1)
            path.write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "tensor inventory"):
                reader.verify_directory(root, self.sha, 9, 1, 1)
            with self.assertRaisesRegex(ValueError, "wrong GPU"):
                reader.verify_directory(root, self.sha, 9, 1, 0)

    def test_wrong_ancestry_or_archive_rejected_before_use(self):
        ref = dict(source_sha=self.sha, gpu=1, run_id=9, run_attempt=1, artifact_id=27, artifact_sha256=sha256(b"x").hexdigest())
        run = dict(id=9, run_attempt=1, head_sha=self.sha, event="workflow_dispatch", status="completed",
                   conclusion="success", head_repository=dict(full_name="SceneWorks/inference"), path=ctrl.CALLER)
        item = dict(id=27, expired=False, workflow_run=dict(id=9, head_sha=self.sha), digest="sha256:" + ref["artifact_sha256"],
                    name=f"{ctrl.NAME}-{self.sha}-9-1")
        with mock.patch.object(ctrl, "repository_identity"), mock.patch.object(reader.subprocess, "run") as git, \
                mock.patch.object(reader, "api") as api:
            for change in (dict(gpu=True), dict(artifact_id=0), dict(run_attempt="2"), dict(source_sha="main")):
                with self.assertRaises(ValueError):
                    reader.fetch(dict(ref, **change), None, self.sha)
            git.assert_not_called()
            api.side_effect = [dict(run, conclusion="failure"), item]
            with self.assertRaisesRegex(ValueError, "provenance"):
                reader.fetch(ref, None, self.sha)
            api.side_effect = [run, item, b"other"]
            with self.assertRaisesRegex(ValueError, "digest"):
                reader.fetch(ref, None, self.sha)
            git.assert_called_with(["git", "merge-base", "--is-ancestor", self.sha, self.sha], cwd=spec.ROOT, check=True)
