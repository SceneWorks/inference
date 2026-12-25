"""Metadata-only tests. Neither the model script nor a tensor library is imported."""
import ast
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from scripts import media_campaign_supervisor as supervisor
from scripts.ci import glimmer_reference as controller
from scripts.ci import glimmer_reference_artifact as artifact
from scripts.ci import model_inference_proofs as proof


class GlimmerReference(unittest.TestCase):
    def setUp(self):
        self.pin = dict(source_sha="a"*40, run_id=1234, run_attempt=1, artifact_id=555, artifact_sha256="1"*64)
        self.request = dict(selection=artifact.PROOFS["mlx"], runner="nax",
                            policy=dict(backend="darwin-mlx"), glimmer_reference=self.pin)

    def test_request_is_exact_and_disjoint(self):
        self.assertEqual(proof.request(json.dumps(self.request), "mlx"), self.request)
        for change in [dict(runner="hosted"), dict(selection="all"), dict(selection="mlx-llm"),
                       dict(glimmer_reference=None), dict(glimmer_reference=dict(self.pin, run_id=True)),
                       dict(glimmer_reference=dict(self.pin, source_sha="main")),
                       dict(glimmer_reference=dict(self.pin, url="https://example.com"))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                proof.request(json.dumps({**self.request, **change}), "mlx")
        for backend, binding in artifact.PROOFS.items():
            package, target, fqn = binding.split("/")
            row = dict(package=package, target=target, fqn=fqn, backend=backend)
            self.assertEqual(proof.select((row,), binding, backend), (row,))
            for selector in ["all", package, package + "/" + fqn]:
                with self.assertRaises(ValueError):
                    proof.select((row,), selector, backend)

    def test_generation_refuses_implicit_source_or_changed_policy_before_execution(self):
        for change in [dict(download_missing=1), dict(policy="glimmer-bf16-gpu0-v1"), dict(source_sha="b"*40)]:
            request = dict(selection="glimmer-reference", policy="glimmer-bf16-gpu0-v2",
                           source_sha="a"*40, download_missing=True)
            with self.assertRaises(ValueError):
                controller.plan("candle-cuda", {**request, **change}, "a"*40)

    def test_bounded_host_tensor_load(self):
        # Check storage lifetime without importing PyTorch or reading any model.
        source = ast.parse((controller.ROOT / controller.SCRIPT).read_bytes())
        loader, = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name == "checkpoint"]
        storage, = [node for node in ast.walk(loader) if isinstance(node, ast.With)]
        self.assertIn("backend='pread'", ast.unparse(storage.items[0].context_expr))
        loop, = storage.body
        self.assertEqual(ast.unparse(loop.body[-2]), "weights[name] = tensor.to(DEVICE, non_blocking=False)")
        self.assertEqual(ast.unparse(loop.body[-1]), "del tensor")
        shapes = json.loads((controller.ROOT / "crates/contracts/core-llm/src/glimmer/bf16.json").read_bytes())
        self.assertEqual(max(math.prod(shape)*2 for dtype, shape in shapes.values()), 2689662976)

    def test_preflight_rejects_insufficient_physical_headroom_before_creation(self):
        gib = 1024**3
        self.assertEqual(controller.POLICY["childFootprintCapBytes"], 96*gib)
        self.assertEqual(controller.POLICY["hostFreeReserveBytes"], 8*gib)
        self.assertEqual(controller.POLICY["childGpuCapBytes"], 80*gib)
        self.assertEqual(controller.POLICY["gpuFreeReserveBytes"], 6*gib)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            controller.write(root / "policy.json", controller.POLICY)
            policy = controller.load_policy(root / "policy.json")
            probe = SimpleNamespace(host_admission=lambda: (104*gib - 1, None))
            with patch.object(supervisor, "os", SimpleNamespace(name="nt")), \
                    self.assertRaisesRegex(supervisor.SupervisionError, "preflight-memory") as failure:
                supervisor.run_guarded(["metadata-only"], cwd=root, env={}, policy=policy,
                                       stdout_path=root / "out", stderr_path=root / "err", probe=probe,
                                       require_gpu_sample=False, retain_owned_completion=True)
            self.assertFalse(failure.exception.owned_completion["creation_attempted"])
            self.assertEqual(failure.exception.admission["hostEstimateBytes"], 96*gib)

    def test_breach_diagnostics_do_not_supply_a_reference(self):
        error = supervisor.SupervisionError("child-footprint", "owned tree exceeded child cap")
        error.pid = 321
        error.watchdog_child_footprint = {"windowsSample": {"jobPeakMemoryUsedBytes": controller.HOST_CAP + 1}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_ACTIONS="true", GITHUB_SHA="a"*40,
                       RUNNER_TEMP=directory, GITHUB_RUN_ID="1234", GITHUB_RUN_ATTEMPT="1")
            with patch.object(controller, "os", SimpleNamespace(name="nt", environ=env)), \
                    patch.object(controller, "stage", return_value=root), \
                    patch.object(controller, "offline_environment", return_value={}), \
                    patch.object(controller, "guarded", side_effect=error), patch("builtins.print"), \
                    self.assertRaisesRegex(supervisor.SupervisionError, "child-footprint"):
                controller.run(dict(source=dict(revision="a"*40), model={}))
            report = root / "glimmer-diagnostic-1234-1" / "unaccepted.json"
            record = json.loads(report.read_bytes())
            self.assertIs(record["accepted"], False)
            self.assertEqual(record["watchdogChildFootprint"], error.watchdog_child_footprint)
            self.assertEqual(report.with_suffix(".json.sha256").read_text(encoding="utf-8").split()[0], controller.digest(report))
            self.assertFalse((root / "glimmer-reference-1234-1" / "receipt.json").exists())
            with patch.object(controller, "closure", return_value=({}, {})), \
                    self.assertRaisesRegex(ValueError, "incomplete reference"):
                artifact.verify_directory(report.parent, "a"*40, 1234, 1)

    def test_reuse_checks_guard_and_controller_changes_between_git_revisions(self):
        # Isolate the Git ancestry check. Keep the checkpoint constant and
        # first show that a backend-only edit still permits reuse.
        with tempfile.TemporaryDirectory() as directory, patch.object(artifact, "ROOT", Path(directory)), \
                patch.object(controller, "pinned_build", return_value={}), \
                patch.object(controller, "closure", return_value=({}, {})):
            root = Path(directory)

            def git(*args):
                return subprocess.check_output(
                    ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
                    cwd=root, text=True,
                ).strip()

            def revision(path, *parents):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text("{}", encoding="utf-8")
                git("add", path)
                return git("commit-tree", git("write-tree"), *parents, "-m", "fixture")

            git("init", "-q", "-b", "fixture")
            guarded = [artifact.WORKFLOW, "scripts/media_campaign_windows.py", "scripts/release/veda_cuda_guard.py",
                       "scripts/ci/glimmer_reference_artifact.py", "scripts/ci/model_inference_proofs.py"]
            for path in guarded:
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                (root / path).write_text("# original", encoding="utf-8")
            git("add", *guarded)
            source = revision(controller.MODEL_FILES)
            native = revision("backend.rs", "-p", source)
            artifact.verify_ancestry(source, native)
            for path in guarded:
                with self.subTest(path=path):
                    git("read-tree", native)
                    changed = revision(path, "-p", native)
                    with self.assertRaises(subprocess.CalledProcessError) as result:
                        artifact.verify_ancestry(source, changed)
                    self.assertEqual(result.exception.returncode, 1)
                    self.assertIn("diff", result.exception.cmd)

    def test_opaque_archive_rejects_an_extra_path_even_with_matching_digest(self):
        content = io.BytesIO()
        with zipfile.ZipFile(content, "w") as archive:
            archive.writestr("../extra", b"wrong")
        body = content.getvalue()
        self.pin["artifact_sha256"] = hashlib.sha256(body).hexdigest()
        run = dict(id=1234, run_attempt=1, head_sha="a"*40, event="workflow_dispatch",
                   head_repository={"full_name": "SceneWorks/inference"},
                   path=artifact.WORKFLOW, status="completed", conclusion="success")
        item = dict(id=555, expired=False, name="glimmer-reference-" + "a"*40 + "-1234-1",
                    workflow_run=dict(id=1234, head_sha="a"*40), digest="sha256:" + self.pin["artifact_sha256"])
        for responses in [[dict(run, conclusion="failure"), item], [run, dict(item, expired=True)],
                          [run, item, body + b"corrupt"], [run, item, body]]:
            with tempfile.TemporaryDirectory() as directory, patch.object(artifact, "api", side_effect=responses):
                with self.assertRaises(ValueError):
                    artifact.fetch(self.pin, Path(directory) / "transfer")
                self.assertFalse((Path(directory) / "extra").exists())

    def test_frozen_inputs_have_exact_expansion_and_geometry(self):
        root = controller.ROOT / controller.DATA
        geometry = json.loads((root / "geometry.json").read_bytes())
        for name, count in [("reference_inputs.json", 7), ("reference_tiny_inputs.json", 4)]:
            cases = json.loads((root / name).read_bytes())
            self.assertEqual(len(cases), count)
            for case in cases:
                if case["name"] == "long":
                    self.assertGreaterEqual(len(case["input_ids"]), 16384)
                if case["name"] == "window":
                    self.assertGreater(len(case["input_ids"]), 2048)
                self.assertEqual(case["position_ids"], list(range(len(case["input_ids"] + case["forced_ids"]))))
                for item in case["media"]:
                    kind = item["kind"]
                    self.assertEqual(item["source_rgb_sha256"], geometry[kind]["source_rgb_sha256"])
                    self.assertEqual(controller.digest(root / item["patch_bytes"]), item["patch_sha256"])
                    self.assertEqual(len(item["token_ranges"]), 2 if kind == "video" else 1)
                    token = (255 if kind == "video" else 254) if count == 4 else (200091 if kind == "video" else 200092)
                    for start, stop in item["token_ranges"]:
                        self.assertEqual(case["input_ids"][start:stop], [token]*item["tokens_per_group"])


if __name__ == "__main__":
    unittest.main()
