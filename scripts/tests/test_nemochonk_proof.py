"""Metadata and refusal paths only. No checkpoint, CUDA driver or tensor library required."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.ci import nemochonk_proof as proof


class ReferenceProof(unittest.TestCase):
    def setUp(self):
        self.sha = "a" * 40
        self.request = dict(selection="nemochonk-reference", policy="nemochonk-gpu1-v1",
                            source_sha=self.sha, download_missing=True)
        self.source = dict(revision=self.sha, tree="b" * 40)

    def test_metadata_plan_binds_source_cases_and_registered_device(self):
        with patch.object(proof, "repository_identity", return_value=self.source) as source, \
                patch.object(proof, "stage") as stage, patch.object(proof, "guarded") as guarded:
            document = proof.plan("candle-cuda", self.request, self.sha)
        source.assert_called_once_with(self.sha)
        self.assertEqual(document["asset_setup"], self.request["selection"])
        self.assertEqual(document["runner"], ["self-hosted", "windows", "cuda", "real-weights"])
        self.assertEqual(proof.REGISTERED_CUDA_CARDS[document["policy"]["cudaDeviceUuid"]], 1)
        self.assertEqual(document["cases"], proof.read(proof.DATA + "rules.json")["publisher_cases"])
        inventory = document["reference_files"]
        for name in (proof.SCRIPT, proof.MANIFEST, proof.ORACLE + "inputs.json", proof.ORACLE + "__init__.py"):
            self.assertEqual(inventory[name], proof.digest(proof.ROOT / name))
        stage.assert_not_called()
        guarded.assert_not_called()

    def test_refuse_other_routes_or_weaker_policy_before_staging(self):
        for changes in (dict(selection="all"), dict(policy="nemochonk-gpu0-v1"),
                        dict(source_sha="b" * 40), dict(download_missing=1), dict(backend="candle-cuda")):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "standalone"):
                proof.plan("candle-cuda", {**self.request, **changes}, self.sha)
        with self.assertRaisesRegex(ValueError, "standalone"):
            proof.plan("mlx", self.request, self.sha)
        with patch.dict(proof.os.environ, FLUX1_PAIR_TIER="tier1"), self.assertRaisesRegex(ValueError, "standalone"):
            proof.plan("candle-cuda", self.request, self.sha)

    def test_renamed_and_incomplete_case_inventory_fail_before_download(self):
        for damage in ("dropped", "changed"):
            inputs = proof.read(proof.ORACLE + "inputs.json")
            if damage == "dropped":
                inputs["cases"].pop()
            else:
                inputs["cases"][0]["name"] = "changed"
            with (self.subTest(damage=damage),
                  patch.object(proof, "prompts", return_value=inputs["cases"]),
                  self.assertRaises(ValueError)):
                proof.frozen_cases()

    def test_reject_ambiguous_receipt_and_wrong_row_location(self):
        with tempfile.TemporaryDirectory() as directory:
            receipt = Path(directory) / "receipt.json"
            receipt.write_bytes(b'{"run_id":1,"run_id":2}')
            with self.assertRaisesRegex(ValueError, "duplicate"):
                proof.read(receipt)
            binary = Path(directory) / "rows.f32le"
            binary.write_bytes(bytes(4 * sum(proof.WIDTHS.values())))
            ids = [9, 11]
            row = dict(name="low", ids=ids, rows={key: {} for key in proof.WIDTHS})
            with self.assertRaisesRegex(ValueError, "location"):
                proof.verify_rows(binary, [row], [row], "a" * 64)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                proof.verify_rows(binary, [], [row], "a" * 64)

    def test_packed_prefix_must_pad_only_after_the_causal_positions(self):
        rows = {key: [0.0] * width for key, width in proof.WIDTHS.items()}
        rows["experts"] = list(range(10))
        rows["weights"] = [0.316] * 10
        ids = [1] * 2047
        indices = list(reversed(range(len(ids)))) + [-1]
        rows["indices"] = indices
        proof.validate_rows("prefix_2047", rows, 0, ids)
        indices[4], indices[-1] = indices[-1], indices[4]
        with self.assertRaisesRegex(ValueError, "sparse membership"):
            proof.validate_rows("prefix_2047", rows, 0, ids)

    def test_mutated_rows_and_incomplete_outputs_fail(self):
        ids = [1, 9, 2]
        for damage in ("dropped", "experts", "positions", "weights", "nonfinite", "greedy"):
            rows = {key: [0.0] * width for key, width in proof.WIDTHS.items()}
            rows["experts"] = list(range(10))
            rows["weights"] = [0.316] * 10
            rows["indices"] = [0, 1, 2] + [-1] * 2045
            if damage == "dropped":
                del rows["gdp_last"]
            elif damage == "experts":
                rows["experts"][1] = 0
            elif damage == "positions":
                rows["indices"][1] = 1.5
            elif damage == "weights":
                rows["weights"][1] = 0.0
            elif damage == "nonfinite":
                rows["router"][0] = float("nan")
            elif damage == "greedy":
                rows["logits"][1] = 4.0
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                proof.validate_rows("low", rows, 0, ids)

    def test_snapshot_hub_allowlist_and_license_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            hub = Path(directory).resolve()
            license_file = hub / "LICENSE.md"
            license_file.write_bytes(b"altered")
            model = proof.read(proof.MANIFEST)
            with (patch.object(proof, "runner_hub_cache", return_value=hub),
                  patch.object(proof, "runner_cache_snapshot", return_value=hub),
                  patch.object(proof, "ensure_snapshot") as ensure,
                  self.assertRaises(ValueError)):
                # Fail on the very first file; no download or checkpoint read.
                model["shards"] = []
                proof.stage(model)
            self.assertIn("LICENSE.md", ensure.call_args.args[0]["download_files"])
            self.assertEqual(ensure.call_args.kwargs["download_root"], hub)

    def test_automatic_or_non_windows_execution_never_stages(self):
        for name, event in (("nt", "push"), ("nt", "pull_request"), ("posix", "workflow_dispatch")):
            env = dict(GITHUB_EVENT_NAME=event, GITHUB_ACTIONS="true", GITHUB_SHA=self.sha)
            with (self.subTest(name=name, event=event),
                  patch.object(proof, "os", SimpleNamespace(name=name, environ=env)),
                  patch.object(proof, "stage") as stage, self.assertRaises(RuntimeError)):
                proof.run(dict(source=self.source))
            stage.assert_not_called()

    def test_wrong_gpu_or_incomplete_owned_job_fails_before_publication(self):
        with self.assertRaises(ValueError):
            proof.verify_execution({}, dict(device_claim={"physical_index": 0}, process={}))
        with self.assertRaises(ValueError):
            proof.verify_execution({}, dict(device_claim={"physical_index": 1, "device_uuid": proof.GPU1}, process={}))

    def test_failure_keeps_sealed_diagnostic_separate_from_success(self):
        failure = proof.SupervisionError("child-footprint", "Windows Job exceeded its cap")
        failure.pid = 135
        failure.watchdog_child_footprint = {"windowsSample": {"jobPeakMemoryUsedBytes": 33 * proof.GIB}}
        for error in (failure, proof.CudaClaimRejected({"requested_uuid": proof.GPU1}),
                      RuntimeError("reference exited 1"), ValueError("bad checkpoint")):
            with self.subTest(error=error), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                env = dict(GITHUB_EVENT_NAME="workflow_dispatch", GITHUB_ACTIONS="true", GITHUB_SHA=self.sha,
                           GITHUB_REPOSITORY="SceneWorks/inference", GITHUB_WORKFLOW_SHA=self.sha,
                           GITHUB_REF="refs/heads/test",
                           GITHUB_WORKFLOW_REF="SceneWorks/inference/.github/workflows/model-inference-proofs.yml@refs/heads/test",
                           RUNNER_TEMP=directory, GITHUB_RUN_ID="1234", GITHUB_RUN_ATTEMPT="1")
                with (patch.object(proof, "os", SimpleNamespace(name="nt", environ=env)),
                      patch.object(proof, "stage", return_value=root),
                      patch.object(proof, "offline_environment", return_value={}),
                      patch.object(proof, "guarded", side_effect=error),
                      self.assertRaises(type(error))):
                    proof.run(dict(source=self.source, model={}))
                report = root / "nemochonk-diagnostic-1234-1" / "unaccepted.json"
                record = json.loads(report.read_bytes())
                self.assertIs(record["accepted"], False)
                if error is failure:
                    self.assertEqual(record["watchdogChildFootprint"], failure.watchdog_child_footprint)
                self.assertEqual(report.with_suffix(".json.sha256").read_text().split()[0], proof.digest(report))
                self.assertFalse((root / "nemochonk-reference-1234-1" / "receipt.json").exists())
