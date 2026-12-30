"""Offline tests for Nano proof selection and sealed publisher transfer."""
from __future__ import annotations

import hashlib
import io
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from scripts.ci import nemochonk_compare as compare
from scripts.ci import nemochonk_reference_artifact as artifact

proof = artifact.proof


def sha(data):
    return hashlib.sha256(data).hexdigest()


def archive(files, *, link=None):
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as out:
        for name, data in files.items():
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = ((stat.S_IFLNK if name == link else stat.S_IFREG) | 0o600) << 16
            out.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    return raw.getvalue()


class NanoArtifact(unittest.TestCase):
    def setUp(self):
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.root = self.work / "evidence"
        self.pin = artifact.PIN.copy()
        self.value = dict(selection=artifact.PROOFS["mlx"], runner="nax", nemochonk_reference=self.pin)

    def test_only_explicit_native_cases_and_exact_pins(self):
        artifact.validate_request(self.value, "mlx")
        artifact.validate_request(dict(self.value, runner="nax-cv-validation"), "mlx")
        artifact.validate_request(dict(selection=artifact.PROOFS["candle-cuda"], nemochonk_reference=self.pin),
                                  "candle-cuda")
        artifact.validate_request(dict(selection="unrelated"), "mlx")
        for change in [dict(selection="all"), dict(runner="hosted"), dict(nemochonk_reference=None),
                       dict(nemochonk_reference=dict(self.pin, run_attempt=True)),
                       dict(nemochonk_reference=dict(self.pin, artifact_sha256="0" * 64)),
                       dict(nemochonk_reference=dict(self.pin, extra="wrong"))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                artifact.validate_request(dict(self.value, **change), "mlx")
        with self.assertRaises(ValueError):
            artifact.verify_ancestry("0" * 40, "b" * 40)
        with patch.object(artifact.subprocess, "run", side_effect=artifact.subprocess.CalledProcessError(1, "git")):
            with self.assertRaises(artifact.subprocess.CalledProcessError):
                artifact.verify_ancestry(self.pin["source_sha"], "b" * 40)

    def test_only_the_full_publisher_snapshot_and_reference_input(self):
        model = proof.read(proof.MANIFEST)
        slot = dict(repository=model["repository"], revision=model["revision"], subfolder="")
        rows = [dict(required_environment=["NEMOCHONK_REFERENCE_DIR"])]
        slots = {"NEMOCHONK_SNAPSHOT_DIR": slot}
        artifact.check_slots(rows, slots)
        for changed in [{}, {**slots, "other": slot}, {"NEMOCHONK_SNAPSHOT_DIR": dict(slot, subfolder="tiny")}]:
            with self.assertRaises(ValueError):
                artifact.check_slots(rows, changed)
        with self.assertRaises(ValueError):
            artifact.check_slots([dict(required_environment=[])], slots)

    def test_reject_wrong_run_and_digest_before_extraction(self):
        with patch.object(artifact, "api", return_value={}) as api, self.assertRaises(ValueError):
            artifact.fetch(dict(self.pin, run_id=1), self.root)
        api.assert_not_called()
        with self.assertRaisesRegex(ValueError, "archive digest"):
            artifact.unpack(archive({"reference.json": b"{}"}), self.root)
        self.assertFalse(self.root.exists())

    def test_forged_workflow_and_expired_or_reassigned_artifacts_do_not_download(self):
        run_id, commit = self.pin["run_id"], self.pin["source_sha"]
        repo = dict(full_name=artifact.REPOSITORY)
        run = dict(id=run_id, run_attempt=self.pin["run_attempt"], head_sha=commit, head_branch=artifact.BRANCH,
                   event="workflow_dispatch", path=artifact.WORKFLOW, status="completed", conclusion="success",
                   repository=repo, head_repository=repo)
        item = dict(id=self.pin["artifact_id"], expired=False, size_in_bytes=100,
                    name=f"{proof.SELECTION}-{commit}-{run_id}-{run['run_attempt']}",
                    workflow_run=run, digest="sha256:" + self.pin["artifact_sha256"])
        for altered, metadata in [(dict(run, conclusion="failure"), item), (dict(run, event="pull_request"), item),
                                  (dict(run, head_repository=dict(full_name="other/model")), item),
                                  (run, dict(item, expired=True)), (run, dict(item, digest="sha256:" + "0" * 64)),
                                  (run, dict(item, workflow_run=dict(run, id=1)))]:
            with (patch.object(artifact, "api", side_effect=[altered, metadata]) as api,
                  self.assertRaisesRegex(ValueError, "artifact does not belong")):
                artifact.fetch(self.pin, self.root)
            self.assertEqual(api.call_count, 2)

    def test_archive_rejects_escape_extra_members_links_and_changed_size(self):
        files = dict.fromkeys(artifact.inventory(), b"1")
        escaped = {**files, "../escape": b"1"}
        for candidate, link in [(escaped, None), ({k: v for k, v in escaped.items() if k != "LICENSE.md"}, None),
                                (files, "reference.json"), ({**files, "rows.f32le": b"12"}, None)]:
            blob = archive(candidate, link=link)
            with (patch.dict(artifact.PIN, artifact_sha256=sha(blob)),
                  patch.object(artifact, "inventory", return_value=dict.fromkeys(files, 1)),
                  self.assertRaisesRegex(ValueError, "archive")):
                artifact.unpack(blob, self.root)
            self.assertFalse(self.root.exists())
            self.assertFalse((self.work / "escape").exists())

    def test_bad_manifest_cleans_only_the_new_directory(self):
        files = dict.fromkeys(artifact.inventory(), b"x")
        blob = archive(files)
        with (patch.dict(artifact.PIN, artifact_sha256=sha(blob)),
              patch.object(artifact, "inventory", return_value=dict.fromkeys(files, 1))):
            with self.assertRaisesRegex(ValueError, "license"):
                artifact.unpack(blob, self.root)
            self.assertFalse(self.root.exists())
            self.root.mkdir()
            sentinel = self.root / "rows.f32le"
            sentinel.write_bytes(b"retained")
            with self.assertRaises(FileExistsError):
                artifact.unpack(blob, self.root)
            self.assertEqual(sentinel.read_bytes(), b"retained")

    def test_frozen_comparison_cannot_substitute_a_new_receipt_or_manifest(self):
        source = self.pin["source_sha"]
        with self.assertRaises(ValueError):
            compare._reference(self.root, "0" * 64, source, self.pin["reference_receipt_sha256"])
        with self.assertRaises(ValueError):
            compare._reference(self.root, self.pin["reference_sha256"], source, "0" * 64)

    def test_reverify_supervision_source_and_binary_after_transfer(self):
        # Handcrafted documents; no weights, network access or runner execution.
        self.root.mkdir()
        ref = dict(**proof.provenance(), rows_sha256=sha(b"a"), cases=[])
        receipt = {key: self.pin[key] for key in ("run_id", "run_attempt", "source_sha")}
        receipt.update(reference_files={**proof.closure(), **artifact.CAPTURE_ROUTING},
                       policy=proof.POLICY, supervision={}, rows_sha256=ref["rows_sha256"])
        config = (proof.ROOT / proof.MANIFEST).parents[1] / "config"
        (self.root / "LICENSE.md").write_bytes((config / "LICENSE.md").read_bytes())
        (self.root / "rows.f32le").write_bytes(b"a")

        def seal():
            (self.root / "reference.json").write_bytes(proof.canonical(ref))
            self.pin["reference_sha256"] = receipt["reference_sha256"] = proof.digest(self.root / "reference.json")
            (self.root / "receipt.json").write_bytes(proof.canonical(receipt))
            self.pin["reference_receipt_sha256"] = proof.digest(self.root / "receipt.json")
            return {file.name: file.stat().st_size for file in self.root.iterdir()}

        with (patch.object(artifact, "PIN", self.pin),
              patch.object(artifact, "inventory", return_value=seal()),
              patch.object(proof, "verify_execution") as execution,
              patch.object(proof, "verify_rows") as rows):
            self.assertEqual(artifact.verify_directory(self.root), ref)
            execution.assert_called_once_with(ref, {})
            rows.assert_called_once_with(self.root / "rows.f32le", [], proof.frozen_cases(), ref["rows_sha256"], collect=False)
            with patch.object(proof, "verify_execution", side_effect=ValueError("fake admission")), self.assertRaisesRegex(ValueError, "admission"):
                artifact.verify_directory(self.root)
            with patch.object(proof, "verify_rows", side_effect=ValueError("fake rows")), self.assertRaisesRegex(ValueError, "fake rows"):
                artifact.verify_directory(self.root)
            for name in ("reference.json", "receipt.json"):
                previous = (self.root / name).read_bytes()
                (self.root / name).write_bytes(b"X" + previous[1:])
                with self.assertRaisesRegex(ValueError, "digest"):
                    artifact.verify_directory(self.root)
                (self.root / name).write_bytes(previous)
            with patch.object(proof, "closure", return_value={**proof.closure(), proof.RECORDER: "0" * 64}), self.assertRaisesRegex(ValueError, "closure"):
                artifact.verify_directory(self.root)
            with patch.object(proof, "provenance", return_value={"implementation": "wrong"}), self.assertRaisesRegex(ValueError, "provenance"):
                artifact.verify_directory(self.root)
