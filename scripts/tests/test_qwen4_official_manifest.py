"""Tests of `release/qwen4-official-manifest.json` and its generator (SW-7388). Nothing is downloaded or run."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import qwen4_official_manifest as manifest  # noqa: E402

PIN = "hub:SceneWorks/qwen4-35b-a3b-mlx@" + "a" * 40 + "/q4"
BUILD = {"repository": "SceneWorks/qwen4-35b-a3b-mlx", "revision": "a" * 40, "subfolder": "q4", "backend": "mlx"}
CAPABILITIES = {"reasoning_efforts": ["xhigh", "high", "low"], "supports_thinking": True, "supports_tools": True}


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(manifest.MANIFEST.read_text(encoding="utf-8"))

    def test_the_manifest_has_every_build_and_every_file_has_a_size_and_sha256(self):
        manifest.check(self.document)
        self.assertIn("relative to the repository root", self.document["path_convention"])
        for entry in self.document["builds"]:
            with self.subTest(build=entry["build"], backend=entry["backend"]):
                self.assertEqual(entry["source"], {"repository": manifest.SOURCE_REPOSITORY,
                                                   "revision": manifest.SOURCE_REVISION})
                self.assertEqual(entry["license"], "Apache-2.0")
                self.assertEqual(len(entry["revision"]), 40)
                self.assertEqual(entry["total_bytes"], sum(row["size"] for row in entry["files"]))
                self.assertEqual(entry["reasoning_efforts"], entry["capabilities"]["reasoning_efforts"])
                self.assertEqual(entry["thinking_can_be_disabled"], entry["capabilities"]["supports_thinking"])
                self.assertNotIn("off", entry["reasoning_efforts"])
                self.assertIsInstance(entry["evidence"]["workflow_run"], int)
                if entry["build"] != "bf16":
                    self.assertIsInstance(entry["published_by"]["workflow_run"], int)
                    self.assertRegex(entry["evidence_revision"], "^[0-9a-f]{40}$")
                    self.assertEqual(set(entry["tensor_formats"]),
                                     manifest.TIER_STORAGE[entry["backend"], entry["build"]][1])
                    paths = {row["path"] for row in entry["files"]}
                    self.assertLessEqual({f"{entry['build']}/LICENSE", f"{entry['build']}/SOURCE_REVISION.json"}, paths)

    def test_the_default_effort_is_the_engines(self):
        effort, source = manifest.default_effort()
        self.assertEqual(self.document["default_effort_source"], source)
        self.assertTrue(all(entry["default_effort"] == effort for entry in self.document["builds"]))

    def test_a_missing_build_or_a_bad_file_row_is_refused(self):
        for change, message in (
            (lambda d: d["builds"].pop(), "has no"),
            (lambda d: d["builds"][0]["files"].clear(), "lists no file"),
            (lambda d: d["builds"][0]["files"][0].pop("sha256"), "file row"),
            (lambda d: d["builds"][0]["files"][0].update(sha256="z" * 64), "file row"),
            (lambda d: d["builds"][0]["files"][0].update(size="12"), "file row"),
            (lambda d: d["builds"][0].update(reasoning_efforts=[]), "has no reasoning_efforts"),
            (lambda d: d["builds"][0].update(default_effort="medium"), "default effort"),
            (lambda d: d["builds"][1]["files"][0].update(path="LICENSE"), "is not under"),
            (lambda d: d["builds"][1].pop("evidence_revision"), "evidence_revision"),
        ):
            document = copy.deepcopy(self.document)
            change(document)
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                manifest.check(document)

    def test_a_repeated_key_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "given twice"):
            manifest.pairs(["q4:mlx=1", "q4:mlx=2"], "run")
        self.assertEqual(manifest.pairs(["q4:mlx=1", "q8:mlx=2"], "run"), {"q4:mlx": "1", "q8:mlx": "2"})


class LoadedTests(unittest.TestCase):
    """`loaded` takes a build's efforts and capabilities from the artifact of the run that loaded it."""

    def loaded(self, plan=None, record=None, build=BUILD):
        plan = {"model": PIN} if plan is None else plan
        record = {"backend": "mlx", "provider": "mlx-llama", "load_seconds": 1.5, "capabilities": CAPABILITIES,
                  "conversations": [{"id": "describe", "error": None, "replies": [{"text": "a fox"}]}],
                  **(record or {})}

        def download(command, **_):
            self.assertEqual(command[:4], ["gh", "run", "download", "123"])
            folder = Path(command[command.index("--dir") + 1]) / "qwen4-mlx-artifact"
            folder.mkdir()
            (folder / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            (folder / "record.json").write_text(json.dumps(record), encoding="utf-8")
        with mock.patch.object(manifest.subprocess, "run", download):
            return manifest.loaded("123", build, "high")

    def test_the_capabilities_of_the_loaded_build_are_taken(self):
        entry = self.loaded()
        self.assertEqual(entry["capabilities"], CAPABILITIES)
        self.assertEqual((entry["reasoning_efforts"], entry["default_effort"], entry["thinking_can_be_disabled"]),
                         (["xhigh", "high", "low"], "high", True))
        self.assertEqual((entry["evidence"]["workflow_run"], entry["evidence"]["conversations_finished"]),
                         (123, ["describe"]))

    def listings(self, weight_sha="1" * 64):
        """The Hub's listings of BUILD at its evidence revision ("b"*40) and its revision ("a"*40)."""
        earlier = {"q4/model.safetensors": (10, "1" * 64), "q4/README.md": (5, "git:old"),
                   "q4/SOURCE_REVISION.json": (6, "git:old")}
        later = {**earlier, "q4/model.safetensors": (10, weight_sha), "q4/README.md": (7, "git:new"),
                 "q4/SOURCE_REVISION.json": (8, "git:new")}
        return lambda repository, revision, subfolder: {"b" * 40: earlier, "a" * 40: later}[revision]

    def test_a_run_of_an_earlier_revision_with_the_same_weights_stands_for_the_build(self):
        build = {**BUILD, "evidence_revision": "b" * 40}
        with mock.patch.object(manifest, "listing", self.listings()):
            entry = self.loaded({"model": PIN.replace("a" * 40, "b" * 40)}, build=build)
        self.assertEqual(entry["capabilities"], CAPABILITIES)
        with mock.patch.object(manifest, "listing", self.listings()), self.assertRaisesRegex(SystemExit, "not hub:"):
            self.loaded(build=build)  # a run of the new revision is not the evidence the build names

    def test_a_run_of_an_earlier_revision_with_other_weights_is_refused(self):
        build = {**BUILD, "evidence_revision": "b" * 40}
        with mock.patch.object(manifest, "listing", self.listings(weight_sha="2" * 64)), \
                self.assertRaisesRegex(SystemExit, "more than its metadata.*q4/model.safetensors"):
            self.loaded({"model": PIN.replace("a" * 40, "b" * 40)}, build=build)

    def test_a_run_of_another_build_is_refused(self):
        for plan, record, message in (
            ({"model": PIN.replace("/q4", "/q8")}, None, "not hub:"),
            ({"model": PIN, "prepare": "q4"}, None, "prepare"),
            (None, {"backend": "candle"}, "is of candle, not mlx"),
            (None, {"capabilities": None}, "no capabilities"),
            (None, {"conversations": [{"id": "describe", "error": "load: out of memory", "replies": []}]},
             "no conversation finished"),
            (None, {"capabilities": {**CAPABILITIES, "reasoning_efforts": ["xhigh", "low"]}}, "default effort"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(SystemExit, message):
                self.loaded(plan, record)


if __name__ == "__main__":
    unittest.main()
