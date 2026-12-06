"""Shape checks of `release/qwen4-official-manifest.json` (SW-7388). Nothing is downloaded or run."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import qwen4_official_manifest as manifest  # noqa: E402


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(manifest.MANIFEST.read_text(encoding="utf-8"))

    def test_the_manifest_has_every_build_and_every_file_has_a_size_and_sha256(self):
        manifest.check(self.document)
        for entry in self.document["builds"]:
            with self.subTest(build=entry["build"], backend=entry["backend"]):
                self.assertEqual(entry["source"], {"repository": manifest.SOURCE_REPOSITORY,
                                                   "revision": manifest.SOURCE_REVISION})
                self.assertEqual(entry["license"], "Apache-2.0")
                self.assertEqual(len(entry["revision"]), 40)
                self.assertEqual(entry["total_bytes"], sum(row["size"] for row in entry["files"]))
                self.assertTrue(entry["efforts"])
                self.assertIsInstance(entry["evidence"]["workflow_run"], int)
                if entry["build"] != "bf16":
                    paths = {row["path"] for row in entry["files"]}
                    self.assertTrue(all(path.startswith(f"{entry['subfolder']}/") for path in paths))
                    self.assertLessEqual({f"{entry['build']}/LICENSE", f"{entry['build']}/SOURCE_REVISION.json"}, paths)

    def test_a_missing_build_or_a_file_without_a_digest_is_refused(self):
        for change in (lambda d: d["builds"].pop(),
                       lambda d: d["builds"][0]["files"].clear(),
                       lambda d: d["builds"][0]["files"][0].pop("sha256"),
                       lambda d: d["builds"][0]["files"][0].update(size="12"),
                       lambda d: d["builds"][0].update(efforts=[])):
            document = copy.deepcopy(self.document)
            change(document)
            with self.subTest(change=change), self.assertRaises(SystemExit):
                manifest.check(document)


if __name__ == "__main__":
    unittest.main()
