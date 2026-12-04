"""Tests for copying a network-mounted Hugging Face cache to local disk before a model run."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ci"))
import stage_snapshots_locally as staging  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WRAPPERS = ROOT / "scripts/ci/real-weights/mlx-minimax-h3-image-refmod"
MOUNTS = """\
/dev/disk3s1s1 on / (apfs, sealed, local, read-only, journaled)
/dev/disk3s5 on /System/Volumes/Data (apfs, local, journaled, nobrowse, protect, root data)
//GUEST@Tower._smb._tcp.local/Models on /Volumes/Models (smbfs, nodev, nosuid, noowners, mounted by ci)
host:/export on /Volumes/Export (nfs, nodev, nosuid)
/dev/disk18s1 on /Volumes/Models 2 (hfs, local, nodev, read-only)
"""
SNAPSHOT = "models--org--name/snapshots/" + "a" * 40


class StageSnapshotsLocallyTests(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name).resolve()
        self.hub, self.dest = root / "hub", root / "local"
        self.dest.mkdir()
        self.blobs = self.hub / "models--org--name/blobs"
        self.blobs.mkdir(parents=True)
        large, small = b"w" * 4096, b"{}"
        self.large = self.add("vae/weights.safetensors", large, hashlib.sha256(large).hexdigest())
        self.add("vae/config.json", small, hashlib.sha1(b"blob 2\0" + small).hexdigest())
        self.add("audio_vae/unread.safetensors", b"x", hashlib.sha256(b"x").hexdigest())
        self.network = [("/", "apfs", True), (str(self.hub), "smbfs", False)]
        self.lines = []

    def add(self, name, data, blob):
        (self.blobs / blob).write_bytes(data)
        link = self.hub / SNAPSHOT / name
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(self.blobs / blob)
        return self.blobs / blob

    def stage(self, mounts, free=10**6, globs=("vae/*",)):
        return staging.stage(
            self.hub, self.dest, [(SNAPSHOT, list(globs))], 1000, mounts, free, self.lines.append
        )

    def test_the_mount_table_tells_local_from_network_filesystems(self):
        mounts = staging.parse_mounts(MOUNTS)
        for path, kind, local in (
            ("/Users/ci/hub/x", "apfs", True),
            ("/Volumes/Models/huggingface/hub/x", "smbfs", False),
            ("/Volumes/Export", "nfs", False),
            ("/Volumes/Models 2/x", "hfs", True),
            ("/Volumes/Modelsish/x", "apfs", True),
        ):
            self.assertEqual(staging.filesystem(path, mounts)[1:], (kind, local), path)

    def test_a_local_cache_is_used_in_place(self):
        self.assertEqual(self.stage([("/", "apfs", True)], free=0), self.hub)
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_a_network_cache_is_copied_as_regular_files_at_the_same_paths(self):
        self.assertEqual(self.stage(self.network), self.dest)
        copied = sorted(p.relative_to(self.dest) for p in self.dest.rglob("*") if not p.is_dir())
        self.assertEqual(
            copied, [Path(SNAPSHOT, "vae/config.json"), Path(SNAPSHOT, "vae/weights.safetensors")]
        )
        weights = self.dest / copied[1]
        self.assertFalse(weights.is_symlink())
        self.assertEqual(weights.read_bytes(), self.large.read_bytes())

    def test_too_little_room_or_a_network_destination_copies_nothing(self):
        with self.assertRaisesRegex(RuntimeError, "GB free, and the copy needs"):
            self.stage(self.network, free=4097 + 1000)
        with self.assertRaisesRegex(RuntimeError, "is itself on"):
            self.stage([("/", "nfs", False)])
        self.assertEqual(list(self.dest.iterdir()), [])

    def test_changed_bytes_and_unmatched_globs_fail(self):
        self.large.write_bytes(b"v" * 4096)
        with self.assertRaisesRegex(RuntimeError, "not to its blob name"):
            self.stage(self.network)
        with self.assertRaisesRegex(RuntimeError, "matches no file"):
            self.stage(self.network, globs=("vae/*", "text_encoder/*"))

    def test_the_h3_image_probe_removes_exactly_what_it_stages(self):
        """The staging step's directory and the `always()` step's removal are the same path."""
        directory = 'weights="$RUNNER_TEMP/minimax-h3-image-refmod-weights-$GITHUB_RUN_ID-$GITHUB_RUN_ATTEMPT"'
        stage = (WRAPPERS / "stage-the-probe-weights-locally.sh").read_text(encoding="utf-8")
        remove = (WRAPPERS / "remove-the-staged-weights.sh").read_text(encoding="utf-8")
        self.assertIn(directory, stage)
        self.assertIn(directory, remove)
        workflow = (ROOT / ".github/workflows/real-weights-minimax-h3-image.yml").read_text(encoding="utf-8")
        removal = workflow.index("mlx-minimax-h3-image-refmod/remove-the-staged-weights.sh")
        self.assertIn("if: always()", workflow[workflow.rindex("- name:", 0, removal):removal])


if __name__ == "__main__":
    unittest.main()
