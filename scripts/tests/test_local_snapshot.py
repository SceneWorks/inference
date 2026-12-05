"""Tests of the storage names and the local copy of a snapshot (`scripts/ci/local_snapshot.py`, SW-7385)."""

from __future__ import annotations

import plistlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.ci import local_snapshot  # noqa: E402


class StorageTests(unittest.TestCase):
    def unix(self, line: str, platform: str = "darwin", **disk):
        def output(*command):
            if command[0] == "df":
                return f"Filesystem 512-blocks Used Available Capacity Mounted on\n{line}\n".encode()
            self.assertEqual(command, ("diskutil", "info", "-plist", "/dev/disk3s5"))
            return plistlib.dumps(disk)
        with mock.patch.object(local_snapshot, "_output", output), \
                mock.patch.object(local_snapshot.sys, "platform", platform):
            return local_snapshot.storage(Path("/snapshot"))

    def test_a_share_and_the_disks_of_a_mac_are_told_apart(self):
        numbers = "16003123848 3216349568 12786774280    21%   "
        share = self.unix(f"//user@host._smb._tcp.local/Models  {numbers} /Volumes/My Models")
        self.assertEqual(share, {"kind": "network share", "mount": "/Volumes/My Models"})
        self.assertEqual(self.unix(f"host:/export {numbers} /mnt", "linux")["kind"], "network share")
        disk = f"/dev/disk3s5 {numbers} /System/Volumes/Data"
        self.assertEqual(self.unix(disk, Internal=True, SolidState=True)["kind"], "internal SSD")
        self.assertEqual(self.unix(disk, Internal=False, SolidState=False)["kind"], "external disk")
        self.assertEqual(self.unix(disk, "linux")["kind"], "local disk")

    def test_storage_that_cannot_be_read_does_not_fail_a_run(self):
        with mock.patch("sys.stdout"):
            self.assertEqual(self.unix("what is this")["kind"], "unknown storage")

    def test_the_words_name_what_a_copy_was_made_from(self):
        share = {"kind": "network share", "mount": "/Volumes/Models"}
        self.assertEqual(local_snapshot.described(share), "network share (/Volumes/Models)")
        self.assertEqual(
            local_snapshot.described({"kind": "internal SSD", "mount": "/data", "copied_from": share}),
            "internal SSD (/data), copied there from network share (/Volumes/Models)")
        self.assertEqual(local_snapshot.described(None), "not recorded")


class LocalCopyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(mock.patch("sys.stdout"))
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.snapshot, self.scratch = folder / "snapshots" / "rev", folder / "scratch"
        (self.snapshot / "nested").mkdir(parents=True)
        (self.snapshot / "config.json").write_bytes(b"{}")
        (self.snapshot / "nested" / "empty").write_bytes(b"")
        blob = folder / "blob"
        blob.write_bytes(b"weights")
        try:
            (self.snapshot / "model.safetensors").symlink_to(blob)
        except OSError:  # a Windows user without the right to make links
            (self.snapshot / "model.safetensors").write_bytes(b"weights")

    def test_the_copy_holds_what_the_hub_links_to_and_goes_whatever_happens(self):
        with self.assertRaises(ZeroDivisionError):
            with local_snapshot.local_copy(self.snapshot, self.scratch) as copy:
                self.assertEqual(copy, self.scratch / "rev")
                self.assertFalse((copy / "model.safetensors").is_symlink())
                self.assertEqual({path.relative_to(copy).as_posix(): path.read_bytes()
                                  for path in copy.rglob("*") if path.is_file()},
                                 {"config.json": b"{}", "nested/empty": b"", "model.safetensors": b"weights"})
                raise ZeroDivisionError
        self.assertFalse(copy.exists())
        self.assertEqual((self.snapshot / "model.safetensors").read_bytes(), b"weights")

    def test_a_copy_of_another_size_is_refused_and_removed(self):
        with mock.patch.object(local_snapshot, "_copy", lambda source, target: target.write_bytes(b"w")):
            with self.assertRaisesRegex(local_snapshot.CopyError, "has 1 bytes, not 2"):
                with local_snapshot.local_copy(self.snapshot, self.scratch):
                    self.fail("the run started")
        self.assertFalse((self.scratch / "rev").exists())

    def test_a_disk_without_room_is_refused_before_anything_is_written(self):
        # 7 bytes round up to 1 GB, and 25 must stay free.
        with mock.patch.object(local_snapshot, "free_gb", return_value=25):
            with self.assertRaisesRegex(local_snapshot.CopyError, "it has 1 GB and 25 GB must stay free.*has 25 GB free"):
                with local_snapshot.local_copy(self.snapshot, self.scratch):
                    self.fail("the run started")
        self.assertFalse(self.scratch.exists())
        with mock.patch.object(local_snapshot, "free_gb", return_value=26), \
                local_snapshot.local_copy(self.snapshot, self.scratch) as copy:
            self.assertTrue(copy.is_dir())


if __name__ == "__main__":
    unittest.main()
