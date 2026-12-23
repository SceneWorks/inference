"""Exercise proof-only staging with disposable bytes, no model loads."""
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts.ci import glimmer_local_int4 as local


class Inventory(unittest.TestCase):
    def test_complete_official_payload_and_reserve(self):
        model = local.snapshots.staged_model('int4')
        self.assertEqual(len(model['file_sizes']), 15)
        self.assertEqual(sum(model['file_sizes'].values()), 16_048_766_616)
        self.assertEqual(local.allocation(model) + local.RESERVE, 37_926_309_888)
        with self.assertRaises(ValueError):
            local.publisher(dict(model, revision='untrusted'), Path('hub'))

    def test_refuse_nonlocal_mount(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / 't').mkdir()
            with mock.patch.dict(os.environ, DEV_HOST_ROOT=str(root), CARGO_TARGET_DIR=str(root / 'build')), mock.patch.object(
                    local.subprocess, 'check_output', return_value=local.plistlib.dumps(dict(FilesystemType='smbfs'))):
                with self.assertRaisesRegex(ValueError, 'APFS'):
                    local.scratch()


@unittest.skipUnless(os.name == 'posix', 'APFS proof requires POSIX links and permissions')
class LocalInt4(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.tmp, self.hub, self.work = root / 't', root / 'hub', root / 'work'
        for path in (self.tmp, self.hub, self.work):
            path.mkdir()
        self.data = b'pinned fixture'
        self.model = dict(repo='test/example', revision='a'*40, file_sizes={'config.json': len(self.data)},
                          sha256={'config.json': hashlib.sha256(self.data).hexdigest()})
        self.enterContext(mock.patch.object(local.snapshots, 'staged_model', return_value=self.model))
        self.enterContext(mock.patch.object(local, 'runner_hub_cache', return_value=self.hub))
        self.enterContext(mock.patch.object(local, 'scratch', return_value=self.tmp))
        self.usage = self.enterContext(mock.patch.object(local.shutil, 'disk_usage',
                          return_value=SimpleNamespace(free=local.allocation(self.model) + local.RESERVE)))
        self.blob = self.hub / 'blob'
        self.blob.write_bytes(self.data)
        self.source = local.publisher(self.model, self.hub)
        self.source.mkdir(parents=True)
        (self.source / 'config.json').symlink_to(self.blob)
        self.args = (self.model, self.work, 7, 1, 'b'*40)

    def test_exact_fresh_private_reader_copy_and_sealed_receipt(self):
        path, receipt = local.stage(*self.args)
        file = path / 'config.json'
        self.assertEqual(file.read_bytes(), self.data)
        self.assertFalse(file.samefile(self.blob))
        self.assertFalse(file.is_symlink())
        self.assertEqual(file.stat().st_nlink, 1)
        self.assertEqual(file.stat().st_mode & 0o777, 0o400)
        with self.assertRaises(FileExistsError):
            local.stage(*self.args)
        local.verify(path, self.model, receipt)
        local.verify_receipt(receipt, self.model, str(path), 7, 1)
        for patch in (dict(before='0'*64), dict(free_before=receipt['free_before']-1), dict(reserve_bytes=0),
                      dict(free_after=0), dict(publisher=str(path)), dict(snapshot=str(self.source))):
            with self.assertRaises(ValueError):
                local.verify_receipt(dict(receipt, **patch), self.model, str(path), 7, 1)
        with self.assertRaises(ValueError):
            local.verify_receipt(receipt, self.model, str(path), 7, 2)
        with self.assertRaises(ValueError):
            local.cleanup(*self.args[:-1], 'd'*40)
        self.assertTrue(file.exists())
        local.cleanup(*self.args)
        self.assertFalse(path.parent.exists())
        self.assertEqual(self.blob.read_bytes(), self.data)
        self.assertTrue((self.source / 'config.json').is_symlink())

    def test_admit_before_copy_and_recheck_after(self):
        self.usage.return_value.free -= 1
        with self.assertRaisesRegex(ValueError, 'needs'):
            local.stage(*self.args)
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.usage.side_effect = (SimpleNamespace(free=local.RESERVE + local.allocation(self.model)),
                                  SimpleNamespace(free=local.RESERVE-1))
        with self.assertRaisesRegex(ValueError, 'reserve'):
            local.stage(*self.args)
        local.cleanup(*self.args)

    def test_reject_drift_even_with_identical_bytes_and_foreign_cleanup(self):
        path, receipt = local.stage(*self.args)
        file = path / 'config.json'
        replaced = self.tmp / 'other'
        replaced.write_bytes(self.data)
        replaced.chmod(0o400)
        replaced.replace(file)
        with self.assertRaisesRegex(ValueError, 'changed'):
            local.verify(path, self.model, receipt)
        foreign = path / 'foreign'
        foreign.symlink_to(self.blob)
        with self.assertRaises(ValueError):
            local.cleanup(*self.args)
        self.assertTrue(file.exists())
        foreign.unlink()
        file.unlink()
        file.symlink_to(self.blob)
        with self.assertRaises(ValueError):
            local.verify(path, self.model, receipt)
        with self.assertRaises(ValueError):
            local.cleanup(*self.args)
        self.assertEqual(self.blob.read_bytes(), self.data)

    def test_bad_source_or_concurrent_change_cannot_publish(self):
        self.blob.write_bytes(b'x' * len(self.data))
        with self.assertRaisesRegex(ValueError, 'unsealed'):
            local.stage(*self.args)
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.blob.write_bytes(self.data)
        real_copy = local.copy_member

        def drift(*args):
            self.blob.write_bytes(b'y' * len(self.data))
            real_copy(*args)

        with mock.patch.object(local, 'copy_member', side_effect=drift), self.assertRaisesRegex(ValueError, 'during copy'):
            local.stage(*self.args)
        self.assertFalse((self.tmp / local.owner_name(7, 1) / self.model['revision']).exists())
        local.cleanup(*self.args)
