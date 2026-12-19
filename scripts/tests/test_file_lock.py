"""Concurrent fallback lock recovery must never unlink a replacement lock."""
import errno
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from scripts.ci import file_lock


@unittest.skipIf(os.name == 'nt', 'POSIX fallback lock only')
class FallbackRecoveryTests(unittest.TestCase):
    def test_second_reclaimer_cannot_remove_first_reclaimers_inode(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / 'shared.lock'
            lock.write_text('0\n', encoding='utf-8')
            holder = '''
import os, sys, time
from pathlib import Path
from unittest.mock import patch
from scripts.ci import file_lock
path = Path(sys.argv[1])
original_unlink = Path.unlink
with open(path, 'r+b') as original:
    def wait_at_unlink(self):
        print('RECOVERING', flush=True)
        if sys.stdin.readline().strip() != 'go':
            raise RuntimeError('parent did not release reclaimer')
        return original_unlink(self)
    with patch.object(Path, 'unlink', wait_at_unlink):
        assert file_lock._reclaim_if_dead_owner(path, original, time.time())
fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
with os.fdopen(fd, 'w') as replacement:
    replacement.write(f'{os.getpid()}\\n'); replacement.flush()
    print('REPLACED', flush=True)
    sys.stdin.readline()
'''
            second = '''
import sys, time
from pathlib import Path
from scripts.ci import file_lock
path = Path(sys.argv[1])
print(file_lock._reclaim_if_dead_owner(path, path.open('r+b'), time.time()))
'''
            with subprocess.Popen([sys.executable, '-c', holder, str(lock)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8') as first:
                try:
                    self.assertEqual(first.stdout.readline().strip(), 'RECOVERING')
                    rival = subprocess.run([sys.executable, '-c', second, str(lock)], capture_output=True,
                                           text=True, encoding='utf-8', check=True, timeout=10)
                    self.assertEqual(rival.stdout.strip(), 'False')
                    self.assertEqual(lock.read_text(encoding='utf-8'), '0\n')
                    first.stdin.write('go\n'); first.stdin.flush()
                    self.assertEqual(first.stdout.readline().strip(), 'REPLACED')
                    rival = subprocess.run([sys.executable, '-c', second, str(lock)], capture_output=True,
                                           text=True, encoding='utf-8', check=True, timeout=10)
                    self.assertEqual(rival.stdout.strip(), 'False')
                    self.assertEqual(lock.read_text(encoding='utf-8'), f'{first.pid}\n')
                finally:
                    if first.poll() is None:
                        first.kill()
                    first.wait(timeout=10)

    def test_recovery_without_record_lock_preserves_stale_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / 'shared.lock'
            lock.write_text('0\n', encoding='utf-8')
            with patch('fcntl.lockf', side_effect=OSError(errno.ENOTSUP, 'unsupported')):
                with self.assertRaisesRegex(OSError, 'cannot safely reclaim'):
                    file_lock._reclaim_if_dead_owner(lock, lock.open('r+b'), time.time())
            self.assertEqual(lock.read_text(encoding='utf-8'), '0\n')

    def test_recovery_never_unlinks_a_replaced_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            lock = Path(tmp) / 'shared.lock'
            lock.write_text('0\n', encoding='utf-8')
            original = lock.open('r+b')
            lock.unlink()
            lock.write_text(f'{os.getpid()}\n', encoding='utf-8')
            self.assertTrue(file_lock._reclaim_if_dead_owner(lock, original, time.time()))
            self.assertEqual(lock.read_text(encoding='utf-8'), f'{os.getpid()}\n')


if __name__ == '__main__':
    unittest.main()
