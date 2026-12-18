"""scripts/dev-host/session-env.sh: the agent-session hook that points Rust builds and temp
files at this host's dev-host root (AGENTS.md, "Host scratch and build folders")."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "dev-host" / "session-env.sh"

# A fake `dev-host` on PATH. Its `env` prints the arguments it got as an export and logs every
# call, so a test can count how often the script ran it.
FAKE_DEV_HOST = """#!/bin/sh
echo "$1" >>'{log}'
if [ "$1" = check ]; then
  [ -z "${{FAKE_CHECK_FAIL:-}}" ] || {{ echo "the root marker is missing" >&2; exit 1; }}
  exit 0
fi
shift
[ -z "${{FAKE_ENV_SLEEP:-}}" ] || exec sleep "$FAKE_ENV_SLEEP"
[ -z "${{FAKE_ENV_FAIL:-}}" ] || {{ echo "cannot open slots.lock: Operation not permitted" >&2; exit 1; }}
echo "export CARGO_TARGET_DIR='/slot'"
echo "export FAKE_ARGS='$*'"
echo "a stdout line that is not an export"
"""


@unittest.skipUnless(sys.platform == "darwin", "session-env.sh runs on macOS only")
class SessionEnvTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(os.path.realpath(tempfile.mkdtemp(prefix="session-env-")))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.worktree = self.dir / "wt"
        self.worktree.mkdir()
        subprocess.run(["git", "init", "-q", str(self.worktree)], check=True)
        bin_dir = self.dir / "bin"
        bin_dir.mkdir()
        self.log = self.dir / "calls"
        fake = bin_dir / "dev-host"
        fake.write_text(FAKE_DEV_HOST.format(log=self.log), encoding="utf-8")
        fake.chmod(0o755)
        scratch = self.dir / "tmp"
        scratch.mkdir()
        self.env_file = self.dir / "claude-env"
        self.env_file.write_text("", encoding="utf-8")
        self.base = {
            **os.environ,
            "PATH": f"{bin_dir}:/usr/bin:/bin",
            "DEV_HOST_ROOT": "/root-under-test",
            "TMPDIR": str(scratch),
            "CLAUDE_PROJECT_DIR": str(self.worktree),
            "CLAUDE_ENV_FILE": str(self.env_file),
        }
        self.base.pop("CARGO_TARGET_DIR", None)

    def run_script(self, *args, stdin="", **env):
        return subprocess.run([str(SCRIPT), *args], input=stdin, capture_output=True, text=True, encoding="utf-8",
                              env={**self.base, **env}, timeout=60)

    def calls(self):
        return self.log.read_text(encoding="utf-8").split() if self.log.exists() else []

    def exports(self):
        return self.env_file.read_text(encoding="utf-8")

    def test_claude_hook_appends_slot_and_session_scratch(self):
        result = self.run_script("claude", stdin='{"session_id": "abc-123", "source": "startup"}')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "dev-host: Rust builds go to this worktree's build slot (CARGO_TARGET_DIR) "
                                        "and temp files to TMPDIR, both under /root-under-test.\n")
        self.assertEqual(self.exports(), "export CARGO_TARGET_DIR='/slot'\n"
                         f"export FAKE_ARGS='--format sh --project inference --worktree {self.worktree} --session abc-123'\n")

    def test_sh_mode_prints_exports_once_per_session(self):
        expected = ("export CARGO_TARGET_DIR='/slot'\n"
                    f"export FAKE_ARGS='--format sh --project inference --worktree {self.worktree} --session thread-9'\n")
        for _ in range(2):
            result = self.run_script("sh", "thread-9")
            self.assertEqual((result.returncode, result.stdout, result.stderr), (0, expected, ""))
        self.assertEqual(self.calls(), ["check", "env"])
        self.assertEqual(self.exports(), "")

    def test_unwritable_root_exports_nothing_and_sh_mode_stays_quiet(self):
        claude = self.run_script("claude", stdin="{}", FAKE_ENV_FAIL="1")
        self.assertEqual(claude.stdout, f"dev-host: env failed or took over 4 s, so Rust builds in this session go to "
                                        f"{self.worktree}/target: cannot open slots.lock: Operation not permitted\n")
        self.assertEqual(self.exports(), "")
        for _ in range(2):
            sh = self.run_script("sh", "x", FAKE_ENV_FAIL="1")
            self.assertEqual((sh.returncode, sh.stdout, sh.stderr), (0, "", ""))
        self.assertEqual(self.calls(), ["check", "env", "check", "env"])

    def test_env_stuck_on_slot_lock_is_abandoned_after_4_s(self):
        started = time.monotonic()
        result = self.run_script("claude", stdin="{}", FAKE_ENV_SLEEP="30")
        self.assertLess(time.monotonic() - started, 10, "the script waited for the stuck command")
        self.assertEqual(result.stdout, f"dev-host: env failed or took over 4 s, so Rust builds in this session go to {self.worktree}/target\n")
        self.assertEqual(self.exports(), "")

    def test_caller_set_cargo_target_dir_is_left_alone(self):
        result = self.run_script("claude", stdin="{}", CARGO_TARGET_DIR="/mine")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "dev-host: CARGO_TARGET_DIR is already set (/mine); left unchanged.\n")
        self.assertEqual(self.exports(), "")
        self.assertEqual(self.calls(), [])

    def test_failed_check_names_the_problem_and_exports_nothing(self):
        result = self.run_script("claude", stdin="{}", FAKE_CHECK_FAIL="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"dev-host: check failed, so Rust builds in this session go to "
                                        f"{self.worktree}/target: the root marker is missing\n")
        self.assertEqual(self.exports(), "")
        self.assertEqual(self.run_script("sh", "x", FAKE_CHECK_FAIL="1").stdout, "")


if __name__ == "__main__":
    unittest.main()
