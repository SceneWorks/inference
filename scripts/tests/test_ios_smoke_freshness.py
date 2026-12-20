"""Exercise the launch boundary and actual report freshness predicate without a device."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "ios" / "run_smoke.sh"


class IosSmokeFreshnessTests(unittest.TestCase):
    def test_launch_timestamp_is_available_inside_both_launch_invocations(self):
        source = SCRIPT.read_text(encoding="utf-8")
        # Include all real timestamp assignments around launch, including a post-launch one if
        # regressed. The fake device writes its report immediately at launch, before returning.
        start = source.index('say "launching (unlock')
        before = source[:start].rfind("LAUNCHED_AT=$(date +%s)")
        start = before if before != -1 else start
        end = source.index('while [ "$(date +%s)" -lt "$POLL_END" ]; do', start)
        block = source[start:end].replace('REPORT="$RUN_TMP/ios-smoke-report.txt"', 'REPORT="$POLL_REPORT"')
        for environment in ["{}", '{"IOS_SMOKE_ONLY":"sana"}']:
            with self.subTest(environment=environment), tempfile.TemporaryDirectory() as temp:
                setup = r'''
set -eu
say() { :; }
date() { echo 100; }
sleep() { :; }
xcrun() {
  test "${LAUNCHED_AT:-unset}" = 100 || return 72
  printf 'fresh report' > "$FAKE_REPORT"
}
DEVICE=fake
SMOKE_BUNDLE_ID=fake
CARGO_FEATURES=
POLL_TRIES=1
'''
                result = subprocess.run(
                    ["bash", "-c", setup + block + '\ntest -f "$FAKE_REPORT"'],
                    env={**os.environ, "LAUNCH_ENV": environment, "FAKE_REPORT": str(Path(temp) / "marker"), "POLL_REPORT": str(Path(temp) / "report")},
                    capture_output=True, text=True, encoding="utf-8",
                )
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_actual_poll_budget_uses_selected_timeout_not_media_loop_count(self):
        source = SCRIPT.read_text(encoding="utf-8")
        assignment = next(line for line in source.splitlines() if line.startswith("POLL_END="))
        result = subprocess.run(["bash", "-c", assignment + '\nprintf "%s" "$POLL_END"'],
            env={**os.environ, "LAUNCHED_AT": "100", "POLL_TRIES": "100", "IOS_CAMPAIGN_TIMEOUT_SECONDS": "37"},
            capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "137")

    def test_actual_report_guard_accepts_fresh_and_equal_but_rejects_stale(self):
        source = SCRIPT.read_text(encoding="utf-8")
        guard = next(line.strip() for line in source.splitlines()
                     if 'stat -f%m "$REPORT"' in line and "&& break" in line)
        # Run the exact shell condition, substituting only the loop action with an observable code.
        guard = guard.replace("&& break", "&& exit 0\nexit 9")
        for mtime, expected in [(99, 9), (100, 0), (101, 0)]:
            with self.subTest(mtime=mtime):
                result = subprocess.run(["bash", "-c", 'stat() { echo "$MTIME"; };\n' + guard],
                    env={**os.environ, "REPORT": "fake", "MTIME": str(mtime), "LAUNCHED_AT": "100"},
                    capture_output=True, text=True, encoding="utf-8")
                self.assertEqual(result.returncode, expected, result.stderr)


class IosSmokeFeatureBoundaryTests(unittest.TestCase):
    def test_optional_media_sampler_keeps_its_original_feature_boundary(self):
        import tomllib
        root = Path(__file__).resolve().parents[2]
        source = (root / "ios-host/smoke/src/lib.rs").read_text(encoding="utf-8")
        manifest = tomllib.loads((root / "ios-host/smoke/Cargo.toml").read_text(encoding="utf-8"))
        cfg = '#[cfg(any(feature = "media", feature = "zimage"))]\n'
        for item in ["struct MemorySampler {", "impl MemorySampler {", "impl Drop for MemorySampler {"]:
            self.assertIn(cfg + item, source, item)
        self.assertIn('#[cfg(feature = "media")]\nfn sampler_progress_callback_host()', source)
        self.assertTrue(manifest["dependencies"]["mlx-gen"]["optional"])
        self.assertIn("dep:mlx-gen", manifest["features"]["media"])
        self.assertIn("media", manifest["features"]["zimage"])


if __name__ == "__main__":
    unittest.main()
