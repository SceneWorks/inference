import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[2] / "crates/media/mlx-gen/tools"


class ConvertEvaClipImport(unittest.TestCase):
    def test_import_needs_no_hub_snapshot(self) -> None:
        # dump_eva_clip_golden.py imports only remap_visual; that must work before the checkpoint is cached.
        with tempfile.TemporaryDirectory() as hub:
            env = {**os.environ, "HF_HUB_CACHE": hub}
            result = subprocess.run(
                [sys.executable, "-c", "import convert_eva_clip as m; assert callable(m.remap_visual)"],
                cwd=TOOLS, env=env, capture_output=True, text=True, encoding="utf-8",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            missing = subprocess.run(
                [sys.executable, "-c", "import convert_eva_clip as m; m.eva_ckpt()"],
                cwd=TOOLS, env=env, capture_output=True, text=True, encoding="utf-8",
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("FileNotFoundError", missing.stderr)


if __name__ == "__main__":
    unittest.main()
