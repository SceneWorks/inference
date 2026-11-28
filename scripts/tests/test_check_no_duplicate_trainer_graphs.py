#!/usr/bin/env python3
"""Unit tests for the SW-6989 / WGT-4 / DEC-6 duplicate trainer graph guard."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_no_duplicate_trainer_graphs as guard  # noqa: E402


class DuplicateTrainerGraphGuardTests(unittest.TestCase):
    def test_live_repo_has_no_duplicate_trainer_graphs(self) -> None:
        self.assertEqual(guard.check(guard.ROOT), [])

    def test_negative_control_rejects_dit_train_and_train_dit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a = root / "crates/media/candle-gen/candle-gen-fake/src/dit_train.rs"
            b = root / "crates/media/candle-gen/candle-gen-other/src/train_dit.rs"
            c = root / "crates/media/candle-gen/candle-gen-dir1/src/dit_train/mod.rs"
            d = root / "crates/media/candle-gen/candle-gen-dir2/src/train_dit/mod.rs"
            ok = root / "crates/media/candle-gen/candle-gen-fake/src/transformer.rs"
            vendored = root / "crates/media/candle-gen/vendor/fake/src/dit_train.rs"
            for p in (a, b, c, d, ok, vendored):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// stub\n", encoding="utf-8")

            violations = guard.check(root)
            self.assertEqual(len(violations), 4)
            self.assertTrue(any("candle-gen-fake/src/dit_train.rs" in v for v in violations))
            self.assertTrue(any("candle-gen-other/src/train_dit.rs" in v for v in violations))
            self.assertTrue(any("candle-gen-dir1/src/dit_train/mod.rs" in v for v in violations))
            self.assertTrue(any("candle-gen-dir2/src/train_dit/mod.rs" in v for v in violations))
            self.assertFalse(any("vendor/" in v for v in violations))


if __name__ == "__main__":
    unittest.main()
