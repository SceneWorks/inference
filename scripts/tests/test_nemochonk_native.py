"""Fail closed on crossed Nano lanes, incomplete evidence or altered receipt bindings."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.ci import nemochonk_native as native


class NativeEvidence(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.source = "b" * 40
        self.enterContext(patch.dict(os.environ, NEMOCHONK_REFERENCE_DIR="publisher"))
        self.pin = native.PIN
        self.metrics = dict(backend="mlx", source_sha=self.source, reference_sha256=self.pin["reference_sha256"],
                            load_ms=10, resident_bytes=1000, load_peak_bytes=1200, peak_bytes=1600,
                            prior_service_peak_bytes=1250, long=dict(prompt_tokens=16384, generated_tokens=2,
                            reserved_tokens=64, peak_bytes=1600,
                            prefill_ms=60, decode_ms=15, wall_ms=90))
        self.inputs = [dict(name="probe", ids=[1, 2, 3])]
        self.enterContext(patch.object(native.proof, "frozen_cases", return_value=self.inputs))
        self.enterContext(patch.object(native.proof, "WIDTHS", {"logits": 4}))
        for mode in native.MODES:
            folder = self.root / mode
            folder.mkdir()
            sizes = {"prefill": [3], "incremental": [1, 1, 1], "chunked": [1, 2], "restored": [2, 1]}
            schedule = dict(mode=mode, chunks={"probe": sizes[mode]})
            if mode == "restored":
                schedule["restore_after"] = {"probe": 2}
            (folder / "native.json").write_text(json.dumps(dict(schedule=schedule)))
            (folder / "rows.f32le").write_bytes(bytes(16))
        self.compare = self.enterContext(patch.object(native.parity, "compare", return_value={"measured": True}))

    def verify(self):
        (self.root / "metrics.json").write_text(json.dumps(self.metrics))
        return native.verify_native(self.root, "mlx", self.source)

    def test_all_four_schedules_are_rechecked(self):
        native.seal(self.root, "mlx", self.source)
        self.assertEqual(set(self.verify()["comparisons"]), set(native.MODES))
        self.assertEqual(self.compare.call_count, 4)
        for invocation in self.compare.call_args_list:
            self.assertEqual(invocation.kwargs["native_source_sha"], self.source)
            self.assertEqual(invocation.kwargs["reference_source_sha"], self.pin["source_sha"])
            self.assertEqual(invocation.kwargs["reference_sha256"], self.pin["reference_sha256"])

    def test_requires_each_peak_window_and_reserved_generation(self):
        native.seal(self.root, "mlx", self.source)
        for key in ("load_peak_bytes", "prior_service_peak_bytes", "peak_bytes"):
            with patch.dict(self.metrics, {key: None}), self.assertRaises(ValueError):
                self.verify()
        for key, invalid in (("peak_bytes", 0), ("reserved_tokens", 1),
                             ("peak_bytes", 1700), ("prompt_tokens", 16383)):
            with patch.dict(self.metrics["long"], {key: invalid}), self.assertRaises(ValueError):
                self.verify()
        self.assertFalse(self.compare.called)

    def test_does_not_issue_receipts_for_substitution_or_wrong_width(self):
        bad = self.root / "prefill" / "rows.f32le"
        bad.write_bytes(bytes(4))
        with self.assertRaises(ValueError):
            native.seal(self.root, "mlx", self.source)
        bad.write_bytes(bytes(16))
        self.assertFalse((bad.parent / "receipt.json").exists())
        with self.assertRaises(ValueError):
            native.validate_payload(bad, bad.parent)
        (bad.parent / "native.json").write_text('{"schedule":{"mode":"chunked"}}')
        with self.assertRaises(ValueError):
            native.seal(self.root, "mlx", self.source)

    def test_foreign_receipt_and_missing_long_run_cannot_pass(self):
        native.seal(self.root, "mlx", self.source)
        for key, item in (("backend","candle-cuda"), ("load_ms",False), ("source_sha","c"*40)):
            with patch.dict(self.metrics, {key:item}), self.assertRaises(ValueError):
                self.verify()
        with patch.dict(self.metrics["long"], prompt_tokens=20), self.assertRaises(ValueError):
            self.verify()
        self.assertFalse(self.compare.called)
