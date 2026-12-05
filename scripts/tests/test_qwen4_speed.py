"""Tests of the Qwen4 against Qwen3.8 speed comparison (`scripts/release/qwen4_speed.py`, SW-7385)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPOSITORY))
from scripts.release import qwen4_speed as speed  # noqa: E402

PREPARED = f"hub:SceneWorks/qwen4-tiers@{'0' * 40}/q4"


class MatrixTests(unittest.TestCase):
    def test_every_lane_and_tier_is_a_matrix_the_campaign_runs(self):
        environ = {speed.campaign.HUB_ROOT_ENV: "/models/hub"}
        for lane in ("cuda", "mlx"):
            for tier in speed.TIERS:
                qwen4 = speed.QWEN4_OFFICIAL if tier == "bf16" else PREPARED
                document = json.dumps(speed.matrix(lane, tier, qwen4, speed.QWEN4_DFLASH2, 1))
                plan = speed.campaign.plan_matrix(document, environ, lane)
                self.assertEqual([row["id"] for row in plan["rows"]],
                                 [f"qwen4-{tier}", f"qwen38-{tier}", f"qwen38-dspine-{tier}"])
                # Two models and three drafts, all staged before the run.
                self.assertEqual(len(plan["hub_snapshots"]), 5)
                self.assertEqual(["memory_cap_gib" in row for row in plan["rows"]], [lane == "mlx"] * 3)
                # Only Qwen4 reads its files while it decodes, and only the Macs' hub is a share.
                self.assertEqual(["local_copy" in row for row in plan["rows"]], [lane == "mlx", False, False])


def entry(model, path, rate, *, tier="q8", prompt="scene", requested=None, ran=None, fallbacks=(), storage=None):
    return {"row": f"{model}-{tier}", "group": {"backend": "mlx", "model": model}, "path": path,
            "requested": requested or path, "ran": ran, "prompt_id": prompt, "fallbacks": list(fallbacks),
            "measurement": {"decode_tok_s": rate}, "storage": storage}


class VerdictTests(unittest.TestCase):
    def verdict(self, *entries, refusals=(), incomplete=()):
        report = {"entries": list(entries), "refusals": list(refusals), "incomplete": list(incomplete)}
        with mock.patch.object(speed.campaign, "paths_report", return_value=report):
            result = speed.verdict([Path("run")])
        return result, speed.markdown(result)

    def test_qwen4_auto_is_compared_with_the_fastest_qwen38_setting(self):
        mtp = {"proposer": "mtp", "depth": "recommended", "verify": "linear"}
        slow = [entry("qwen38", "off", 10.0), entry("qwen38", "auto", 18.0),
                entry("qwen38", "mtp@recommended", 30.0, requested=mtp, ran="mtp"),
                entry("qwen38", "mtp@recommended", 20.0, requested=mtp, ran="mtp", prompt="portrait")]
        result, text = self.verdict(*slow, entry("qwen4", "auto", 50.0), entry("qwen4", "off", 24.0))
        self.assertTrue(result["passed"])
        self.assertEqual(result["comparisons"][0]["qwen38_best"], "mtp@recommended")
        self.assertIn("2.00 times the rate of Qwen3.8 with `mtp@recommended`", text)
        result, _ = self.verdict(*slow, entry("qwen4", "auto", 24.0), entry("qwen4", "off", 50.0))
        self.assertFalse(result["passed"])

    def test_the_verdict_names_the_storage_of_both_models(self):
        share = {"kind": "network share", "mount": "/Volumes/Models"}
        local = {"kind": "internal SSD", "mount": "/data"}
        result, text = self.verdict(entry("qwen38", "auto", 18.0, storage=share),
                                    entry("qwen4", "auto", 50.0, storage={**local, "copied_from": share}),
                                    entry("qwen4", "off", 40.0, storage=local))
        self.assertTrue(result["passed"])
        self.assertIn("- Qwen4 storage: internal SSD (/data); internal SSD (/data), copied there from "
                      "network share (/Volumes/Models)\n- Qwen3.8 storage: network share (/Volumes/Models)\n", text)

    def test_a_setting_that_did_not_run_or_a_missing_row_fails_by_name(self):
        good = [entry("qwen38", "auto", 18.0), entry("qwen4", "auto", 50.0)]
        self.assertTrue(self.verdict(*good)[0]["passed"])
        block = {"proposer": "block_draft", "depth": "max", "verify": "linear"}
        fell_back = entry("qwen4", "block_draft:unloaded:linear", 20.0, requested=block, ran="none",
                          fallbacks=["no draft is loaded"])
        for arguments, expected in (
            (([*good, fell_back], {}), "no draft is loaded"),
            ((good, {"incomplete": ["run/qwen4-q4"]}), "not finished: run/qwen4-q4"),
            ((good, {"refusals": ["run/qwen4-q4: exited 1"]}), "exited 1"),
            (([*good, entry("qwen38", "auto", 9.0, tier="q4")], {}), "mlx q4: no rate for Qwen4"),
        ):
            with self.subTest(expected):
                result, text = self.verdict(*arguments[0], **arguments[1])
                self.assertFalse(result["passed"])
                self.assertIn(expected, text)
        self.assertFalse(self.verdict()[0]["passed"])


if __name__ == "__main__":
    unittest.main()
