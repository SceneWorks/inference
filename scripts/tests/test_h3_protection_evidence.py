"""Portable metric receipt coverage. These tests do not run a model."""

from copy import deepcopy
import json
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.ci import h3_protection_evidence as evidence


def metrics(frames, start, joined):
    return {
        "frame_count": frames,
        **dict.fromkeys(evidence.FEATURES, 0.25),
        "seam_luma_delta": 0.125 if joined else None,
        "moving_pairs": frames - 1,
        "audio": {
            "sample_rate": 32_000,
            "channels": 2,
            "samples_per_channel": evidence.sample_boundary(start + frames) - evidence.sample_boundary(start),
            "peak_abs": 0.5,
            "rms": 0.125,
        },
    }


def receipt():
    takes = []
    for index, name in enumerate(evidence.TAKES):
        parent = None if index == 0 else takes[4 if name == "repeat" else 0]["state_digest"]
        start = 170 if name == "repeat" else 85 if index else 0
        takes.append({
            "name": name,
            "seed": evidence.SEEDS[index],
            "prompt": "moving camera" if name != "repeat" else "moving subject",
            "elapsed_seconds": 1.0,
            "start_frame": start,
            "state_digest": f"{index:064x}",
            "parent_digest": parent,
            "settings": deepcopy(evidence.SETTINGS[name]),
            "observed_protection": None if index < 2 else {
                "front_evaluations": 2,
                "trailing_evaluations": 4,
                "noised_evaluations": 4 if index >= 3 else 0,
                "balanced_blocks": 52 if index >= 4 else 0,
            },
            "metrics": metrics(124, start, index != 0),
        })
    return {"schema_version": 1, "backend": "mlx", **evidence.GEOMETRY, "takes": takes}


class H3ProtectionEvidence(unittest.TestCase):
    def test_reports_each_isolated_matched_delta(self):
        data = receipt()
        data["takes"][4]["metrics"]["mean_origin_histogram_distance"] = 0.125
        rows = evidence.verify_receipt(data, "mlx")
        self.assertEqual(set(rows), {"anchor", "noise", "attention", "matched_full"})
        self.assertEqual(rows["attention"]["mean_origin_histogram_distance"], -0.125)
        self.assertEqual(rows["noise"]["mean_origin_histogram_distance"], 0.0)

    def test_rejects_unmatched_prompt_controls_or_ancestry(self):
        changes = (
            ("prompt", "different prompt"),
            ("seed", 99),
            ("start_frame", 84),
            ("parent_digest", "f" * 64),
            ("settings", evidence.SETTINGS["anchor"]),
        )
        for key, value in changes:
            with self.subTest(key=key):
                data = receipt()
                data["takes"][4][key] = value
                with self.assertRaises(ValueError):
                    evidence.verify_receipt(data, "mlx")

    def test_rejects_a_requested_protection_without_native_observations(self):
        data = receipt()
        data["takes"][4]["observed_protection"]["balanced_blocks"] = 0
        with self.assertRaisesRegex(ValueError, "native activation counts"):
            evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["takes"][1]["observed_protection"] = {}
        with self.assertRaisesRegex(ValueError, "ordinary sampling path"):
            evidence.verify_receipt(data, "mlx")

    def test_rejects_a_still_take_or_local_pcm_rounding(self):
        data = receipt()
        data["takes"][4]["metrics"]["moving_pairs"] = 0
        with self.assertRaisesRegex(ValueError, "lacks observed"):
            evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["takes"][4]["metrics"]["audio"]["samples_per_channel"] = 165_333
        with self.assertRaisesRegex(ValueError, "absolute frame clock"):
            evidence.verify_receipt(data, "mlx")

    def test_checks_preview_and_exact_wav_length_before_acceptance(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "protection_receipt.json").write_text(json.dumps(receipt()), encoding="utf-8")
            projection = (Path(evidence.__file__).resolve().parents[2] /
                          "crates/contracts/gen-core-h3/src/h3_q8_proof_inventory.json")
            (directory / "h3-q8-source.json").write_bytes(projection.read_bytes())
            (directory / "protection_contact_sheet.png").write_bytes(
                b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR" + struct.pack(">IIBBBBB", 768, 672, 8, 2, 0, 0, 0))
            frames = 165_334
            data_size = frames * 8
            for name in ("control", "protected"):
                path = directory / f"{name}.wav"
                with path.open("wb") as stream:
                    stream.write(struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + data_size,
                                             b"WAVEfmt ", 18, 3, 2, 32_000, 256_000, 8, 32, 0,
                                             b"fact", 4, frames, b"data", data_size))
                    stream.truncate(58 + data_size)
            self.assertIn("attention", evidence.verify_artifacts(directory, "mlx"))
            with (directory / "protected.wav").open("r+b") as stream:
                stream.truncate(58 + data_size - 1)
            with self.assertRaisesRegex(ValueError, "protected WAV differs"):
                evidence.verify_artifacts(directory, "mlx")

    def test_chain_uses_absolute_pcm_after_many_joins(self):
        control = []
        for index in range(20):
            overlap = 39 if index else 0
            start = index * 85
            control.append({
                "start_frame": start, "frames": 124, "overlap_frames": overlap,
                "seed": index, "prompt": f"take {index}",
                "state_digest": f"{index:064x}",
                "parent_digest": control[-1]["state_digest"] if index else None,
                "metrics": metrics(124, start, index != 0),
            })
        protected = deepcopy(control)
        protected[19]["metrics"]["mean_origin_histogram_distance"] = 0.125
        report = evidence.summarize_chains(control, protected)
        self.assertEqual(report["end_frame"], 1739)
        self.assertEqual(report["sample_frames_at_end"], 2_318_667)
        self.assertEqual(report["per_take_deltas"][-1]["mean_origin_histogram_distance"], -0.125)
        protected[8]["start_frame"] += 1
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            evidence.summarize_chains(control, protected)
