"""Portable metric receipt coverage. These tests do not run a model."""

from copy import deepcopy
import json
import math
from pathlib import Path
import struct
import tempfile
import zlib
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
    for index, name in enumerate(evidence.RECEIPT_ORDER):
        parent = None if index == 0 else takes[{"repeat": 4, "reset": 5, "control_repeat": 1, "gentle_repeat": 8}.get(name, 0)]["state_digest"]
        start = {"parent": 0, "repeat": 170, "reset": 255, "control_repeat": 170, "gentle_repeat": 170}.get(name, 85)
        front = [2, 3] if name in ("anchor", "noise", "protected", "repeat", "gentle", "gentle_repeat") else []
        trailing = list(range(4)) if name in ("anchor", "noise", "protected", "repeat") else []
        noised = list(range(4)) if name in ("noise", "protected", "repeat") else []
        balanced = evidence.BLOCKS if name in ("protected", "repeat") else []
        takes.append({
            "name": name,
            "seed": evidence.SEEDS[index],
            "prompt": ("moving subject" if name in ("repeat", "control_repeat", "gentle_repeat")
                       else "a new scene" if name == "reset" else "moving camera"),
            "elapsed_seconds": 1.0,
            "start_frame": start,
            "state_digest": f"{index:064x}",
            "parent_digest": parent,
            "settings": deepcopy(evidence.SETTINGS[name]),
            "observed_protection": None if name in ("parent", "control", "control_repeat") else {
                "front_evaluations": len(front),
                "trailing_evaluations": len(trailing),
                "noised_evaluations": len(noised),
                "balanced_blocks": len(balanced) * 4,
                "front_steps": front,
                "trailing_steps": trailing,
                "noised_steps": noised,
                "balanced_layers_by_step": [balanced] * 4,
            },
            "metrics": metrics(124, start, index != 0),
        })
    takes[6]["scene_reset_verified"] = True
    takes[8]["metrics"]["mean_adjacent_luma_delta"] = 0.375
    takes[9]["metrics"]["mean_adjacent_luma_delta"] = 0.3125
    return {"schema_version": 1, "backend": "mlx", **evidence.GEOMETRY,
            "takes": takes[:6], "reset": takes[6], "comparison": takes[7:]}



class H3ProtectionEvidence(unittest.TestCase):
    def test_reports_each_isolated_matched_delta(self):
        data = receipt()
        data["takes"][4]["metrics"]["mean_origin_histogram_distance"] = 0.125
        rows = evidence.verify_receipt(data, "mlx")
        self.assertEqual(set(rows), {"anchor", "noise", "attention", "matched_full",
                                     "matched_full_repeat", "gentle", "gentle_repeat"})
        self.assertEqual(rows["gentle"]["mean_adjacent_luma_delta"], 0.125)
        self.assertEqual(rows["gentle_repeat"]["mean_adjacent_luma_delta"], 0.0625)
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

    def test_rejects_mismatched_gentle_inputs_and_missing_effect(self):
        for index, key, value in (
            (0, "prompt", "wrong repeat prompt"),
            (0, "parent_digest", "0" * 64),
            (1, "seed", 7534),
            (1, "settings", evidence.SETTINGS["anchor"]),
            (2, "start_frame", 85),
            (2, "parent_digest", "2" * 64),
            (2, "observed_protection", None),
        ):
            with self.subTest(take=index, key=key):
                data = receipt()
                data["comparison"][index][key] = value
                with self.assertRaises(ValueError):
                    evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["comparison"][1]["metrics"] = deepcopy(data["takes"][1]["metrics"])
        with self.assertRaisesRegex(ValueError, "no distinct observed video change"):
            evidence.verify_receipt(data, "mlx")

    def test_rejects_a_requested_protection_without_native_observations(self):
        data = receipt()
        data["takes"][4]["observed_protection"]["balanced_blocks"] = 0
        with self.assertRaisesRegex(ValueError, "native activation counts"):
            evidence.verify_receipt(data, "mlx")
        data = receipt()
        step_lists = data["takes"][4]["observed_protection"]["balanced_layers_by_step"]
        step_lists[0] = [*step_lists[0][:-1], 48]
        with self.assertRaisesRegex(ValueError, "native activation counts"):
            evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["reset"]["scene_reset_verified"] = False
        with self.assertRaisesRegex(ValueError, "new scene after reset"):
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
            payload = receipt()
            for index in (1, 4):
                payload["takes"][index]["metrics"]["audio"]["rms"] = math.sqrt((0.25 + 0.015625) / 2)
            (directory / "protection_receipt.json").write_text(json.dumps(payload), encoding="utf-8")
            projection = (Path(evidence.__file__).resolve().parents[2] /
                          "crates/contracts/gen-core-h3/src/h3_q8_proof_inventory.json")
            (directory / "h3-q8-source.json").write_bytes(projection.read_bytes())
            def chunk(name, data):
                return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

            image = directory / "protection_contact_sheet.png"
            width, height = 768, 1120
            raw = (b"\x01" + bytes([72, 19, 111]) + bytes((width - 1) * 3)) * height
            png = (b"\x89PNG\r\n\x1a\n"
                   + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
            image.write_bytes(png)
            self.assertEqual(evidence.decode_contact_sheet(png), bytes([72, 19, 111]) * width * height)

            frames = 165_334
            data_size = frames * 8
            for name in ("control", "protected"):
                path = directory / f"{name}.wav"
                with path.open("wb") as stream:
                    stream.write(struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + data_size,
                                             b"WAVEfmt ", 18, 3, 2, 32_000, 256_000, 8, 32, 0,
                                             b"fact", 4, frames, b"data", data_size))
                    stream.write(struct.pack("<ff", 0.5, -0.125) * frames)
            self.assertIn("attention", evidence.verify_artifacts(directory, "mlx"))
            image.write_bytes(png[:33])
            with self.assertRaisesRegex(ValueError, "complete PNG terminator"):
                evidence.verify_artifacts(directory, "mlx")
            image.write_bytes(png)
            wav = directory / "protected.wav"
            audio = payload["takes"][4]["metrics"]["audio"]
            with wav.open("r+b") as stream:
                stream.seek(58)
                stream.write(struct.pack("<f", float("nan")))
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                evidence.verify_wav(wav, audio)
            with wav.open("r+b") as stream:
                stream.seek(58)
                stream.write(struct.pack("<f", 0.75))
            with self.assertRaisesRegex(ValueError, "reported PCM peak/RMS"):
                evidence.verify_wav(wav, audio)
            with wav.open("r+b") as stream:
                stream.truncate(58 + data_size - 1)
            with self.assertRaisesRegex(ValueError, "protected.wav differs"):
                evidence.verify_wav(wav, audio)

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
                "scene_reset_verified": index == 10,
                "settings": deepcopy(evidence.SETTINGS["reset" if index == 10 else "control"]),
                "observed_protection": deepcopy(receipt()["reset"]["observed_protection"]) if index == 10 else None,
            })
        with self.assertRaisesRegex(ValueError, "alias the same state"):
            evidence.summarize_chains(control, control)
        protected = deepcopy(control)
        protected_treatment = receipt()["takes"][4]
        for index, take in enumerate(protected[1:], start=1):
            take["state_digest"] = f"{index + 100:064x}"
            take["parent_digest"] = protected[index - 1]["state_digest"]
            if index != 10:
                take["settings"] = deepcopy(protected_treatment["settings"])
                take["observed_protection"] = deepcopy(protected_treatment["observed_protection"])
        protected[19]["metrics"]["mean_origin_histogram_distance"] = 0.125
        report = evidence.summarize_chains(control, protected)
        self.assertEqual(report["end_frame"], 1739)
        self.assertEqual(report["sample_frames_at_end"], 2_318_667)
        self.assertEqual(report["reset_take_indices"], [10])
        self.assertEqual(report["per_take_deltas"][-1]["mean_origin_histogram_distance"], -0.125)
        protected[8]["start_frame"] += 1
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            evidence.summarize_chains(control, protected)
