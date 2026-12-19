"""Focused proof receipt/asset checks, without model execution."""
from copy import deepcopy
import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from scripts.ci import h3_dialogue_evidence as evidence
from scripts.ci import h3_protection_evidence as protection


def fixture_receipt():
    portrait = {"source_path": evidence.REFERENCE_PATH,
                "source_sha256": evidence.digest((evidence.ROOT / evidence.REFERENCE_PATH).read_bytes()),
                "width": 256, "height": 256, "rgb_sha256": "a" * 64}
    takes = []
    for index, name in enumerate(evidence.TAKES):
        start = 85 if index else 0
        prompt = (evidence.FIXTURES / ("child.txt" if index else "parent.txt")).read_bytes()
        observed = {"front_steps": list(range(25, 50)), "front_evaluations": 25,
                    "trailing_steps": [], "trailing_evaluations": 0,
                    "noised_steps": [], "noised_evaluations": 0, "balanced_blocks": 0,
                    "balanced_layers_by_step": [[] for _ in range(50)]} if index == 2 else None
        policy = [{"stage": "h3_residency", "value": {"transformer_window": None, "task": "Ref2va"}}]
        if observed:
            policy.append({"stage": "h3_scene_protection", "value": deepcopy(observed)})
        holds = {"video_source_range": [0, 7], "video_target_range": [0, 7],
                 "audio_source_range": [0, 21], "audio_target_range": [0, 21],
                 "video_source_sha256": "a" * 64, "video_target_sha256": "a" * 64,
                 "scene_source_sha256": "b" * 64, "scene_target_sha256": "b" * 64,
                 "audio_source_sha256": ["c" * 64, "d" * 64], "audio_target_sha256": ["c" * 64, "d" * 64],
                 "join": {"start_frame": 85, "video_join_frame": 107, "audio_join_frame": 98,
                          "drop_previous_frames": 17, "drop_incoming_frames": 22,
                          "retained_parent_pcm": [0, 130667], "retained_child_pcm": [17334, 165334]}}
        state = str(index) * 64
        takes.append({"name": name, "prompt": prompt.decode(), "prompt_sha256": evidence.digest(prompt),
                      "reference_rgb_sha256": portrait["rgb_sha256"], "checkpoint": "reference",
                      "start_frame": start, "end_frame": start + 124,
                      "pcm_start": protection.sample_boundary(start), "pcm_end": protection.sample_boundary(start+124),
                      "pcm_decoder_origin": 113600 if index else 0,
                      "pcm_alignment_prefix": 267 if index else 0,
                      "stage_residency": True, "stream_transformer_blocks": False,
                      "sampling": {"seed": 7546 if index else 7545, "steps": 50, "guidance": 1.0, "shift": 12.0},
                      "preview_indices": [0, 22, 46, 110] if index else [14, 48, 82, 106],
                      "state_digest": state, "reopened_digest": state, "parent_digest": "0" * 64 if index else None,
                      "weights_digest": "a" * 64, "wav_sha256": "e" * 64, "elapsed_seconds": 1.0,
                      "settings": {"front_start_step": 25 if index == 2 else None, "trailing_start_step": None,
                                   "front_frame": "Origin" if index == 2 else None,
                                   "scene_source": "Inherit" if index == 2 else None,
                                   "context_noise": 0.0, "attention_balance": None, "attention_blocks": []},
                      "completed_steps": list(range(1, 51)), "observed_protection": observed,
                      "quality_policy": policy, "adapter_digest": None,
                      "execution_sampling": {"state": "resolved", "value": [{"stage": "h3_joint", "solver": "flow_euler",
                          "estimator": "velocity", "controls": {"video_shift_bits": 1094713344, "audio_shift_bits": 1077936128}}]},
                      "execution_schedule": {"state": "resolved", "value": [{"stage": f"h3_{modality}",
                          "digest": {"element": "f32_le_bits", "count": 51, "sha256": "f" * 64}}
                          for modality in ("video", "audio")]},
                      "held_rows": holds if index else None,
                      "metrics": {"frame_count": 124, **dict.fromkeys(protection.FEATURES, 0.25),
                                  "seam_luma_delta": 0.125 if index else None, "moving_pairs": 123,
                                  "audio": {"sample_rate": 32_000, "channels": 2,
                                            "samples_per_channel": protection.sample_boundary(start+124)-protection.sample_boundary(start),
                                            "peak_abs": 0.5, "rms": math.sqrt((0.25+0.015625)/2)}}})
    return {"schema_version": 1, "backend": "mlx", "quant": "q8", "checkpoint": "reference",
            "load_shape": "EagerMaterialization", **evidence.GEOMETRY,
            "reference": portrait, "takes": takes, "contact_sheet_sha256": "b" * 64}


def png(width, height):
    pixel = bytes([72, 19, 111])
    def chunk(name, data):
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress((b"\x00" + pixel * width) * height)) + chunk(b"IEND", b""))


class DialogueEvidence(unittest.TestCase):
    def test_accepts_exact_three_way_receipt(self):
        result = evidence.verify_receipt(fixture_receipt(), "mlx")
        self.assertEqual(result["evaluations_per_take"], 50)
        self.assertEqual(result["front_steps"], list(range(25, 50)))

    def test_rejects_early_or_unobserved_front_short_run_and_wrong_source(self):
        changes = [("completed_steps", list(range(1, 5))), ("parent_digest", "c" * 64),
                   ("reopened_digest", "c" * 64), ("prompt", "substitute"),
                   ("reference_rgb_sha256", "c" * 64), ("pcm_end", 278666),
                   ("pcm_alignment_prefix", 0), ("pcm_decoder_origin", 113333),
                   ("adapter_digest", "f" * 64), ("observed_protection", None)]
        for key, value in changes:
            with self.subTest(key=key):
                data = fixture_receipt()
                data["takes"][2][key] = value
                with self.assertRaises(ValueError):
                    evidence.verify_receipt(data, "mlx")
        for field in ("front_steps", "balanced_layers_by_step"):
            with self.subTest(field=field):
                data = fixture_receipt()
                data["takes"][2]["observed_protection"][field] = []
                with self.assertRaises(ValueError):
                    evidence.verify_receipt(data, "mlx")
        data = fixture_receipt()
        data["takes"][2]["held_rows"]["audio_target_sha256"][1] = "f" * 64
        with self.assertRaisesRegex(ValueError, "audio rows differ"):
            evidence.verify_receipt(data, "mlx")
        data = fixture_receipt()
        data["takes"][1]["execution_schedule"]["value"][1]["digest"]["count"] = 50
        with self.assertRaisesRegex(ValueError, "terminal sigma"):
            evidence.verify_receipt(data, "mlx")
        data = fixture_receipt()
        data["takes"].append(deepcopy(data["takes"][2]))
        with self.assertRaisesRegex(ValueError, "exactly one parent"):
            evidence.verify_receipt(data, "mlx")

    def test_verifies_all_three_whole_native_wavs_and_reference_sheet(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            data = fixture_receipt()
            projection = evidence.ROOT / "crates/contracts/gen-core-h3/src/h3_q8_proof_inventory.json"
            (directory / "h3-q8-source.json").write_bytes(projection.read_bytes())
            reference = png(256, 256)
            data["reference"]["rgb_sha256"] = evidence.digest(bytes([72, 19, 111]) * 256 * 256)
            (directory / "dialogue_reference.png").write_bytes(reference)
            sheet = png(768, 336)
            (directory / "dialogue_contact_sheet.png").write_bytes(sheet)
            data["contact_sheet_sha256"] = evidence.digest(sheet)
            for take in data["takes"]:
                take["reference_rgb_sha256"] = data["reference"]["rgb_sha256"]
                frames = take["metrics"]["audio"]["samples_per_channel"]
                size = frames * 8
                prefix = take["pcm_alignment_prefix"]
                take["metrics"]["audio"]["rms"] = math.sqrt((0.25 + 0.015625) / 2 * (frames-prefix) / frames)
                wav = (struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + size, b"WAVEfmt ", 18, 3, 2, 32_000,
                                   256_000, 8, 32, 0, b"fact", 4, frames, b"data", size)
                       + bytes(prefix * 8) + struct.pack("<ff", 0.5, -0.125) * (frames-prefix))
                (directory / f'{take["name"]}.wav').write_bytes(wav)
                take["wav_sha256"] = evidence.digest(wav)
            receipt = directory / "dialogue_receipt.json"
            receipt.write_text(json.dumps(data))
            self.assertIn("comparison", evidence.verify_artifacts(directory, "mlx"))
            for name in evidence.TAKES:
                path = directory / f"{name}.wav"
                exact = path.read_bytes()
                path.write_bytes(exact[:-8])
                with self.assertRaisesRegex(ValueError, "whole WAV differs"):
                    evidence.verify_artifacts(directory, "mlx")
                path.write_bytes(exact)
            for take in data["takes"][1:]:
                path = directory / f'{take["name"]}.wav'
                aligned = path.read_bytes()
                old_rms = take["metrics"]["audio"]["rms"]
                stale = (aligned[:evidence.FLOAT_STEREO_WAV_HEADER]
                         + struct.pack("<ff", 0.5, -0.125) * take["metrics"]["audio"]["samples_per_channel"])
                path.write_bytes(stale)
                take["wav_sha256"] = evidence.digest(stale)
                take["metrics"]["audio"]["rms"] = math.sqrt((0.25+0.015625)/2)
                receipt.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "267-frame phase-alignment silence"):
                    evidence.verify_artifacts(directory, "mlx")
                path.write_bytes(aligned)
                take["wav_sha256"] = evidence.digest(aligned)
                take["metrics"]["audio"]["rms"] = old_rms
                receipt.write_text(json.dumps(data))
            (directory / "dialogue_contact_sheet.png").write_bytes(sheet[:-1])
            with self.assertRaisesRegex(ValueError, "contact sheet differs"):
                evidence.verify_artifacts(directory, "mlx")
            (directory / "dialogue_contact_sheet.png").write_bytes(sheet)
            (directory / "dialogue_reference.png").write_bytes(png(128, 128))
            with self.assertRaisesRegex(ValueError, "wrong RGB8 dimensions"):
                evidence.verify_artifacts(directory, "mlx")
