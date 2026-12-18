"""CPU-only coverage of native H3 continuous proof evidence contracts."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
import zlib

from scripts.ci import h3_windows_evidence as evidence
from scripts.ci import model_inference_proofs as proof
from scripts.ci import model_proof_resources as resources


def pairs(items):
    return [list(pair) for pair in sorted(items)]


def receipt():
    audio = {"sample_rate": 32_000, "channels": 2, "samples_per_channel": 642_667,
             "pcm_sha256": "a" * 64, "peak_abs": 0.5, "rms": 0.5}
    output = {"frames": 482, "video_sha256": "b" * 64, "audio": audio}
    uninterrupted = {
        "early_evaluations": pairs(evidence.EARLY), "late_evaluations": pairs(evidence.LATE),
        "scene_evaluations": [[0, 2], [0, 3]], "scene_front_applications": pairs(evidence.LATE),
        "context_evaluations": [[1, 2], [1, 3]], "clean_av_context": pairs(evidence.CLEAN_AV_CONTEXT),
        "front_target_evaluations": [],
        "excluded_front_video_planes": [[window, step, (1, 2, 1)[window]] for window, step in sorted(evidence.LATE)],
        "clean_origin": {"bootstrap_sha256": "d" * 64, "decode_input_sha256": "d" * 64},
        "fusions": pairs(evidence.FUSIONS), "max_weight_sum_error": 1e-7,
        "elapsed_seconds": 100.0, "output": output,
    }
    resumed = {
        "early_evaluations": [], "late_evaluations": [[0, 3], [1, 3], [2, 3]],
        "scene_evaluations": [], "scene_front_applications": [[0, 3], [1, 3], [2, 3]],
        "context_evaluations": [], "clean_av_context": [], "front_target_evaluations": [],
        "excluded_front_video_planes": [[0, 3, 1], [1, 3, 2], [2, 3, 1]],
        "clean_origin": {"bootstrap_sha256": "d" * 64, "decode_input_sha256": "d" * 64},
        "fusions": [[1, 3], [2, 3]], "max_weight_sum_error": 1e-7,
        "elapsed_seconds": 20.0, "output": deepcopy(output),
    }
    return {
        "schema_version": 1, "backend": "mlx", **evidence.GEOMETRY,
        "conditioning": {"checkpoint": "base", "task": "t2va", "inputs": []},
        "scene_protection": {"front_frame": "origin", "start_step": 2},
        "windows": [{"start_frame": start, "physical_frames": 192, "valid_frames": frames,
                     "seed": i + 7534, "prompt": f"moving dialogue {i}"}
                    for i, (start, frames) in enumerate(zip(evidence.STARTS, evidence.VALID_FRAMES))],
        "checkpoint": {"completed_late_steps": 1, "sha256": "c" * 64, "bytes": 1024,
                       **dict.fromkeys(evidence.CHECKPOINT_FLAGS, True)},
        "uninterrupted": uninterrupted, "resumed": resumed,
    }


class H3WindowsEvidence(unittest.TestCase):
    def test_cuda_windows_selects_either_registered_card_or_automatic(self):
        backend = "candle-cuda"
        selection = proof.H3_WINDOWS_PROOFS[backend]
        registry = json.loads(proof.REGISTRY_PATH.read_text(encoding="utf-8"))
        rows = proof.select(tuple(row for row in registry if proof.identity(row) == selection), selection, backend)
        self.assertEqual(resources.fixed_cards(rows), set())
        self.assertEqual(proof.device_set(rows[0]), frozenset({"candle-cuda"}))
        base = {"backend": proof.POLICY_BACKENDS[backend]}
        for uuid in resources.REGISTERED_CUDA_CARDS:
            with self.subTest(uuid=uuid):
                policy = dict(base, cudaDeviceUuid=uuid)
                value = {"selection": selection, "policy": policy}
                self.assertEqual(proof.request(json.dumps(value), backend), value)
                self.assertFalse(resources.card_free_policy(policy))
        automatic = proof.request(json.dumps({"selection": selection, "policy": base}), backend)
        self.assertTrue(resources.card_free_policy(automatic["policy"]))
        for invalid in ("GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", None):
            with self.subTest(uuid=invalid), self.assertRaisesRegex(ValueError, "registered CUDA UUID"):
                proof.request(json.dumps({"selection": selection, "policy": dict(base, cudaDeviceUuid=invalid)}), backend)


    def test_exact_beyond_cap_scenario_and_independent_resume(self):
        data = receipt()
        expected = evidence.verify_receipt(data, "mlx")
        self.assertEqual(expected["frames"], 482)
        self.assertEqual(expected["audio"]["samples_per_channel"], 642_667)
        mutations = (
            ("late_evaluations", [[0, 3], [1, 3], [1, 3]]),
            ("early_evaluations", [[0, 0]]),
            ("fusions", [[1, 3]]),
            ("max_weight_sum_error", 0.01),
        )
        for key, invalid in mutations:
            with self.subTest(key=key):
                mutated = receipt()
                mutated["resumed"][key] = invalid
                with self.assertRaises(ValueError):
                    evidence.verify_receipt(mutated, "mlx")
        data["resumed"]["output"]["audio"]["pcm_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "differs from the uninterrupted stream"):
            evidence.verify_receipt(data, "mlx")

    def test_requires_actual_scene_bootstrap_and_reuse(self):
        for arm, key, wrong in (
            ("uninterrupted", "scene_evaluations", []),
            ("resumed", "scene_evaluations", [[0, 2]]),
            ("uninterrupted", "scene_front_applications", [[0, 1], *pairs(evidence.LATE)[1:]]),
            ("resumed", "scene_front_applications", [[0, 3], [1, 3]]),
        ):
            with self.subTest(arm=arm, key=key):
                data = receipt()
                data[arm][key] = wrong
                with self.assertRaisesRegex(ValueError, "scene"):
                    evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["scene_protection"]["start_step"] = 0
        with self.assertRaisesRegex(ValueError, "delayed front-only"):
            evidence.verify_receipt(data, "mlx")

    def test_rejects_missing_or_recomputed_clean_av_context(self):
        for arm, key, wrong in (
            ("uninterrupted", "context_evaluations", []),
            ("uninterrupted", "clean_av_context", [[1, 0, 12, 64], *pairs(evidence.CLEAN_AV_CONTEXT)[1:]]),
            ("resumed", "context_evaluations", [[1, 2], [1, 3]]),
            ("resumed", "clean_av_context", [[2, 0, 12, 65]]),
            ("resumed", "front_target_evaluations", [[0, 3]]),
        ):
            with self.subTest(arm=arm, key=key):
                data = receipt()
                data[arm][key] = wrong
                with self.assertRaises(ValueError):
                    evidence.verify_receipt(data, "mlx")

    def test_rejects_a_contaminated_first_plane_and_unexcluded_velocity(self):
        data = receipt()
        data["uninterrupted"]["clean_origin"]["decode_input_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "exact clean bootstrap first plane"):
            evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["resumed"]["clean_origin"] = {"bootstrap_sha256": "f" * 64, "decode_input_sha256": "f" * 64}
        with self.assertRaisesRegex(ValueError, "resumed clean bootstrap differs"):
            evidence.verify_receipt(data, "mlx")
        data = receipt()
        data["resumed"]["excluded_front_video_planes"][1][-1] = 0
        with self.assertRaisesRegex(ValueError, "excluded substituted velocity"):
            evidence.verify_receipt(data, "mlx")

    def test_rejects_uncropped_timeline_and_unverified_checkpoint(self):
        data = receipt()
        data["windows"][2]["valid_frames"] = 192
        with self.assertRaisesRegex(ValueError, "final crop"):
            evidence.verify_receipt(data, "mlx")
        for flag in evidence.CHECKPOINT_FLAGS:
            with self.subTest(flag=flag):
                data = receipt()
                data["checkpoint"][flag] = False
                with self.assertRaisesRegex(ValueError, "verified first late checkpoint"):
                    evidence.verify_receipt(data, "mlx")

    def test_cuda_requires_a_per_window_prompt_change(self):
        data = receipt()
        data["backend"] = "candle-cuda"
        prompt = data["windows"][0]["prompt"]
        for window in data["windows"]:
            window["prompt"] = prompt
        with self.assertRaisesRegex(ValueError, "per-window prompt change"):
            evidence.verify_receipt(data, "candle-cuda")

    def test_requires_effective_base_text_conditioning_for_both_backends(self):
        for backend in ("mlx", "candle-cuda"):
            data = receipt()
            data["backend"] = backend
            self.assertEqual(evidence.verify_receipt(data, backend)["conditioning"], evidence.CONDITIONING)
            for key, wrong in (("checkpoint", "reference"), ("task", "ref2va"), ("inputs", ["image"])):
                with self.subTest(backend=backend, key=key):
                    data = receipt()
                    data["backend"] = backend
                    data["conditioning"][key] = wrong
                    with self.assertRaisesRegex(ValueError, "resolved Base text-only"):
                        evidence.verify_receipt(data, backend)

    def test_decodes_moving_previews_and_replays_real_pcm_hash(self):
        data = receipt()
        frames = 642_667
        samples = struct.pack("<ff", 0.5, -0.5) * frames
        for key in ("uninterrupted", "resumed"):
            data[key]["output"]["audio"]["pcm_sha256"] = hashlib.sha256(samples).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "windows_receipt.json").write_text(json.dumps(data), encoding="utf-8")
            projection = (Path(evidence.__file__).resolve().parents[2] /
                          "crates/contracts/gen-core-h3/src/h3_q8_proof_inventory.json")
            q8_receipt = json.loads(projection.read_text(encoding="utf-8"))
            reference = q8_receipt["components"].pop("transformer_ref")
            asset_file = directory / "h3-q8-source.json"
            asset_file.write_text(json.dumps(q8_receipt), encoding="utf-8")

            def chunk(name, data):
                return struct.pack(">I", len(data)) + name + data + struct.pack(">I", zlib.crc32(name + data))

            width, height = 768, 336
            scanline = b"\0" + b"".join(bytes([n, n, n]) * 192 for n in (0, 32, 64, 128))
            png = (b"\x89PNG\r\n\x1a\n"
                   + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
                   + chunk(b"IDAT", zlib.compress(scanline * height)) + chunk(b"IEND", b""))
            (directory / "windows_contact_sheet.png").write_bytes(png)
            wav = directory / "continuous.wav"
            header = struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + len(samples),
                                 b"WAVEfmt ", 18, 3, 2, 32_000, 256_000, 8, 32, 0,
                                 b"fact", 4, frames, b"data", len(samples))
            wav.write_bytes(header + samples)
            verified = evidence.verify_artifacts(directory, "mlx")
            self.assertEqual(verified["frames"], 482)
            self.assertEqual(len(verified["audio_spans"]), 3)
            self.assertEqual(verified["preview_motion_fraction"], [1.0, 1.0, 1.0])
            first_end = evidence.sample_boundary(172)
            with wav.open("r+b") as stream:
                stream.seek(58)
                stream.write(bytes(first_end * 8))
            with self.assertRaisesRegex(ValueError, "silent channel in sample span"):
                evidence.verify_artifacts(directory, "mlx")
            wav.write_bytes(header + samples)
            q8_receipt["components"]["transformer_ref"] = reference
            asset_file.write_text(json.dumps(q8_receipt), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exact Q8 projection"):
                evidence.verify_artifacts(directory, "mlx")
            q8_receipt["components"].pop("transformer_ref")
            asset_file.write_text(json.dumps(q8_receipt), encoding="utf-8")
            with wav.open("r+b") as stream:
                stream.seek(58)
                stream.write(struct.pack("<f", -0.5))  # Same peak and RMS, wrong samples.
            with self.assertRaisesRegex(ValueError, "native PCM digest"):
                evidence.verify_artifacts(directory, "mlx")
