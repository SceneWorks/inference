import copy
import hashlib
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from scripts.ci import ltx_carry_evidence as carry
from scripts.ci import ltx_windows_evidence as evidence
from scripts.ci import model_inference_proofs as proof
from scripts.ci import model_proof_resources as resources
from scripts.ci.z_image_tier2_fixture import png

SEAL = hashlib.sha256(b"checkpoint").hexdigest()
VIDEO = hashlib.sha256(b"video").hexdigest()
PCM = struct.pack("<ff", 0.25, -0.25) * 2_054_000


def fixture():
    def arm(resumed):
        early = [8, 9] if resumed else [0, 1, 8, 9]
        late = [7, 10] if resumed else [2, 3, 4, 5, 6, 7, 10]
        auxiliary = [10] if resumed else late
        return {
            "early_evaluations": [[w, s] for w in range(3) for s in early],
            "late_evaluations": [[w, s] for w in range(3) for s in late],
            "scene_evaluations": [[0, s] for s in auxiliary],
            "context_evaluations": [[1, s] for s in auxiliary],
            "scene_front_applications": [[w, s] for w in (1, 2) for s in early + late],
            "clean_av_context": [[w, s, 4, 26] for w in (1, 2) for s in early],
            "fusions": [[w, s, v, a] for w, v, a in ((0, 4, 26), (1, 8, 52), (2, 4, 26)) for s in late],
            "max_weight_sum_error": 1e-8,
            "chunks": [[0, 0, 348, 0, 696000], [1, 348, 684, 696000, 1368000],
                       [2, 684, 1027, 1368000, 2054000]],
            "max_buffered_frames": 348,
            "elapsed_seconds": 500 if resumed else 2600,
            "clean_origin": {"bootstrap_sha256": SEAL, "decode_input_sha256": SEAL},
            "output": {"frames": 1027, "video_sha256": VIDEO,
                       "audio": {"sample_rate": 48000, "channels": 2, "samples_per_channel": 2054000,
                                 "pcm_sha256": hashlib.sha256(PCM).hexdigest(), "peak_abs": 0.25, "rms": 0.25}},
        }

    return {
        "schema_version": 1, "family": "ltx_2_3", "backend": "mlx-metal", "width": 256, "height": 192,
        "fps": 24, "frames": 1027, "overlap_frames": 25, "stage_steps": [8, 3],
        "handoff_step": 2, "scene_strength": 0.25, "conditioning": {
            "checkpoint": "distilled", "task": "t2va", "inputs": [],
        },
        "windows": [{"start_frame": start, "physical_frames": 361, "valid_frames": valid,
                     "audio_start_latent": audio, "seed": 7537 + n, "prompt": evidence.PROMPTS[n]}
                    for n, (start, valid, audio) in enumerate(((0, 361, 0), (336, 361, 350), (672, 355, 700)))],
        "checkpoint": {"completed_late_sweeps": 5, "sha256": SEAL, "bytes": 200000000,
                       "byte_limit": 2 * 1024**3, "resume_verified": True,
                       "changed_input_rejected": True, "corruption_rejected": True, "partial_output_refused": True},
        "uninterrupted": arm(False),
        "resumed": arm(True),
    }


class LtxWindowsEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registered = json.loads(proof.REGISTRY_PATH.read_text(encoding="utf-8"))
        cls.rows = tuple(row for row in registered if proof.identity(row) in carry.WINDOW_BINDINGS.values())

    def test_exact_guarded_routes_and_asset_contract(self):
        with self.assertRaisesRegex(ValueError, "no cases"):
            proof.select(self.rows, "all", "mlx")
        for backend, selection in carry.WINDOW_BINDINGS.items():
            with self.subTest(backend=backend):
                rows = proof.select(self.rows, selection, backend)
                self.assertEqual(rows[0]["output_artifacts"], list(evidence.ARTIFACTS))
                self.assertEqual(set(proof.bind_hub_snapshots(rows, {})), {carry.MODEL, carry.GEMMA})
                proof.validate_contract(rows[0], required=True)
                value = {"selection": selection, "policy": {"backend": proof.POLICY_BACKENDS[backend]}}
                if backend == "mlx":
                    value["runner"] = "nax-cv-validation"
                with self.assertRaisesRegex(ValueError, "complete stereo WAV"):
                    proof.request(json.dumps(value), backend)
                value["policy"]["stdoutCapBytes"] = 20 * 1024**2
                self.assertEqual(proof.request(json.dumps(value), backend), value)
                if backend == "candle-cuda":
                    self.assertFalse(resources.fixed_cards(rows))
                    self.assertTrue(resources.card_free_policy(value["policy"]))
                    for uuid in resources.REGISTERED_CUDA_CARDS:
                        value["policy"]["cudaDeviceUuid"] = uuid
                        self.assertEqual(proof.request(json.dumps(value), backend), value)
                        self.assertFalse(resources.card_free_policy(value["policy"]))
                    value["policy"]["cudaDeviceUuid"] = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
                    with self.assertRaisesRegex(ValueError, "registered CUDA UUID"):
                        proof.request(json.dumps(value), backend)

    def test_complete_native_schedule_and_restored_output(self):
        receipt = fixture()
        self.assertEqual(evidence.verify_receipt(receipt, "mlx")["frames"], 1027)
        for key, field, replacement in (
            ("resumed", "fusions", []),
            ("resumed", "scene_front_applications", []),
            ("resumed", "late_evaluations", receipt["uninterrupted"]["late_evaluations"]),
            ("uninterrupted", "chunks", [[0, 0, 1027, 0, 2054000]]),
            ("uninterrupted", "max_weight_sum_error", 0.05),
            ("uninterrupted", "clean_origin", {"bootstrap_sha256": SEAL, "decode_input_sha256": VIDEO}),
            ("checkpoint", "changed_input_rejected", False),
            ("checkpoint", "bytes", 3 * 1024**3),
        ):
            invalid = copy.deepcopy(receipt)
            invalid[key][field] = replacement
            with self.subTest(field=field), self.assertRaises(ValueError):
                evidence.verify_receipt(invalid, "mlx")
        invalid = copy.deepcopy(receipt)
        invalid["windows"][1]["prompt"] = invalid["windows"][0]["prompt"]
        with self.assertRaisesRegex(ValueError, "invalid prompt"):
            evidence.verify_receipt(invalid, "mlx")
        receipt["resumed"]["output"]["audio"]["pcm_sha256"] = VIDEO
        with self.assertRaisesRegex(ValueError, "differs from uninterrupted"):
            evidence.verify_receipt(receipt, "mlx")

    def test_replays_complete_output_and_rejects_silent_interval(self):
        size = len(PCM)
        wav_header = struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + size, b"WAVEfmt ",
                                 18, 3, 2, 48000, 384000, 8, 32, 0, b"fact", 4, 2054000, b"data", size)
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            receipt, sheet, wav = (directory / name for name in evidence.ARTIFACTS)
            receipt.write_text(json.dumps(fixture()), encoding="utf-8")
            pixels = bytes(range(251)) * (768 * 336 * 3 // 251) + bytes(range(768 * 336 * 3 % 251))
            sheet.write_bytes(png(768, 336, pixels))
            wav.write_bytes(wav_header + PCM)
            spans = evidence.verify_artifacts(directory, "mlx")["pcm_spans"]
            self.assertEqual([span["sample_end"] for span in spans], [696000, 1368000, 2054000])
            with wav.open("r+b") as audio:
                audio.seek(58 + 696000 * 8)
                audio.write(bytes((1368000 - 696000) * 8))
            with self.assertRaisesRegex(ValueError, "silent channel"):
                evidence.verify_artifacts(directory, "mlx")
            sheet.write_bytes(png(768, 336, bytes(768 * 336 * 3)))
            with self.assertRaisesRegex(ValueError, "flat preview"):
                evidence.verify_artifacts(directory, "mlx")


if __name__ == "__main__":
    unittest.main()
