import copy
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import struct
from tempfile import TemporaryDirectory
import unittest
import wave

from scripts.ci import ltx_carry_evidence as evidence
from scripts.ci import model_inference_proofs as proof
from scripts.ci import model_proof_resources as resources
from scripts.ci.z_image_tier2_fixture import png


def hashed(label):
    return hashlib.sha256(label.encode()).hexdigest()


def fixture_receipt():
    rows = []
    scene = hashed("scene")
    for number, (name, parent, seed, start, audio_start, audio_rows, hold) in enumerate((
        ("parent", None, 7536, 0, 0, 68, 0),
        ("control", "parent", 7537, 40, 42, 67, 12),
        ("protected", "parent", 7537, 40, 42, 67, 12),
        ("control_repeat", "control", 7538, 80, 83, 68, 13),
        ("protected_repeat", "protected", 7538, 80, 83, 68, 13),
        ("reset", "protected", 7539, 80, 83, 68, 13),
    )):
        protected = name.startswith("protected")
        interval = {0: [0, 1], 40: [33, 41], 80: [73, 81]}[start]
        rows.append({
            "id": name, "seed": seed, "parent_id": parent, "start_frame": start,
            "prompt": ("Walk past the tree" if start < 80 else "Turn and run across the field"),
            "state_sha256": hashed(name), "reloaded_parent_sha256": hashed(parent) if parent else None,
            "scene_sha256": hashed("fresh") if name == "reset" else scene,
            "scene_strength": 0.25 if protected else 0, "decoded_video_frames": 65,
            "audio_sample_rate": 48000, "audio_channels": 2, "audio_sample_frames": 130000,
            "pcm_adjustment_samples": 2800 if start == 40 else 880,
            "mean_origin_histogram_distance": 1.5 + number,
            "mean_adjacent_luma_delta": 2 + number,
            "stages": [
                {
                    "stage": stage, "steps": steps, "video_shape": shape, "audio_shape": [audio_rows, 8, 16],
                    "video_held_rows": 3 if parent else 0, "audio_held_rows": hold,
                    "video_hold_exact": True if parent else None, "audio_hold_exact": True if parent else None,
                    "video_first_interval_frames": interval, "audio_start_latent": audio_start,
                    "scene_anchor_row": 4 if protected else None,
                    "unheld_video_sha256": hashed(f"{name}-{stage}"),
                }
                for stage, steps, shape in ((1, 8, [9, 128, 4, 6]), (2, 3, [9, 128, 8, 12]))
            ],
        })
    return {
        "schema_version": 1, "family": "ltx_2_3", "backend": "mlx-metal", "width": 384, "height": 256,
        "frames": 65, "fps": 24, "overlap_frames": 25, "regenerate_frames": 8, "audio_hold_frames": 12,
        "takes": rows, "clip_conditioning": {
            "without_adapter_rejected": True, "with_adapter_rendered": True, "decoded_video_frames": 65,
            "ltx25_rejected": True, "appended_video_tokens": 48,
            "ic_lora_applied_projections": 20, "ic_lora_applied_strength": 0.8,
        },
    }


class LtxCarryEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registered = json.loads(proof.REGISTRY_PATH.read_text(encoding="utf-8"))
        cls.rows = tuple(row for row in registered if proof.identity(row) in evidence.BINDINGS.values())

    def test_registry_and_routes_require_exact_model_proof_and_pins(self):
        with self.assertRaisesRegex(ValueError, "no cases"):
            proof.select(self.rows, "all", "mlx")
        for backend, key in evidence.BINDINGS.items():
            with self.subTest(backend=backend):
                rows = proof.select(self.rows, key, backend)
                row, = rows
                proof.validate_contract(row, required=True)
                self.assertEqual(row["output_artifacts"], list(evidence.ARTIFACTS))
                pins = proof.bind_hub_snapshots(rows, {})
                self.assertEqual(set(pins), {evidence.MODEL, evidence.GEMMA, evidence.ADAPTER})
                with self.assertRaisesRegex(ValueError, "cannot rebind"):
                    proof.bind_hub_snapshots(rows, {"hub_snapshots": {evidence.MODEL: "Other/v@0123456789012345678901234567890123456789"}})
                policy = {"backend": proof.POLICY_BACKENDS[backend]}
                value = {"selection": key, "policy": policy}
                if backend == "mlx":
                    with self.assertRaisesRegex(ValueError, "nax-cv-validation"):
                        proof.request(json.dumps(value), backend)
                    value["runner"] = "nax-cv-validation"
                self.assertEqual(proof.request(json.dumps(value), backend), value)

    def test_cuda_carry_routes_allow_either_registered_card_and_automatic_selection(self):
        backend = "candle-cuda"
        selection = evidence.BINDINGS[backend]
        rows = proof.select(self.rows, selection, backend)
        self.assertEqual(resources.fixed_cards(rows), set())
        self.assertEqual(proof.device_set(rows[0]), frozenset({"candle-cuda"}))
        base = {"backend": proof.POLICY_BACKENDS[backend]}
        for uuid in resources.REGISTERED_CUDA_CARDS:
            with self.subTest(uuid=uuid):
                policy = dict(base, cudaDeviceUuid=uuid)
                value = {"selection": selection, "policy": policy}
                self.assertEqual(proof.request(json.dumps(value), backend)["policy"], policy)
                self.assertFalse(resources.card_free_policy(policy))
        automatic = proof.request(json.dumps({"selection": selection, "policy": base}), backend)
        self.assertTrue(resources.card_free_policy(automatic["policy"]))
        self.assertNotIn("cudaDeviceUuid", automatic["policy"])
        for invalid in ("GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "", None, []):
            with self.subTest(uuid=invalid), self.assertRaisesRegex(ValueError, "registered CUDA UUID"):
                proof.request(json.dumps({"selection": selection, "policy": dict(base, cudaDeviceUuid=invalid)}), backend)

    def test_native_receipts_require_both_stages_exact_clocks_and_matched_changed_prompt(self):
        receipt = fixture_receipt()
        self.assertEqual(evidence.verify_receipt(receipt, "mlx")["prompt_change"],
                         {"mean_origin_histogram_distance": 1, "mean_adjacent_luma_delta": 1})
        for index, field, value in (
            (1, "video_hold_exact", False), (4, "audio_held_rows", 12),
            (2, "scene_anchor_row", 0), (2, "steps", 8), (5, "audio_start_latent", 84),
        ):
            invalid = copy.deepcopy(receipt)
            invalid["takes"][index]["stages"][1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                evidence.verify_receipt(invalid, "mlx")
        receipt["takes"][4]["prompt"] = receipt["takes"][2]["prompt"]
        with self.assertRaisesRegex(ValueError, "unmatched prompts"):
            evidence.verify_receipt(receipt, "mlx")

    def test_pcm_receipt_guards_the_tail_adjustment_on_the_native_clock(self):
        receipt = fixture_receipt()
        for index, head, raw_samples in ((0, 0, 129120), (1, 640, 127200), (3, -640, 129120)):
            with self.subTest(index=index):
                # Native VAE length is 4L-3 mel rows at 100Hz and the BWE
                # vocoder produces 480 samples per mel row at 48kHz.
                rows = receipt["takes"][index]["stages"][0]["audio_shape"][0]
                self.assertEqual(raw_samples, (4 * rows - 3) * 480)
                self.assertEqual(receipt["takes"][index]["pcm_adjustment_samples"], 130000 - raw_samples)
                for tail in (-3361, 3361):
                    valid = copy.deepcopy(receipt)
                    valid["takes"][index]["pcm_adjustment_samples"] = head + tail
                    evidence.verify_receipt(valid, "mlx")
                for tail in (-3362, 3362):
                    invalid = copy.deepcopy(receipt)
                    invalid["takes"][index]["pcm_adjustment_samples"] = head + tail
                    with self.assertRaisesRegex(ValueError, "causal codec endpoint rounding"):
                        evidence.verify_receipt(invalid, "mlx")
        invalid = copy.deepcopy(receipt)
        invalid["takes"][0]["pcm_adjustment_samples"] = True
        with self.assertRaisesRegex(ValueError, "causal codec endpoint rounding"):
            evidence.verify_receipt(invalid, "mlx")

    def test_decoded_clip_requires_actual_tokens_and_applied_adapter(self):
        for field, invalid in (
            ("decoded_video_frames", 64), ("appended_video_tokens", 0),
            ("ic_lora_applied_projections", 0), ("ic_lora_applied_strength", 0.0),
        ):
            for missing in (False, True):
                receipt = fixture_receipt()
                clip = receipt["clip_conditioning"]
                if missing:
                    del clip[field]
                else:
                    clip[field] = invalid
                with self.subTest(field=field, missing=missing), self.assertRaises(ValueError):
                    evidence.verify_receipt(receipt, "mlx")

    def test_verified_windows_paths_are_required_at_successful_readers(self):
        rows = proof.select(self.rows, evidence.BINDINGS["candle-cuda"], "candle-cuda")
        pins = proof.bind_hub_snapshots(rows, {})
        snapshots = {}
        receipts = []
        for slot, pin in pins.items():
            names = sorted(evidence.REQUIRED_FILES[slot]) if slot != evidence.ADAPTER else [pin["subfolder"]]
            folder = PureWindowsPath("E:/huggingface/hub/snapshots") / pin["revision"]
            if slot != evidence.ADAPTER:
                folder /= pin["subfolder"]
            files = [
                {"bytes": 1, "kind": "lfs_sha256",
                 "path": name if slot == evidence.ADAPTER else f"{pin['subfolder']}/{name}",
                 "digest": evidence.ADAPTER_SHA256 if slot == evidence.ADAPTER else hashed(name)}
                for name in names
            ]
            snapshots[slot] = {**pin, "status": "hub_content_verified", "files": files,
                               "path": str(folder / names[0] if slot == evidence.ADAPTER else folder),
                               "manifest_sha256": hashed(slot),
                               "file_versions": {entry["path"]: [[1, 2, 0o100644, 1, 0, 0]] * 2 for entry in files}}
            for name in names:
                if not (name.endswith(".safetensors") or name == "tokenizer.json"):
                    continue
                role = "tokenizer" if name == "tokenizer.json" else "model-weights"
                reader = "test"
                if slot == evidence.ADAPTER:
                    role = "artifact-input"
                    reader = "crates/media/candle-gen/candle-gen/src/train/merge.rs::read_adapter_capped::std::fs::read@8751"
                receipts.append({"role": role, "reader": reader,
                                 "items": [{"absolute_lexical_path": {"display": (folder / name).as_posix()}}]})
        evidence.verify_readers(snapshots, pins, "candle-cuda", receipts)
        codec = next(receipt for receipt in receipts if
                     receipt["items"][0]["absolute_lexical_path"]["display"].endswith("/vocoder.safetensors"))
        codec["items"][0]["provenance"] = {"sha256": hashed("wrong")}
        with self.assertRaisesRegex(ValueError, "reader digest differs"):
            evidence.verify_readers(snapshots, pins, "candle-cuda", receipts)
        del codec["items"][0]["provenance"]
        codec["items"][0]["absolute_lexical_path"]["display"] = "E:/untrusted/vocoder.safetensors"
        with self.assertRaisesRegex(ValueError, "vocoder.safetensors"):
            evidence.verify_readers(snapshots, pins, "candle-cuda", receipts)

    def test_preflight_rejects_same_size_file_replacement_with_preserved_mtime(self):
        rows = proof.select(self.rows, evidence.BINDINGS["mlx"], "mlx")
        pins = proof.bind_hub_snapshots(rows, {})
        with TemporaryDirectory() as temp:
            snapshots = {}
            for slot, pin in pins.items():
                root = Path(temp) / slot
                root.mkdir()
                names = sorted(evidence.REQUIRED_FILES[slot]) if slot != evidence.ADAPTER else [pin["subfolder"]]
                files, versions = [], {}
                for name in names:
                    local = root / name
                    local.write_bytes(b"x")
                    label = name if slot == evidence.ADAPTER else f"{pin['subfolder']}/{name}"
                    files.append({"bytes": 1, "kind": "lfs_sha256", "path": label,
                                  "digest": evidence.ADAPTER_SHA256 if slot == evidence.ADAPTER else hashed("x")})
                    versions[label] = evidence.snapshot_file_version(local)
                snapshots[slot] = {**pin, "status": "hub_content_verified", "files": files,
                                   "path": str(root / names[0] if slot == evidence.ADAPTER else root),
                                   "manifest_sha256": hashed(slot), "file_versions": versions}
            evidence.verify_assets(snapshots, pins, "mlx", check_disk=True)
            vocoder = Path(snapshots[evidence.MODEL]["path"]) / "vocoder.safetensors"
            old = vocoder.stat()
            replacement = Path(temp) / "replacement"
            replacement.write_bytes(b"y")
            os.utime(replacement, ns=(old.st_atime_ns, old.st_mtime_ns))
            replacement.replace(vocoder)
            with self.assertRaisesRegex(ValueError, "changed after staging: vocoder.safetensors"):
                evidence.verify_assets(snapshots, pins, "mlx", check_disk=True)
            with self.assertRaisesRegex(ValueError, "Hub pinned content mismatch"):
                evidence.verify_pinned_file(vocoder, {"bytes": 1, "path": vocoder.name, "kind": "lfs_sha256",
                                                      "digest": hashed("x")})

    def test_media_validation_rejects_a_valid_header_with_corrupt_pixels_or_truncated_audio(self):
        with TemporaryDirectory() as directory:
            directory = Path(directory)
            receipt, sheet, control, protected, guide = (directory / name for name in evidence.ARTIFACTS)
            receipt.write_text(json.dumps(fixture_receipt()), encoding="utf-8")
            sheet.write_bytes(png(768, 672, bytes(range(256)) * (768 * 672 * 3 // 256)))
            guide_pixels = bytes(range(256)) * (768 * 112 * 3 // 256)
            guide.write_bytes(png(768, 112, guide_pixels))
            for path in (control, protected):
                with wave.open(str(path), mode="wb") as stream:
                    stream.setparams((2, 2, 48000, 0, "NONE", ""))
                    stream.writeframes(struct.pack("<hh", 500, -500) * 290000)
            evidence.verify_artifacts(directory, "mlx")
            guide.unlink()
            with self.assertRaises(FileNotFoundError):
                evidence.verify_artifacts(directory, "mlx")
            guide.write_bytes(png(768, 112, bytes(768 * 112 * 3)))
            with self.assertRaisesRegex(ValueError, "flat frame preview"):
                evidence.verify_artifacts(directory, "mlx")
            guide.write_bytes(png(768, 112, guide_pixels))
            raw = sheet.read_bytes()
            sheet.write_bytes(raw[:-20] + bytes(20))
            with self.assertRaisesRegex(ValueError, "PNG"):
                evidence.verify_artifacts(directory, "mlx")
            sheet.write_bytes(raw)
            raw = protected.read_bytes()
            cut = 44 + 184000 * 4
            protected.write_bytes(raw[:cut] + bytes(len(raw) - cut))
            with self.assertRaisesRegex(ValueError, "retained PCM interval 184000:290000 lacks measurable sound"):
                evidence.verify_artifacts(directory, "mlx")
            protected.write_bytes(raw[:44] + struct.pack("<hh", 700, -700) + raw[48:])
            with self.assertRaisesRegex(ValueError, "preserve the same parent"):
                evidence.verify_artifacts(directory, "mlx")
            protected.write_bytes(raw[:-4])
            with self.assertRaisesRegex(ValueError, "RIFF"):
                evidence.verify_artifacts(directory, "mlx")


if __name__ == "__main__":
    unittest.main()
