from copy import deepcopy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.ci import h3_protection_evidence as h3
from scripts.ci import ltx_carry_evidence as ltx
from scripts.ci import model_inference_proofs as proof
from scripts.ci import model_proof_resources as resources
from scripts.ci import video_long_chain_evidence as evidence
from scripts.ci.z_image_tier2_fixture import png


DECODED_LTX = {
    "without_adapter_rejected": True, "with_adapter_rendered": True, "decoded_video_frames": 65,
    "ltx25_rejected": True, "appended_video_tokens": 48, "ic_lora_applied_projections": 10,
    "ic_lora_applied_strength": 0.25,
}


def digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


def fixture(backend, family):
    count = evidence.TAKE_COUNTS[backend]
    reset_index = evidence.RESET_INDICES[backend]
    prompts = evidence.frozen_prompts(backend, family)
    spec = evidence.FIXTURES[family]
    geometry = spec.geometry
    frames = geometry["frames"]
    rate = spec.sample_rate

    def arm(name):
        takes = []
        for index in range(count):
            start = index * (frames - geometry["overlap_frames"])
            label = f"{name}-{index}" if index else "common-parent"
            previous = takes[-1] if index else None
            reset = index == reset_index
            active = index and not reset and name == "protected"
            takes.append({
                "index": index, "start_frame": start, "seed": 7545 + index, "prompt": prompts[index],
                "join_cut_sample": h3.sample_boundary(start + geometry["audio_hold_frames"], rate) if index else None,
                "state_digest": digest(label), "scene_digest": (
                    digest(label) if not index or reset else previous["scene_digest"]
                ),
                "metric_origin_index": reset_index if index >= reset_index else 0,
                "metric_origin_frame": geometry["overlap_frames"] - geometry["regenerate_frames"]
                if index >= reset_index else 0,
                "metric_origin_digest": digest(f"{label}-decoded") if not index or reset
                else previous["metric_origin_digest"],
                "parent_digest": previous["state_digest"] if index else None,
                "unheld_video_digest": digest(f"{label}-motion"), "scene_reset_verified": reset,
                "elapsed_seconds": 105.5, "video_hold_exact": True if index else None,
                "audio_hold_exact": True if index else None,
                "h3_front_steps": [2, 3] if active and family == "h3" else [],
                "ltx_scene_strength": 0.25 if active and family == "ltx_2_3" and backend != "mlx" else 0,
                "metrics": {
                    **dict.fromkeys(h3.FEATURES, 0.25), "frame_count": frames,
                    "moving_pairs": 3, "seam_luma_delta": 0.25 if index else None,
                    "audio": {"sample_rate": rate, "channels": 2, "rms": 0.25, "peak_abs": 0.25,
                              "samples_per_channel": h3.sample_boundary(start + frames, rate)
                              - h3.sample_boundary(start, rate)},
                },
            })
        return takes

    data = {
        "schema_version": 1, "family": family, "backend": ltx.DEVICE[backend], "sample_rate": rate,
        **deepcopy(geometry), "control": arm("control"), "protected": arm("protected"),
        "decoded_guide": None if family == "h3" else deepcopy(DECODED_LTX),
    }
    if family == "ltx_2_3" and backend == "mlx":
        for name in ("control", "protected"):
            for take in data[name]:
                index, start = take["index"], take["start_frame"]
                previous = data[name][index - 1] if index else None
                active = name == "protected" and index != 0 and index != reset_index
                scene = digest(take["scene_digest"] + "-stage1")
                take.update({
                    "id": f"{name}-{index:02}" if index else "parent", "arm": name if index else "parent",
                    "parent_id": previous["id"] if previous else None,
                    "reloaded_parent_sha256": take["parent_digest"], "state_sha256": take["state_digest"],
                    "scene_sha256": take["scene_digest"], "scene_strength": 0.0, "stage1_scene_sha256": scene,
                    "decoded_video_frames": frames, "audio_sample_rate": rate, "audio_channels": 2,
                    "audio_sample_frames": take["metrics"]["audio"]["samples_per_channel"],
                })
                audio_start = ltx.audio_boundary(start)
                audio_rows = ltx.audio_boundary(start + frames) - audio_start
                take["stages"] = [{
                    "stage": stage, "steps": steps, "video_shape": [9, 128, height, width],
                    "sampler_route": "ltx_denoise_av_tokens" if active and stage == 1 else "ltx_denoise_av",
                    "audio_shape": [audio_rows, 8, 16], "video_held_rows": 3 if index else 0,
                    "audio_held_rows": ltx.audio_boundary(start + 12) - audio_start if index else 0,
                    "video_hold_exact": True if index else None, "audio_hold_exact": True if index else None,
                    "video_first_interval_frames": [start - 7, start + 1] if index else [0, 1],
                    "audio_start_latent": audio_start, "scene_anchor_row": None,
                    "unheld_video_sha256": digest(take["id"] + "-stage1") if stage == 1 else take["unheld_video_digest"],
                } for stage, steps, height, width in ((1, 8, 4, 6), (2, 3, 8, 12))]
                if active:
                    plain = 216 + audio_rows + 1024
                    extra = ((plain + 24)**2 - plain**2) * 32 * 8 + 24 * 4096 * 64 + 240 * (128 * 8 + 7) * 4
                    take["native_history"] = {
                        "admission": {"target_tokens": 216, "appended_tokens": 24, "audio_tokens": audio_rows,
                                      "prompt_token_bound": 1024, "heads": 32, "features": 4096,
                                      "extra_workspace_bytes": extra, "carry_bytes": 100_000_000,
                                      "total_extra_bytes": 100_000_000 + extra, "available_bytes": 200_000_000},
                        "input": {"stage": 1, "strength": 1.0, "target_tokens": 216, "appended_tokens": 24,
                                  "held_target_tokens": 72, "target_prefix_exact": True, "history_mask_zero": True,
                                  "history_interval_frames": [start - 15, start - 7],
                                  "first_held_interval_frames": [start - 7, start + 1],
                                  "spatial_positions_exact": True, "native_scene_sha256": scene},
                        "output": {"stage": 1, "solver_tokens": 240, "generated_tokens": 216,
                                   "generated_shape": [1, 128, 9, 4, 6], "target_grid_exact": True,
                                   "final_history_sha256": scene},
                    }
    if family == "ltx_2_3" or backend == "candle-cuda":
        parent, first = data["control"][:2]
        baseline = deepcopy(DECODED_LTX) if family == "ltx_2_3" else {
            "composed_guide": True, "source_audio_sample_frames": 29_334, "metrics": deepcopy(first["metrics"]),
        }
        if family == "h3":
            baseline["metrics"]["audio"]["samples_per_channel"] = h3.sample_boundary(frames)
        data["decoded_guide"] = {
            **baseline, "index": 1, "seed": first["seed"], "prompt": first["prompt"],
            "parent_digest": parent["state_digest"], "native_carry_used": False,
            "source_frame_start": first["start_frame"], "source_frame_count": 22 if family == "h3" else 9,
            "decoded_video_frames": frames,
        }
    if backend == "mlx" and family == "h3":
        data["full_ablation"] = dict(
            deepcopy(data["protected"][1]), state_digest=digest("full"), unheld_video_digest=digest("full-motion"),
            settings=deepcopy(h3.SETTINGS["protected"]), observed_protection={
                "front_steps": [2, 3], "trailing_steps": [0, 1, 2, 3], "noised_steps": [0, 1, 2, 3],
                "balanced_layers_by_step": [h3.BLOCKS] * 4,
                "front_evaluations": 2, "trailing_evaluations": 4,
                "noised_evaluations": 4, "balanced_blocks": len(h3.BLOCKS) * 4,
            },
        )
    return data


class LongChainEvidence(unittest.TestCase):
    def test_exact_manual_only_selectors_configs_and_sealed_assets(self):
        rows = tuple(row for row in json.loads(proof.REGISTRY_PATH.read_text(encoding="utf-8"))
                     if evidence.family_for(proof.identity(row)))
        self.assertEqual(len(rows), 4)
        for row in rows:
            selection, backend = proof.identity(row), row["backend"]
            family = evidence.family_for(selection)
            with self.subTest(binding=selection):
                for alias in ("all", row["package"], row["package"] + "/" + row["fqn"]):
                    with self.assertRaisesRegex(ValueError, "no cases"):
                        proof.select(rows, alias, backend)
                self.assertEqual(proof.select(rows, selection, backend), (row,))
                proof.validate_contract(row, required=True)
                bound = proof.bind_hub_snapshots((row,), {})
                expected = {ltx.MODEL, ltx.GEMMA, ltx.ADAPTER} if family == "ltx_2_3" else set()
                self.assertEqual(set(bound), expected)
                env, count = next(iter(evidence.configuration(selection, backend).items()))
                self.assertIn(env, row["required_environment"])
                self.assertEqual(count, "20" if backend == "mlx" else "4")
                self.assertEqual(proof.expected_configuration_environment(row)[env], {"present": True, "value": count})
                value = {"selection": selection, "policy": {"backend": proof.POLICY_BACKENDS[backend]}}
                if backend == "mlx":
                    value.update(runner="nax-cv-validation")
                    if family == "h3":
                        value["download_missing"] = True
                with self.assertRaisesRegex(ValueError, "output cap"):
                    proof.request(json.dumps(value), backend)
                value["policy"]["stdoutCapBytes"] = 16 * 1024**2
                self.assertEqual(proof.request(json.dumps(value), backend), value)
                if backend == "mlx":
                    value["runner"] = "nax"
                    with self.assertRaisesRegex(ValueError, "cv-validation"):
                        proof.request(json.dumps(value), backend)
                else:
                    self.assertFalse(resources.fixed_cards((row,)))
                    self.assertTrue(resources.card_free_policy(value["policy"]))
                    for uuid in resources.REGISTERED_CUDA_CARDS:
                        value["policy"]["cudaDeviceUuid"] = uuid
                        self.assertEqual(proof.request(json.dumps(value), backend), value)
                        self.assertFalse(resources.card_free_policy(value["policy"]))
                    value["policy"]["cudaDeviceUuid"] = "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
                    with self.assertRaisesRegex(ValueError, "registered CUDA UUID"):
                        proof.request(json.dumps(value), backend)

    def test_matched_complete_native_arms(self):
        for backend, family in (("mlx", "h3"), ("mlx", "ltx_2_3"),
                                ("candle-cuda", "h3"), ("candle-cuda", "ltx_2_3")):
            data = fixture(backend, family)
            summary = evidence.verify_receipt(data, backend, family)
            self.assertEqual(summary["takes"], evidence.TAKE_COUNTS[backend])
            self.assertEqual(summary["reset_take_indices"], [evidence.RESET_INDICES[backend]])
            for arm, index, key, value in (
                ("protected", 1, "prompt", "not matched"),
                ("protected", 2, "parent_digest", data["control"][1]["state_digest"]),
                ("control", 1, "audio_hold_exact", False),
                ("control", 1, "join_cut_sample", 1),
                ("protected", 1, "unheld_video_digest", data["control"][1]["unheld_video_digest"]),
                ("protected", 0, "state_digest", digest("different parent")),
                ("protected", evidence.RESET_INDICES[backend], "scene_digest",
                 data["protected"][evidence.RESET_INDICES[backend] - 1]["scene_digest"]),
                ("protected", 1, "h3_front_steps" if family == "h3" else "ltx_scene_strength",
                 [] if family == "h3" else (0.25 if backend == "mlx" else 0.0)),
            ):
                broken = deepcopy(data)
                broken[arm][index][key] = value
                with self.subTest(backend=backend, family=family, key=key), self.assertRaises(ValueError):
                    evidence.verify_receipt(broken, backend, family)
            if data["decoded_guide"]:
                broken = deepcopy(data)
                broken["decoded_guide"]["native_carry_used"] = True
                with self.assertRaisesRegex(ValueError, "native_carry_used"):
                    evidence.verify_receipt(broken, backend, family)
            data["protected"] = deepcopy(data["control"])
            with self.assertRaises(ValueError):
                evidence.verify_receipt(data, backend, family)

    def test_mlx_native_history_requires_past_tokens_frozen_source_and_admission(self):
        data = fixture("mlx", "ltx_2_3")
        evidence.verify_receipt(data, "mlx", "ltx_2_3")
        for section, field, wrong in (
            ("admission", "appended_tokens", 0), ("admission", "extra_workspace_bytes", 0),
            ("admission", "available_bytes", 0), ("admission", "total_extra_bytes", 1),
            ("input", "stage", 2), ("input", "strength", 0.25), ("input", "held_target_tokens", 0),
            ("input", "target_prefix_exact", False), ("input", "history_mask_zero", False),
            ("input", "history_interval_frames", [113, 121]), ("input", "spatial_positions_exact", False),
            ("input", "native_scene_sha256", digest("other native plane")),
            ("output", "solver_tokens", 216), ("output", "generated_tokens", 240),
            ("output", "generated_shape", [1, 128, 10, 4, 6]), ("output", "target_grid_exact", False),
            ("output", "final_history_sha256", digest("changed history")),
        ):
            invalid = deepcopy(data)
            invalid["protected"][3]["native_history"][section][field] = wrong
            with self.subTest(section=section, field=field), self.assertRaises(ValueError):
                evidence.verify_receipt(invalid, "mlx", "ltx_2_3")
        for stage, field, wrong in (
            (0, "scene_anchor_row", 4), (1, "scene_anchor_row", 4),
            (0, "sampler_route", "ltx_denoise_av"), (1, "sampler_route", "ltx_denoise_av_tokens"),
            (0, "video_hold_exact", False), (1, "audio_hold_exact", False),
            (1, "video_first_interval_frames", [0, 1]),
        ):
            invalid = deepcopy(data)
            invalid["protected"][3]["stages"][stage][field] = wrong
            with self.subTest(stage=stage, field=field), self.assertRaises(ValueError):
                evidence.verify_receipt(invalid, "mlx", "ltx_2_3")
        for arm, index in (("control", 3), ("protected", 10)):
            invalid = deepcopy(data)
            invalid[arm][index]["native_history"] = deepcopy(data["protected"][3]["native_history"])
            with self.subTest(arm=arm, index=index), self.assertRaises(ValueError):
                evidence.verify_receipt(invalid, "mlx", "ltx_2_3")
        invalid = deepcopy(data)
        invalid["protected"][3]["stage1_scene_sha256"] = digest("unexpected reset")
        with self.assertRaisesRegex(ValueError, "scene lineage"):
            evidence.verify_receipt(invalid, "mlx", "ltx_2_3")
        del data["protected"][3]["native_history"]
        with self.assertRaisesRegex(ValueError, "lacks stage-one native history"):
            evidence.verify_receipt(data, "mlx", "ltx_2_3")

    def test_schedule_preserves_the_original_cycle_at_the_cut(self):
        schedule = json.loads(evidence.PROMPT_FIXTURE.read_text(encoding="utf-8"))
        subject = schedule["subject"]["h3"]
        mlx = evidence.frozen_prompts("mlx", "h3")
        self.assertEqual(mlx[0], schedule["parent"]["h3"])
        self.assertEqual(mlx[1], f"{subject} {schedule['beats'][0]}")
        self.assertEqual(mlx[9], f"{subject} {schedule['beats'][8]}")
        self.assertEqual(mlx[10], f"{subject} {schedule['reset_beat']}")
        self.assertEqual(mlx[11], f"{subject} {schedule['beats'][1]}")
        self.assertEqual(mlx[19], mlx[1])

    def test_rejects_changed_matched_prompts_at_and_after_reset(self):
        for backend in evidence.TAKE_COUNTS:
            data = fixture(backend, "ltx_2_3")
            indices = (0, 1, evidence.RESET_INDICES[backend], evidence.TAKE_COUNTS[backend] - 1)
            for index in set(indices):
                invalid = deepcopy(data)
                for arm in ("control", "protected"):
                    invalid[arm][index]["prompt"] = "The same subject sits quietly in an empty room."
                if index == 1:
                    invalid["decoded_guide"]["prompt"] = invalid["control"][index]["prompt"]
                with self.subTest(backend=backend, index=index), self.assertRaisesRegex(ValueError, "frozen prompt"):
                    evidence.verify_receipt(invalid, backend, "ltx_2_3")

    def test_metric_origin_tracks_each_arms_own_later_scene(self):
        reset = evidence.RESET_INDICES["mlx"]
        for field, wrong in (
            ("metric_origin_frame", 0), ("metric_origin_index", 0), ("metric_origin_digest", digest("earlier frame")),
        ):
            data = fixture("mlx", "h3")
            data["protected"][reset + 1][field] = wrong
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "metric.origin"):
                evidence.verify_receipt(data, "mlx", "h3")
        data = fixture("mlx", "h3")
        data["protected"][reset]["metric_origin_digest"] = data["protected"][0]["metric_origin_digest"]
        with self.assertRaisesRegex(ValueError, "decoded scene metric origin"):
            evidence.verify_receipt(data, "mlx", "h3")

        # An independently measured origin can contain identical pixels across arms.
        shared_decoded_pixels = data["control"][reset]["metric_origin_digest"]
        for take in data["protected"][reset:]:
            take["metric_origin_digest"] = shared_decoded_pixels
        evidence.verify_receipt(data, "mlx", "h3")

    def test_media_replay_rejects_flat_preview_and_pcm_tampering(self):
        data = fixture("candle-cuda", "ltx_2_3")
        with tempfile.TemporaryDirectory() as scratch:
            directory = Path(scratch)
            receipt, sheet, control, protected, control_joins, protected_joins = (
                directory / name for name in evidence.COMMON_OUTPUTS
            )
            size = 768 * 112 * 3
            row = (bytes(range(251)) * (size // 251 + 1))[:size]
            sheet.write_bytes(png(768, 112 * 7, row * 7))
            (directory / "ltx23_decoded_guide.png").write_bytes(png(768, 112, row))
            def write_test_wav(path, count):
                pcm = struct.pack("<ff", 0.25, -0.25) * count
                header = struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + len(pcm), b"WAVEfmt ",
                                     18, 3, 2, 48000, 384000, 8, 32, 0, b"fact", 4, count, b"data", len(pcm))
                path.write_bytes(header + pcm)
                return hashlib.sha256(pcm).hexdigest()

            data["join_audio"] = {}
            for name, path, joins in (("control", control, control_joins), ("protected", protected, protected_joins)):
                audio = data[name][-1]["metrics"]["audio"]
                count = audio["samples_per_channel"]
                audio["pcm_sha256"] = write_test_wav(path, count)
                half_second = 24_000
                data["join_audio"][name] = {
                    "samples_per_channel": half_second * len(data[name]), "sample_rate": 48000,
                    "channels": 2, "peak_abs": 0.25, "rms": 0.25,
                    "pcm_sha256": write_test_wav(joins, half_second * len(data[name])),
                }
                span_digest = hashlib.sha256(struct.pack("<ff", 0.25, -0.25) * half_second).hexdigest()
                for take in data[name]:
                    take["metrics"]["audio"]["join_pcm_sha256"] = span_digest
            receipt.write_text(json.dumps(data), encoding="utf-8")
            replay = evidence.verify_artifacts(directory, "candle-cuda", "ltx_2_3")
            self.assertEqual(replay["takes"], 4)
            self.assertEqual([span["sample_end"] for span in replay["join_audio_spans"]["control"]],
                             [24_000, 48_000, 72_000, 96_000])
            self.assertEqual([span["timeline_cut_sample"] for span in replay["join_audio_spans"]["control"]],
                             [None, 104_000, 184_000, 264_000])
            with control_joins.open("r+b") as wav:
                wav.seek(58 + 24_000 * 8)
                wav.write(struct.pack("<ff", -0.25, 0.25))
            with self.assertRaisesRegex(ValueError, "sample span 24000..48000"):
                evidence.verify_artifacts(directory, "candle-cuda", "ltx_2_3")
            write_test_wav(control_joins, 96_000)
            with control.open("r+b") as wav:
                wav.seek(58)
                wav.write(struct.pack("<ff", -0.25, 0.25))
            with self.assertRaisesRegex(ValueError, "PCM digest"):
                evidence.verify_artifacts(directory, "candle-cuda", "ltx_2_3")
            sheet.write_bytes(png(768, 112 * 7, bytes(size * 7)))
            with self.assertRaisesRegex(ValueError, "flat frame"):
                evidence.verify_artifacts(directory, "candle-cuda", "ltx_2_3")
