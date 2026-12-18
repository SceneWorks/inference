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
                "ltx_scene_strength": 0.25 if active and family == "ltx_2_3" else 0,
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


def observed(mode):
    if mode in ("parent", "control"):
        return None
    front = [2, 3] if mode == "gentle" else []
    return {"front_steps": front, "trailing_steps": [], "noised_steps": [],
            "balanced_layers_by_step": [[] for _ in range(4)], "front_evaluations": len(front),
            "trailing_evaluations": 0, "noised_evaluations": 0, "balanced_blocks": 0}


def stage_fixture(stage):
    data = fixture("mlx", "h3")
    other = "protected" if stage == "control" else "control"
    del data[other]
    if stage == "protected":
        del data["full_ablation"]
    for index, take in enumerate(data[stage]):
        arm = stage if index else "parent"
        name = f"{arm}-{index:02}" if index else arm
        mode = "reset" if index == 10 else "gentle" if arm == "protected" else arm
        take.update(id=name, name=name, arm=arm, settings=deepcopy(h3.SETTINGS[mode]),
                    observed_protection=observed(mode))
    if stage == "control":
        data["full_ablation"].update(id="full_ablation", name="full_ablation", arm="full_ablation")
    parent_audio = data[stage][0]["metrics"]["audio"]
    parent_audio["pcm_sha256"] = hashlib.sha256(
        struct.pack("<ff", 0.25, -0.25) * parent_audio["samples_per_channel"]).hexdigest()
    data.update(stage=stage, parent_rgb_sha256=digest("parent RGB"),
                parent_pcm_sha256=parent_audio["pcm_sha256"], parent_carry_sha256=digest("parent carry"),
                join_audio={stage: {}})
    return data


def write_stage_media(directory, data):
    stage = data["stage"]
    takes = data[stage]
    rate = evidence.FIXTURES["h3"].sample_rate
    size = 768 * 112 * 3
    row = (bytes(range(251)) * (size // 251 + 1))[:size]
    rows = len(takes) + int(stage == "control")
    (directory / "contact_sheet.png").write_bytes(png(768, 112 * rows, row * rows))
    projection = (evidence.PROMPT_FIXTURE.parents[2] / "gen-core-h3/src/h3_q8_proof_inventory.json")
    (directory / "h3-q8-source.json").write_bytes(projection.read_bytes())

    def write_test_wav(name, count):
        pcm = struct.pack("<ff", 0.25, -0.25) * count
        header = struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + len(pcm), b"WAVEfmt ",
                             18, 3, 2, rate, rate * 8, 8, 32, 0, b"fact", 4, count, b"data", len(pcm))
        (directory / name).write_bytes(header + pcm)
        return hashlib.sha256(pcm).hexdigest()

    audio = takes[-1]["metrics"]["audio"]
    audio["pcm_sha256"] = write_test_wav("stage.wav", audio["samples_per_channel"])
    half_second = rate // 2
    data["join_audio"][stage].update(
        samples_per_channel=half_second * len(takes), sample_rate=rate, channels=2, peak_abs=0.25, rms=0.25,
        pcm_sha256=write_test_wav("stage_joins.wav", half_second * len(takes)))
    span_digest = hashlib.sha256(struct.pack("<ff", 0.25, -0.25) * half_second).hexdigest()
    for take in takes:
        take["metrics"]["audio"]["join_pcm_sha256"] = span_digest
    (directory / "long_chain_receipt.json").write_text(json.dumps(data), encoding="utf-8")


class LongChainEvidence(unittest.TestCase):
    def test_exact_manual_only_selectors_configs_and_sealed_assets(self):
        rows = tuple(row for row in json.loads(proof.REGISTRY_PATH.read_text(encoding="utf-8"))
                     if evidence.family_for(proof.identity(row)))
        self.assertEqual(len(rows), 6)
        for row in rows:
            selection, backend = proof.identity(row), row["backend"]
            family = evidence.family_for(selection)
            with self.subTest(binding=selection):
                for alias in ("all", row["package"], row["package"] + "/" + row["fqn"]):
                    with self.assertRaisesRegex(ValueError, "no cases"):
                        proof.select(rows, alias, backend)
                self.assertEqual(proof.select(rows, selection, backend), (row,))
                proof.validate_contract(row, required=True)
                if evidence.stage_for(selection):
                    self.assertEqual(set(row["output_artifacts"]), set(evidence.STAGE_OUTPUTS))
                    self.assertEqual(row["expected_devices"], ["mlx-metal"])
                    self.assertTrue(evidence.h3_binding_matches(selection, backend))
                    self.assertEqual(set(row["required_environment"]), {"H3_LONG_CHAIN_TAKES", "MINIMAX_H3_SNAPSHOT",
                                     "MINIMAX_H3_REFMOD_DIT", "MINIMAX_H3_REFMOD_TE"})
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
                if evidence.stage_for(selection):
                    invalid = deepcopy(value)
                    invalid.pop("download_missing")
                    with self.assertRaisesRegex(ValueError, "download_missing=true"):
                        proof.request(json.dumps(invalid), backend)
                    invalid["policy"]["backend"] = proof.POLICY_BACKENDS["candle-cuda"]
                    invalid.pop("runner")
                    with self.assertRaisesRegex(ValueError, "MLX backend"):
                        proof.request(json.dumps(invalid), "candle-cuda")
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
                 [] if family == "h3" else 0.0),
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

    def test_staged_receipt_is_exactly_one_complete_native_arm(self):
        for stage, binding in evidence.H3_STAGE_BINDINGS.items():
            data = stage_fixture(stage)
            summary = evidence.verify_stage_receipt(data, binding)
            self.assertEqual(summary["stage"], stage)
            self.assertFalse(summary["paired_comparison_complete"])
            self.assertEqual(summary["takes"], 20)
            self.assertEqual(summary["reset_take_indices"], [10])
            with self.assertRaises(ValueError):
                evidence.verify_receipt(data, "mlx", "h3")
            with self.assertRaises(ValueError):
                evidence.verify_stage_receipt(data, evidence.H3_BINDINGS["mlx"])
            mutations = [
                ("stage", lambda copy: copy.update(stage="other")),
                ("other arm", lambda copy: copy.update(other=copy[stage])),
                ("short arm", lambda copy: copy[stage].pop()),
                ("join audio", lambda copy: copy["join_audio"].update(other={})),
                ("parent hash", lambda copy: copy.update(parent_rgb_sha256="0" * 64)),
                ("parent PCM", lambda copy: copy.update(parent_pcm_sha256=digest("different parent PCM"))),
                ("native settings", lambda copy: copy[stage][1]["settings"].update(context_noise=0.15)),
                ("observed protections", lambda copy: copy[stage][1].update(observed_protection={})),
                ("arm identity", lambda copy: copy[stage][1].update(arm="wrong")),
                ("hold", lambda copy: copy[stage][4].update(audio_hold_exact=False)),
                ("reset", lambda copy: copy[stage][10].update(scene_reset_verified=False)),
                ("prompt", lambda copy: copy[stage][19].update(prompt="changed")),
            ]
            mutations.append(("ablation", lambda copy: copy.pop("full_ablation")) if stage == "control" else
                             ("ablation", lambda copy: copy.update(full_ablation={})))
            for name, mutate in mutations:
                broken = deepcopy(data)
                mutate(broken)
                with self.subTest(stage=stage, mutation=name), self.assertRaises(ValueError):
                    evidence.verify_stage_receipt(broken, binding)

    def test_staged_artifacts_and_exact_pair_replay(self):
        with tempfile.TemporaryDirectory() as scratch:
            control_dir, protected_dir = (Path(scratch) / name for name in ("control", "protected"))
            control_dir.mkdir()
            protected_dir.mkdir()
            control, protected = stage_fixture("control"), stage_fixture("protected")
            protected["protected"][0]["elapsed_seconds"] = 109.3
            write_stage_media(control_dir, control)
            write_stage_media(protected_dir, protected)
            binding = evidence.H3_STAGE_BINDINGS["control"]
            key, summary = evidence.verify_binding_artifacts(control_dir, binding, "mlx")
            self.assertEqual(key, evidence.STAGE_EVIDENCE_KEY)
            self.assertNotIn("per_take_deltas", summary)
            self.assertEqual(len(summary["join_audio_spans"]["control"]), 20)
            combined = evidence.combine_stage_receipts(control_dir, protected_dir)
            self.assertEqual(combined["control"][0], combined["protected"][0])
            self.assertEqual(combined["control"][0]["elapsed_seconds"], 105.5)
            self.assertNotIn("stage", combined)
            self.assertEqual(len(evidence.verify_receipt(combined, "mlx", "h3")["per_take_deltas"]), 20)

            with self.assertRaisesRegex(ValueError, "binding"):
                evidence.verify_stage_artifacts(control_dir, evidence.H3_STAGE_BINDINGS["protected"])
            for field in evidence.PARENT_HASH_FIELDS:
                broken = deepcopy(protected)
                broken[field] = digest("different parent")
                if field == "parent_pcm_sha256":
                    broken["protected"][0]["metrics"]["audio"]["pcm_sha256"] = broken[field]
                (protected_dir / "long_chain_receipt.json").write_text(json.dumps(broken), encoding="utf-8")
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "parent hashes differ"):
                    evidence.combine_stage_receipts(control_dir, protected_dir)

            broken = deepcopy(protected)
            broken["protected"][0]["metrics"]["mean_luma"] = 0.26
            (protected_dir / "long_chain_receipt.json").write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "deterministic parent receipt"):
                evidence.combine_stage_receipts(control_dir, protected_dir)
            for forbidden in (control["control"][1], control["full_ablation"]):
                broken = deepcopy(protected)
                broken["protected"][1]["unheld_video_digest"] = forbidden["unheld_video_digest"]
                (protected_dir / "long_chain_receipt.json").write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "indistinguishable native arms|full ablation"):
                    evidence.combine_stage_receipts(control_dir, protected_dir)

            (protected_dir / "long_chain_receipt.json").write_text(json.dumps(protected), encoding="utf-8")
            with (protected_dir / "stage_joins.wav").open("r+b") as wav:
                wav.seek(58 + 16_000 * 8)
                wav.write(struct.pack("<ff", -0.25, 0.25))
            with self.assertRaisesRegex(ValueError, "sample span 16000..32000"):
                evidence.combine_stage_receipts(control_dir, protected_dir)
            write_stage_media(protected_dir, protected)
            with (protected_dir / "stage.wav").open("r+b") as wav:
                wav.seek(58)
                wav.write(struct.pack("<ff", -0.25, 0.25))
            with self.assertRaisesRegex(ValueError, "PCM digest"):
                evidence.combine_stage_receipts(control_dir, protected_dir)
            (control_dir / "h3-q8-source.json").write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exact Q8 projection"):
                evidence.verify_stage_artifacts(control_dir, binding)
            (control_dir / "contact_sheet.png").write_bytes(png(768, 112, bytes(768 * 112 * 3)))
            with self.assertRaisesRegex(ValueError, "wrong RGB8 dimensions"):
                evidence.verify_stage_artifacts(control_dir, binding)
            (control_dir / "contact_sheet.png").write_bytes(png(768, 21 * 112, bytes(768 * 21 * 112 * 3)))
            with self.assertRaisesRegex(ValueError, "flat frame"):
                evidence.verify_stage_artifacts(control_dir, binding)
            (control_dir / "protected.wav").touch()
            with self.assertRaisesRegex(ValueError, "exactly its registered media"):
                evidence.verify_stage_artifacts(control_dir, binding)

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
