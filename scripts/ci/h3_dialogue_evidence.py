"""Validate the independent 50-evaluation MLX H3 dialogue comparison."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import h3_protection_evidence as protection
from .proof_png import decode_rgb_png

BINDING = "mlx-gen-minimax-h3/integration/protection_real::h3_native_dialogue_real"
EVIDENCE_KEY = "h3_dialogue_evidence"
ROOT = Path(__file__).resolve().parents[2]
FIXTURES = ROOT / "crates/media/mlx-gen/mlx-gen-minimax-h3/tests/fixtures/dialogue"
REFERENCE_PATH = "docs/migration/evidence/sc-16956/pulid-reference.png"
GEOMETRY = {"width": 384, "height": 224, "frames": 124, "fps": 24, "steps": 50,
            "overlap_frames": 39, "regenerate_frames": 17, "audio_hold_frames": 13,
            "video_join_frame": 107, "audio_join_frame": 98, "audio_join_sample": 130667}
TAKES = ("parent", "control", "protected")
CHILD_ALIGNMENT_PREFIX = 267
FLOAT_STEREO_WAV_HEADER = 58


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_digest(value) -> bool:
    return isinstance(value, str) and protection.SHA256.fullmatch(value) is not None


def verify_holds(holds: dict) -> None:
    expected = {"video_source_range": [0, 7], "video_target_range": [0, 7],
                "audio_source_range": [0, 21], "audio_target_range": [0, 21],
                "join": {"start_frame": 85, "video_join_frame": 107, "audio_join_frame": 98,
                         "drop_previous_frames": 17, "drop_incoming_frames": 22,
                         "retained_parent_pcm": [0, 130667], "retained_child_pcm": [17334, 165334]}}
    if not isinstance(holds, dict) or any(holds.get(k) != v for k, v in expected.items()):
        raise ValueError("H3 dialogue lacks exact native held row spans")
    for kind in ("video", "audio", "scene"):
        source = holds.get(f"{kind}_source_sha256")
        target = holds.get(f"{kind}_target_sha256")
        valid = (isinstance(source, list) and len(source) == 2 and all(map(is_digest, source))
                 if kind == "audio" else is_digest(source))
        if not valid or source != target:
            raise ValueError(f"H3 dialogue {kind} rows differ after reopening native carry")


def verify_execution(take: dict, name: str) -> None:
    settings = {"front_start_step": 25 if name == "protected" else None,
                "front_frame": "Origin" if name == "protected" else None,
                "scene_source": "Inherit" if name == "protected" else None,
                "trailing_start_step": None, "context_noise": 0.0,
                "attention_balance": None, "attention_blocks": []}
    if take.get("settings") != settings or take.get("completed_steps") != list(range(1, 51)):
        raise ValueError("H3 dialogue must complete 50 evaluations with the declared controls")
    observed = take.get("observed_protection")
    if name == "protected":
        expected = {"front_steps": list(range(25, 50)), "front_evaluations": 25,
                    "trailing_steps": [], "trailing_evaluations": 0, "noised_steps": [],
                    "noised_evaluations": 0, "balanced_blocks": 0,
                    "balanced_layers_by_step": [[] for _ in range(50)]}
        if not isinstance(observed, dict) or any(observed.get(k) != v for k, v in expected.items()):
            raise ValueError("H3 dialogue Front must activate on native evaluations 25 through 49 only")
    elif "observed_protection" not in take or observed is not None:
        raise ValueError("H3 dialogue parent and ordinary child must use ordinary sampling")
    policies = take.get("quality_policy")
    if not isinstance(policies, list) or any(not isinstance(row, dict) for row in policies):
        raise ValueError("H3 dialogue lacks native quality policy")
    native = [row.get("value") for row in policies if row.get("stage") == "h3_scene_protection"]
    if native != ([observed] if observed is not None else []):
        raise ValueError("H3 dialogue scene-protection claim disagrees with native quality policy")
    residency = [row.get("value") for row in policies if row.get("stage") == "h3_residency"]
    if (len(residency) != 1 or not isinstance(residency[0], dict)
            or residency[0].get("task") != "Ref2va" or "transformer_window" not in residency[0]
            or residency[0]["transformer_window"] is not None
            or any(row.get("stage") == "step_cache" for row in policies)
            or "adapter_digest" not in take or take["adapter_digest"] is not None):
        raise ValueError("H3 dialogue must use staged resident Reference without adapters or skipped steps")
    sampling = {"state": "resolved", "value": [{"stage": "h3_joint", "solver": "flow_euler",
                "estimator": "velocity", "controls": {"video_shift_bits": 1094713344,
                                                        "audio_shift_bits": 1077936128}}]}
    if take.get("execution_sampling") != sampling:
        raise ValueError("H3 dialogue lacks observed ordinary video/audio shifts and solver")
    schedule = take.get("execution_schedule")
    if not isinstance(schedule, dict) or schedule.get("state") != "resolved":
        raise ValueError("H3 dialogue lacks native numeric schedule digests")
    rows = schedule.get("value")
    if not isinstance(rows, list) or len(rows) != 2:
        raise ValueError("H3 dialogue requires both native modality schedules")
    for row, stage in zip(rows, ("h3_video", "h3_audio"), strict=True):
        if not isinstance(row, dict) or row.get("stage") != stage or not isinstance(row.get("digest"), dict):
            raise ValueError("H3 dialogue needs both modality schedule digests")
        grid = row["digest"]
        if grid.get("element") != "f32_le_bits" or grid.get("count") != 51 or not is_digest(grid.get("sha256")):
            raise ValueError("H3 dialogue native schedule must have 50 evaluations and terminal sigma")


def verify_receipt(receipt: dict, backend: str) -> dict:
    expected = {"schema_version": 1, "backend": "mlx", "quant": "q8", "checkpoint": "reference",
                "load_shape": "EagerMaterialization", **GEOMETRY}
    if backend != "mlx" or not isinstance(receipt, dict) or any(receipt.get(k) != v for k, v in expected.items()):
        raise ValueError("H3 dialogue receipt does not match registered Q8 Reference geometry and clocks")
    reference = receipt.get("reference")
    actual_source = digest((ROOT / REFERENCE_PATH).read_bytes())
    if (not isinstance(reference, dict) or reference.get("source_path") != REFERENCE_PATH
            or reference.get("source_sha256") != actual_source
            or (reference.get("width"), reference.get("height")) != (256, 256)
            or not is_digest(reference.get("rgb_sha256"))):
        raise ValueError("H3 dialogue must use the committed portrait at the fixed aspect-preserving size")
    takes = receipt.get("takes")
    if not isinstance(takes, list) or len(takes) != 3 or not is_digest(receipt.get("contact_sheet_sha256")):
        raise ValueError("H3 dialogue needs exactly one parent and two matched children and a contact sheet")
    for index, (take, name) in enumerate(zip(takes, TAKES, strict=True)):
        start = 0 if index == 0 else 85
        end = start + 124
        prompt_bytes = (FIXTURES / ("parent.txt" if index == 0 else "child.txt")).read_bytes()
        expected = {"name": name, "prompt": prompt_bytes.decode("utf-8"), "prompt_sha256": digest(prompt_bytes),
                    "reference_rgb_sha256": reference["rgb_sha256"], "checkpoint": "reference",
                    "start_frame": start, "end_frame": end, "pcm_start": protection.sample_boundary(start),
                    "pcm_end": protection.sample_boundary(end),
                    "pcm_decoder_origin": 113600 if index else 0,
                    "pcm_alignment_prefix": CHILD_ALIGNMENT_PREFIX if index else 0,
                    "stage_residency": True, "stream_transformer_blocks": False,
                    "sampling": {"seed": 7545 if index == 0 else 7546, "steps": 50, "guidance": 1.0, "shift": 12.0},
                    "preview_indices": [14, 48, 82, 106] if index == 0 else [0, 22, 46, 110]}
        if (not isinstance(take, dict) or any(take.get(k) != v for k, v in expected.items())
                or not all(is_digest(take.get(k)) for k in ("state_digest", "reopened_digest", "weights_digest", "wav_sha256"))
                or take["reopened_digest"] != take["state_digest"]
                or not protection.bounded_number(take.get("elapsed_seconds")) or take["elapsed_seconds"] <= 0):
            raise ValueError(f"H3 dialogue {name} lacks exact take, prompt, carry or clock provenance")
        verify_execution(take, name)
        if ("parent_digest" not in take or take["parent_digest"] != (takes[0]["state_digest"] if index else None)
                or take["weights_digest"] != takes[0]["weights_digest"]
                or take["execution_schedule"] != takes[0]["execution_schedule"]):
            raise ValueError("H3 dialogue children must fork the same reopened parent and use the same source and schedule")
        if index:
            verify_holds(take.get("held_rows"))
        elif "held_rows" not in take or take["held_rows"] is not None:
            raise ValueError("H3 dialogue parent has no preceding carry")
        protection.verify_metrics(take.get("metrics"), 124, start, joined=bool(index))
    if len({take["state_digest"] for take in takes}) != 3:
        raise ValueError("H3 dialogue must contain three distinct native states")
    for kind in ("video", "audio", "scene"):
        field = f"{kind}_source_sha256"
        if takes[1]["held_rows"][field] != takes[2]["held_rows"][field]:
            raise ValueError("H3 dialogue children must restore the same parent rows")
    return {"comparison": protection.delta(takes[1]["metrics"], takes[2]["metrics"]),
            "evaluations_per_take": 50, "front_steps": takes[2]["observed_protection"]["front_steps"]}


def verify_artifacts(directory: Path, backend: str) -> dict:
    receipt = json.loads((directory / "dialogue_receipt.json").read_text(encoding="utf-8"))
    evidence = verify_receipt(receipt, backend)
    protection.verify_q8_projection(directory, include_reference=True)
    reference = decode_rgb_png((directory / "dialogue_reference.png").read_bytes(), 256, 256, "H3 dialogue reference")
    if digest(reference) != receipt["reference"]["rgb_sha256"]:
        raise ValueError("H3 dialogue resized reference differs from the take receipt")
    sheet = (directory / "dialogue_contact_sheet.png").read_bytes()
    if digest(sheet) != receipt["contact_sheet_sha256"]:
        raise ValueError("H3 dialogue contact sheet differs from the receipt")
    decode_rgb_png(sheet, 768, 336, "H3 dialogue contact sheet")
    for take in receipt["takes"]:
        wav = directory / f'{take["name"]}.wav'
        raw = wav.read_bytes()
        if digest(raw) != take["wav_sha256"]:
            raise ValueError("H3 dialogue whole WAV differs from the take receipt")
        # The exact second-window audio origin is 267 sample frames later than its nominal
        # video boundary. The corrected native delivery inserts positive-zero float PCM for
        # that interval in both channels. Check the bytes separately from the overall digest
        # and waveform metrics so a stale unaligned render with the same count cannot pass.
        if take["name"] != "parent":
            prefix_end = FLOAT_STEREO_WAV_HEADER + CHILD_ALIGNMENT_PREFIX * 8
            if raw[FLOAT_STEREO_WAV_HEADER:prefix_end] != bytes(CHILD_ALIGNMENT_PREFIX * 8):
                raise ValueError("H3 dialogue whole child WAV lacks the 267-frame phase-alignment silence")
        protection.verify_wav(wav, take["metrics"]["audio"])
    return evidence
