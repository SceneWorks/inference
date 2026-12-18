"""Verify the guarded LTX-2.3 continuous A/V and recovery proof."""
from __future__ import annotations

import json
import math
from pathlib import Path

from scripts.ci.ltx_carry_evidence import DEVICE, WINDOW_BINDINGS, digest, exact
from scripts.ci.proof_png import decode_rgb_png
from scripts.ci.proof_wav import verify_float_stereo_wav

ARTIFACTS = ("ltx23_windows_receipt.json", "ltx23_windows_contact_sheet.png", "ltx23_windows_continuous.wav")
SAMPLE_RATE = 48_000
FRAMES = 1027
STARTS = (0, 336, 672)
FRAME_ENDS = (348, 684, FRAMES)
SAMPLE_ENDS = tuple(frame * SAMPLE_RATE // 24 for frame in FRAME_ENDS)
SAMPLES = SAMPLE_ENDS[-1]
WAV_BYTES = 58 + 8 * SAMPLES
CHECKPOINT_LIMIT = 2 * 1024**3
VIDEO_ROWS = (4, 8, 4)
AUDIO_ROWS = (26, 52, 26)
PROMPTS = (
    "A medium tracking shot of a person in a yellow jacket walking through a bright greenhouse. "
    "Their footsteps and soft spoken words are audible.",
    "The same person in the yellow jacket pauses and turns left to point out a row of plants. "
    "The camera pans with the gesture; the person continues speaking softly.",
    "The person in the yellow jacket walks toward the far greenhouse door as the camera follows. "
    "Their quiet speech and footsteps continue among the plants.",
)


def check_route(value: dict, backend: str) -> None:
    if value["selection"] != WINDOW_BINDINGS.get(backend):
        return
    cap = value["policy"].get("stdoutCapBytes")
    if type(cap) is not int or cap < WAV_BYTES:
        raise ValueError("LTX-2.3 window proof requires an artifact cap that fits the complete stereo WAV")


def pairs(windows, steps) -> set[tuple[int, int]]:
    return {(window, step) for window in windows for step in steps}


def observations(arm: dict, key: str, expected: set[tuple], label: str) -> None:
    rows = arm.get(key)
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError(f"LTX-2.3 {label} has wrong {key} coverage")
    if any(not isinstance(row, list) or any(type(value) is not int for value in row) for row in rows):
        raise ValueError(f"LTX-2.3 {label} contains invalid {key} records")
    if {tuple(row) for row in rows} != expected:
        raise ValueError(f"LTX-2.3 {label} has wrong {key} observations")


def finite_positive(value: object) -> bool:
    return type(value) in (int, float) and 0 < value < math.inf


def verify_arm(arm: dict, resumed: bool) -> dict:
    label = "resumed" if resumed else "uninterrupted"
    if not isinstance(arm, dict):
        raise ValueError(f"LTX-2.3 missing {label} execution")
    early = pairs(range(3), (8, 9) if resumed else (0, 1, 8, 9))
    late_steps = (7, 10) if resumed else (*range(2, 8), 10)
    late = pairs(range(3), late_steps)
    scene_steps = (10,) if resumed else late_steps
    observations(arm, "early_evaluations", early, label)
    observations(arm, "late_evaluations", late, label)
    observations(arm, "scene_evaluations", pairs((0,), scene_steps), label)
    observations(arm, "context_evaluations", pairs((1,), scene_steps), label)
    observations(arm, "scene_front_applications", {(w, step) for w, step in early | late if w}, label)
    observations(arm, "clean_av_context", {(w, step, 4, 26) for w, step in early if w}, label)
    observations(arm, "fusions", {(w, step, VIDEO_ROWS[w], AUDIO_ROWS[w]) for w, step in late}, label)

    weight_error = arm.get("max_weight_sum_error")
    if type(weight_error) not in (int, float) or not 0 <= weight_error <= 1e-6:
        raise ValueError(f"LTX-2.3 {label} joint fusion weights were not normalized")
    chunks = [[w, fs, fe, ss, se] for w, (fs, fe, ss, se) in enumerate(zip(
        (0, *FRAME_ENDS[:-1]), FRAME_ENDS, (0, *SAMPLE_ENDS[:-1]), SAMPLE_ENDS, strict=True))]
    exact(arm, {"chunks": chunks, "max_buffered_frames": max(row[2] - row[1] for row in chunks)}, label)
    if not finite_positive(arm.get("elapsed_seconds")):
        raise ValueError(f"LTX-2.3 {label} lacks elapsed time")
    origin = arm.get("clean_origin")
    if (not isinstance(origin, dict) or not digest(origin.get("bootstrap_sha256"))
            or origin.get("decode_input_sha256") != origin["bootstrap_sha256"]):
        raise ValueError(f"LTX-2.3 {label} lacks the preserved Stage 2 decode origin")
    output = arm.get("output")
    exact(output, {"frames": FRAMES}, f"{label} output")
    audio = output.get("audio")
    exact(audio, {"sample_rate": SAMPLE_RATE, "channels": 2, "samples_per_channel": SAMPLES}, f"{label} output audio")
    if (not digest(output.get("video_sha256")) or not digest(audio.get("pcm_sha256"))
            or not finite_positive(audio.get("peak_abs")) or not finite_positive(audio.get("rms"))):
        raise ValueError(f"LTX-2.3 {label} lacks measured video and audio output")
    return output


def verify_receipt(receipt: dict, backend: str) -> dict:
    exact(receipt, {"schema_version": 1, "family": "ltx_2_3", "backend": DEVICE[backend],
                    "width": 256, "height": 192, "fps": 24, "frames": FRAMES, "overlap_frames": 25,
                    "stage_steps": [8, 3], "handoff_step": 2, "scene_strength": 0.25}, "window study")
    exact(receipt.get("conditioning"), {"checkpoint": "distilled", "task": "t2va", "inputs": []}, "conditioning")
    windows = receipt.get("windows")
    if not isinstance(windows, list) or len(windows) != 3:
        raise ValueError("LTX-2.3 window study requires three physical windows")
    for index, (window, start, valid, prompt) in enumerate(zip(windows, STARTS, (361, 361, 355), PROMPTS, strict=True)):
        exact(window, {"start_frame": start, "physical_frames": 361, "valid_frames": valid,
                       "audio_start_latent": start * 25 // 24, "seed": 7537 + index, "prompt": prompt}, "physical window")
    checkpoint = receipt.get("checkpoint")
    exact(checkpoint, {"completed_late_sweeps": 5, "resume_verified": True, "changed_input_rejected": True,
                       "corruption_rejected": True, "partial_output_refused": True,
                       "byte_limit": CHECKPOINT_LIMIT}, "checkpoint")
    size = checkpoint.get("bytes")
    if type(size) is not int or not 0 < size <= CHECKPOINT_LIMIT or not digest(checkpoint.get("sha256")):
        raise ValueError("LTX-2.3 window study lacks the verified bounded checkpoint")
    left, right = receipt.get("uninterrupted"), receipt.get("resumed")
    baseline, replay = verify_arm(left, False), verify_arm(right, True)
    if baseline != replay or left["clean_origin"] != right["clean_origin"]:
        raise ValueError("LTX-2.3 resumed output or clean origin differs from uninterrupted")
    return {"frames": FRAMES, "checkpoint_bytes": size, "output": baseline,
            "elapsed_seconds": {name: receipt[name]["elapsed_seconds"] for name in ("uninterrupted", "resumed")}}


def verify_preview(path: Path) -> None:
    width, height, panel_width, panel_height = 768, 336, 192, 112
    image = decode_rgb_png(path.read_bytes(), width, height, "LTX-2.3 windows contact sheet")
    stride, panel_stride = width * 3, panel_width * 3
    for y in range(0, height, panel_height):
        panels = [b"".join(image[r * stride + x:r * stride + x + panel_stride]
                           for r in range(y, y + panel_height))
                  for x in range(0, stride, panel_stride)]
        if any(panel == panel[:3] * (len(panel) // 3) for panel in panels):
            raise ValueError("LTX-2.3 windows contact sheet contains a flat preview")
        motions = (sum(abs(a - b) >= 2 for a, b in zip(left, right, strict=True))
                   for left, right in zip(panels[:-1], panels[1:], strict=True))
        if max(motions) < len(panels[0]) // 100:
            raise ValueError("LTX-2.3 windows contact sheet lacks motion on a strip")


def verify_artifacts(directory: Path, backend: str) -> dict:
    receipt, sheet, wav = (directory / name for name in ARTIFACTS)
    result = verify_receipt(json.loads(receipt.read_text(encoding="utf-8")), backend)
    verify_preview(sheet)
    result["pcm_spans"] = verify_float_stereo_wav(wav, result["output"]["audio"], sample_rate=SAMPLE_RATE,
                                                  span_ends=SAMPLE_ENDS, min_rms=1e-4)
    return result
