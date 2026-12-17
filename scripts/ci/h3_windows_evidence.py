"""Validate the streamed, source-bound native H3 continuous-video proof."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.ci.h3_protection_evidence import (
    SHA256,
    bounded_number,
    decode_contact_sheet,
    sample_boundary,
    verify_q8_projection,
    verify_wav,
)


GEOMETRY = {"width": 384, "height": 224, "fps": 24, "frames": 482,
            "steps": 4, "early_steps": 2, "overlap_frames": 39}
STARTS = (0, 153, 306)
VALID_FRAMES = (192, 192, 176)
PHYSICAL_FRAMES = 192
SHEET = (768, 336)
OUTPUT_ENDS = (172, 325, 482)
MIN_MOTION_FRACTION = 0.01
CONDITIONING = {"checkpoint": "base", "task": "t2va", "inputs": []}
SCENE_PROTECTION = {"front_frame": "origin", "start_step": 2}
SCENE_BOOTSTRAP = frozenset(((0, 2), (0, 3)))
CONTEXT_FINISH = frozenset(((1, 2), (1, 3)))
CLEAN_AV_CONTEXT = frozenset((window, step, 12, 65) for window in (1, 2) for step in (0, 1))
EARLY = frozenset((window, step) for window in range(3) for step in (0, 1))
LATE = frozenset((window, step) for window in range(3) for step in (2, 3))
FUSIONS = frozenset((window, step) for window in (1, 2) for step in (2, 3))
CHECKPOINT_FLAGS = ("resume_verified", "corruption_rejected", "changed_input_rejected", "partial_output_refused")


def is_digest(value) -> bool:
    return isinstance(value, str) and SHA256.fullmatch(value) is not None


def verify_rows(actual, expected: frozenset, label: str, width: int = 2) -> None:
    if (not isinstance(actual, list) or len(actual) != len(expected)
            or any(not isinstance(pair, list) or len(pair) != width
                   or any(type(index) is not int for index in pair) for pair in actual)
            or {tuple(pair) for pair in actual} != expected):
        raise ValueError(f"H3 window proof {label} does not cover its exact native evaluations")


def verify_run(run, resumed: bool) -> dict:
    label = "resumed" if resumed else "uninterrupted"
    if (not isinstance(run, dict) or not bounded_number(run.get("elapsed_seconds"))
            or run["elapsed_seconds"] <= 0.0):
        raise ValueError(f"H3 window proof lacks timings for the {label} run")
    late = frozenset(pair for pair in LATE if pair[1] == 3) if resumed else LATE
    fusions = frozenset(pair for pair in FUSIONS if pair[1] == 3) if resumed else FUSIONS
    verify_rows(run.get("early_evaluations"), frozenset() if resumed else EARLY, f"{label} early")
    verify_rows(run.get("late_evaluations"), late, f"{label} late")
    verify_rows(run.get("scene_evaluations"), frozenset() if resumed else SCENE_BOOTSTRAP,
                 f"{label} scene bootstrap")
    verify_rows(run.get("scene_front_applications"), late, f"{label} scene front anchor")
    verify_rows(run.get("context_evaluations"), frozenset() if resumed else CONTEXT_FINISH,
                f"{label} clean context finish")
    verify_rows(run.get("clean_av_context"), frozenset() if resumed else CLEAN_AV_CONTEXT,
                f"{label} applied clean AV context", width=4)
    verify_rows(run.get("front_target_evaluations"), frozenset(), f"{label} substituted front target")
    excluded = frozenset((window, step, (1, 2, 1)[window]) for window, step in late)
    verify_rows(run.get("excluded_front_video_planes"), excluded, f"{label} excluded substituted velocity", width=3)
    origin = run.get("clean_origin")
    if (not isinstance(origin, dict) or set(origin) != {"bootstrap_sha256", "decode_input_sha256"}
            or not is_digest(origin["bootstrap_sha256"]) or origin["bootstrap_sha256"] != origin["decode_input_sha256"]):
        raise ValueError(f"H3 window proof {label} did not decode the exact clean bootstrap first plane")
    verify_rows(run.get("fusions"), fusions, f"{label} fusion")
    if not bounded_number(run.get("max_weight_sum_error"), 1e-6):
        raise ValueError(f"H3 window proof {label} fusion weights are not normalized")
    output = run.get("output")
    if (not isinstance(output, dict) or output.get("frames") != GEOMETRY["frames"]
            or not is_digest(output.get("video_sha256"))):
        raise ValueError(f"H3 window proof {label} video does not cover the exact timeline")
    audio = output.get("audio")
    if (not isinstance(audio, dict) or audio.get("sample_rate") != 32_000 or audio.get("channels") != 2
            or audio.get("samples_per_channel") != sample_boundary(GEOMETRY["frames"])
            or not is_digest(audio.get("pcm_sha256"))
            or not bounded_number(audio.get("peak_abs")) or not bounded_number(audio.get("rms"))
            or not 0 < audio["rms"] <= audio["peak_abs"]):
        raise ValueError(f"H3 window proof {label} audio does not cover the exact sample clock")
    return output


def verify_receipt(value: dict, backend: str) -> dict:
    if (not isinstance(value, dict) or type(value.get("schema_version")) is not int or value["schema_version"] != 1
            or backend not in ("mlx", "candle-cuda") or value.get("backend") != backend
            or any(type(value.get(key)) is not int or value[key] != expected for key, expected in GEOMETRY.items())):
        raise ValueError("H3 window proof differs from the approved source geometry or backend")
    if value.get("conditioning") != CONDITIONING:
        raise ValueError("H3 window proof requires the resolved Base text-only conditioning route")
    if value.get("scene_protection") != SCENE_PROTECTION:
        raise ValueError("H3 window proof requires the approved delayed front-only scene anchor")
    windows = value.get("windows")
    if not isinstance(windows, list) or len(windows) != len(STARTS):
        raise ValueError("H3 window proof needs all three native windows")
    seeds, prompts = set(), set()
    for window, start, valid in zip(windows, STARTS, VALID_FRAMES, strict=True):
        if (not isinstance(window, dict) or window.get("start_frame") != start
                or window.get("physical_frames") != PHYSICAL_FRAMES or window.get("valid_frames") != valid
                or type(window.get("seed")) is not int or not 0 <= window["seed"] < 2**64
                or window["seed"] in seeds
                or not isinstance(window.get("prompt"), str) or not window["prompt"].strip()):
            raise ValueError("H3 window proof has wrong starts, final crop, seed or prompt")
        seeds.add(window["seed"])
        prompts.add(window["prompt"])
    if len(prompts) < 2:
        raise ValueError("H3 window proof must include a per-window prompt change")
    checkpoint = value.get("checkpoint")
    if (not isinstance(checkpoint, dict) or type(checkpoint.get("completed_late_steps")) is not int
            or checkpoint["completed_late_steps"] != 1 or not is_digest(checkpoint.get("sha256"))
            or type(checkpoint.get("bytes")) is not int or checkpoint["bytes"] <= 0
            or any(checkpoint.get(key) is not True for key in CHECKPOINT_FLAGS)):
        raise ValueError("H3 window proof lacks the verified first late checkpoint and its rejection controls")
    uninterrupted = verify_run(value.get("uninterrupted"), resumed=False)
    resumed = verify_run(value.get("resumed"), resumed=True)
    if uninterrupted != resumed:
        raise ValueError("H3 resumed video or PCM differs from the uninterrupted stream")
    if value["uninterrupted"]["clean_origin"] != value["resumed"]["clean_origin"]:
        raise ValueError("H3 resumed clean bootstrap differs from the uninterrupted first plane")
    return {"frames": uninterrupted["frames"], "video_sha256": uninterrupted["video_sha256"],
            "audio": uninterrupted["audio"], "checkpoint": checkpoint,
            "conditioning": value["conditioning"], "scene_protection": value["scene_protection"],
            "scene_observations": {
                name: {key: value[name][key] for key in ("scene_evaluations", "scene_front_applications",
                                                               "context_evaluations", "clean_av_context",
                                                               "front_target_evaluations", "excluded_front_video_planes",
                                                               "clean_origin")}
                for name in ("uninterrupted", "resumed")
            },
            "elapsed_seconds": {name: value[name]["elapsed_seconds"] for name in ("uninterrupted", "resumed")}}


def verify_artifacts(directory: Path, backend: str) -> dict:
    receipt = json.loads((directory / "windows_receipt.json").read_text(encoding="utf-8"))
    result = verify_receipt(receipt, backend)
    verify_q8_projection(directory, include_reference=False)
    pixels = decode_contact_sheet((directory / "windows_contact_sheet.png").read_bytes(), size=SHEET)
    width, _ = SHEET
    stride, panel_width, panel_height = width * 3, width * 3 // 4, 112
    motion = []
    for row in range(3):
        panels = tuple(bytearray() for _ in range(4))
        for y in range(row * panel_height, (row + 1) * panel_height):
            for panel, target in enumerate(panels):
                offset = y * stride + panel * panel_width
                target.extend(pixels[offset:offset + panel_width])
        pairs = zip(panels[:-1], panels[1:], strict=True)
        changed_fraction = max(
            sum(max(abs(left[i + channel] - right[i + channel]) for channel in range(3)) >= 2
                for i in range(0, len(left), 3)) / (len(left) // 3)
            for left, right in pairs
        )
        if changed_fraction < MIN_MOTION_FRACTION:
            raise ValueError(f"H3 window proof window {row} lacks visible changes across its previews")
        motion.append(changed_fraction)
    result["preview_motion_fraction"] = motion
    result["audio_spans"] = verify_wav(directory / "continuous.wav", result["audio"],
                                      span_ends=tuple(sample_boundary(end) for end in OUTPUT_ENDS))
    return result
