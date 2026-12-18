"""Verify the dedicated matched native video continuation proofs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

from scripts.ci import h3_protection_evidence as protection
from scripts.ci import ltx_carry_evidence as ltx
from scripts.ci.model_proof_resources import require_registered_cuda_route
from scripts.ci.proof_wav import verify_float_stereo_wav

H3_BINDINGS = {
    "mlx": "mlx-gen-minimax-h3/integration/protection_real::h3_native_long_chain_real",
    "candle-cuda": (
        "candle-gen-minimax-h3/candle_gen_minimax_h3/"
        "model::protection_model_proof::h3_native_long_chain_real"
    ),
}
LTX_BINDINGS = ltx.LONG_CHAIN_BINDINGS
EVIDENCE_KEY = "video_long_chain_evidence"
COMMON_OUTPUTS = (
    "long_chain_receipt.json", "contact_sheet.png", "control.wav", "protected.wav",
    "control_joins.wav", "protected_joins.wav",
)
TAKE_COUNTS = {"mlx": 20, "candle-cuda": 4}
RESET_INDICES = {"mlx": 10, "candle-cuda": 3}
MIN_PEAK, MIN_RMS = 1e-3, 1e-4
SCENE_REPLAY_INDICES = (3, 13)
SCENE_REPLAY_PREVIEW = "ltx23_scene_stage_replays.png"
PROMPT_FIXTURE = (Path(__file__).resolve().parents[2]
                  / "crates/contracts/gen-core-testkit/src/long_chain_prompts.json")


class Fixture(NamedTuple):
    environment: str
    geometry: dict
    sample_rate: int


FIXTURES = {
    "h3": Fixture("H3_LONG_CHAIN_TAKES", {
        "width": 384, "height": 224, "frames": 124, "fps": 24, "stage_steps": [4],
        "overlap_frames": 39, "regenerate_frames": 17, "audio_hold_frames": 13,
    }, 32_000),
    "ltx_2_3": Fixture("LTX23_LONG_CHAIN_TAKES", {
        "width": 384, "height": 256, "frames": 65, "fps": 24, "stage_steps": [8, 3],
        "overlap_frames": 25, "regenerate_frames": 8, "audio_hold_frames": 12,
    }, 48_000),
}


def family_for(binding: str) -> str | None:
    if binding in H3_BINDINGS.values():
        return "h3"
    if binding in LTX_BINDINGS.values():
        return "ltx_2_3"
    return None


def configuration(binding: str, backend: str) -> dict[str, str]:
    family = family_for(binding)
    if family is None:
        return {}
    return {FIXTURES[family].environment: str(TAKE_COUNTS[backend])}


def check_route(value: dict, backend: str) -> None:
    family = family_for(value["selection"])
    if family is None:
        return
    cap = value["policy"].get("stdoutCapBytes")
    if type(cap) is not int or cap < 16 * 1024**2:
        raise ValueError("Long-chain proof needs a 16 MiB output cap for the bounded contact sheet")
    if backend == "mlx" and value.get("runner") != "nax-cv-validation":
        raise ValueError("Long-chain MLX proof requires the provisioned nax-cv-validation route")
    if backend == "candle-cuda":
        require_registered_cuda_route(value["policy"])


def frozen_prompts(backend: str, family: str) -> list[str]:
    schedule = json.loads(PROMPT_FIXTURE.read_text(encoding="utf-8"))
    beats = schedule["beats"]
    subject = schedule["subject"][family]
    reset = RESET_INDICES[backend]
    return [schedule["parent"][family], *(
        f"{subject} {schedule['reset_beat'] if index == reset else beats[(index - 1) % len(beats)]}"
        for index in range(1, TAKE_COUNTS[backend])
    )]


def verify_take(take: dict, previous: dict | None, index: int, fixture: Fixture, prompt: str, *,
                reset: bool, anchored: bool, h3: bool) -> None:
    if not isinstance(take, dict):
        raise ValueError(f"Long-chain take {index} is missing")
    if take.get("prompt") != prompt:
        raise ValueError(f"Long-chain take {index} does not match the frozen prompt schedule")
    frames = fixture.geometry["frames"]
    start = index * (frames - fixture.geometry["overlap_frames"])
    hold = None if previous is None else True
    cut = protection.sample_boundary(start + fixture.geometry["audio_hold_frames"], fixture.sample_rate) if index else None
    if reset:
        origin_index = index
        origin_frame = fixture.geometry["overlap_frames"] - fixture.geometry["regenerate_frames"]
    elif previous:
        origin_index, origin_frame = previous["metric_origin_index"], previous["metric_origin_frame"]
    else:
        origin_index, origin_frame = 0, 0
    ltx.exact(take, {
        "index": index, "metric_origin_index": origin_index, "metric_origin_frame": origin_frame, "start_frame": start, "seed": 7545 + index,
        "video_hold_exact": hold, "audio_hold_exact": hold,
        "scene_reset_verified": reset, "join_cut_sample": cut,
        "parent_digest": previous["state_digest"] if previous else None,
        "h3_front_steps": [2, 3] if h3 and anchored else [],
    }, f"long-chain take {index}", model="H3" if h3 else "LTX-2.3")
    if (type(take.get("ltx_scene_strength")) not in (int, float)
            or take["ltx_scene_strength"] != (0.25 if not h3 and anchored else 0)):
        raise ValueError(f"Long-chain take {index} lacks the required native LTX scene strength")
    if (any(not ltx.digest(take.get(key))
            for key in ("state_digest", "scene_digest", "unheld_video_digest", "metric_origin_digest"))
            or not protection.bounded_number(take.get("elapsed_seconds")) or take["elapsed_seconds"] <= 0):
        raise ValueError(f"Long-chain take {index} lacks native provenance")
    if previous and (take["state_digest"] == previous["state_digest"]
                     or (take["scene_digest"] != previous["scene_digest"]) is not reset):
        raise ValueError(f"Long-chain take {index} contradicts verified state or reset lineage")
    if previous and (take["metric_origin_digest"] != previous["metric_origin_digest"]) is not reset:
        raise ValueError(f"Long-chain take {index} did not use its own decoded scene metric origin")
    metrics = take.get("metrics")
    protection.verify_metrics(metrics, frames, start, joined=index != 0, sample_rate=fixture.sample_rate)
    if metrics["audio"]["peak_abs"] < MIN_PEAK or metrics["audio"]["rms"] < MIN_RMS:
        raise ValueError(f"Long-chain take {index} lacks measurable sound")


def verify_decoded_baseline(baseline: dict | None, control: list[dict], backend: str, family: str) -> None:
    if family == "h3" and backend == "mlx":
        if baseline is not None:
            raise ValueError("The H3 MLX route has no decoded-only baseline")
        return
    h3 = family == "h3"
    first = control[1]
    ltx.exact(baseline, {
        "index": 1, "seed": first["seed"], "prompt": first["prompt"],
        "parent_digest": control[0]["state_digest"], "native_carry_used": False,
        "source_frame_start": first["start_frame"], "source_frame_count": 22 if h3 else 9,
        "decoded_video_frames": FIXTURES[family].geometry["frames"],
    }, "matched long-chain decoded baseline", model=family)
    if h3:
        start = first["start_frame"]
        source_samples = protection.sample_boundary(start + 22) - protection.sample_boundary(start)
        ltx.exact(baseline, {"composed_guide": True, "source_audio_sample_frames": source_samples},
                  "long-chain decoded baseline", model="H3")
        protection.verify_metrics(baseline.get("metrics"), FIXTURES[family].geometry["frames"], 0, joined=True)
    else:
        ltx.verify_decoded_guide(baseline)


def verify_ltx_mlx_take(take: dict, previous: dict | None, strengths: tuple[float, float]) -> None:
    """Require native observations for both stages, including actual keyframe absence."""
    name = take["id"]
    ltx.verify_native_stages(take, name, take["start_frame"], linked=previous is not None,
                             scene_strengths=strengths, require_scene_strength=True)
    for stage in take["stages"]:
        if not ltx.digest(stage.get("unheld_audio_sha256")):
            raise ValueError(f"LTX-2.3 {name} stage {stage['stage']} lacks unheld audio evidence")
    ltx.exact(take, {
        "parent_id": previous["id"] if previous else None,
        "reloaded_parent_sha256": take["parent_digest"], "state_sha256": take["state_digest"],
        "scene_sha256": take["scene_digest"], "scene_strength": strengths[0],
        "unheld_video_digest": take["stages"][1]["unheld_video_sha256"],
        "decoded_video_frames": 65, "audio_sample_rate": 48_000, "audio_channels": 2,
        "audio_sample_frames": 130_000,
    }, name)
    if not ltx.digest(take["metrics"]["audio"].get("pcm_sha256")):
        raise ValueError(f"LTX-2.3 {name} lacks its measured PCM digest")


def verify_scene_stage_replays(receipt: dict, prompts: list[str], fixture: Fixture) -> list[dict]:
    replays = receipt.get("scene_stage_replays")
    if not isinstance(replays, list) or len(replays) != len(SCENE_REPLAY_INDICES):
        raise ValueError("The MLX LTX-2.3 qualification requires exactly two both-stage diagnostic replays")
    protected = receipt["protected"]
    deltas = []
    for pair, (index, replay) in enumerate(zip(SCENE_REPLAY_INDICES, replays, strict=True)):
        candidate, predecessor = protected[index], protected[index - 1]
        verify_take(replay, predecessor, index, fixture, prompts[index], reset=False, anchored=True, h3=False)
        ltx.exact(replay, {
            "id": f"both-stages-{index:02}", "arm": "protected",
            "candidate_preview_row": pair * 2, "replay_preview_row": pair * 2 + 1,
            "metric_origin_digest": candidate["metric_origin_digest"],
        }, f"both-stage replay {index}")
        verify_ltx_mlx_take(replay, predecessor, (0.25, 0.25))
        if replay["stages"][0]["unheld_video_sha256"] != candidate["stages"][0]["unheld_video_sha256"]:
            raise ValueError(f"Both-stage replay {index} did not reproduce candidate stage 1 video")
        if replay["stages"][0]["unheld_audio_sha256"] != candidate["stages"][0]["unheld_audio_sha256"]:
            raise ValueError(f"Both-stage replay {index} did not reproduce candidate stage 1 audio")
        if (replay["unheld_video_digest"] == candidate["unheld_video_digest"]
                or replay["state_digest"] == candidate["state_digest"]):
            raise ValueError(f"Both-stage replay {index} did not produce distinct stage 2 video and state")
        deltas.append({"index": index, "candidate_minus_both_stages": protection.delta(replay["metrics"], candidate["metrics"])})
    return deltas


def verify_receipt(receipt: dict, backend: str, family: str) -> dict:
    fixture = FIXTURES[family]
    h3 = family == "h3"
    take_count = TAKE_COUNTS[backend]
    reset_index = RESET_INDICES[backend]
    ltx.exact(receipt, {
        "schema_version": 1, "family": family, "backend": ltx.DEVICE[backend],
        "sample_rate": fixture.sample_rate, **fixture.geometry,
    }, "native long-chain geometry", model=family)
    control, protected = receipt.get("control"), receipt.get("protected")
    if (not isinstance(control, list) or not isinstance(protected, list) or len(control) != take_count
            or len(protected) != take_count or control[0] != protected[0]):
        raise ValueError("Native long-chain proof requires two complete arms from the same parent")
    prompts = frozen_prompts(backend, family)
    mlx_ltx = backend == "mlx" and family == "ltx_2_3"
    deltas = []
    for index, (left, right, prompt) in enumerate(zip(control, protected, prompts, strict=True)):
        reset = index == reset_index
        verify_take(left, control[index - 1] if index else None, index, fixture, prompt,
                    reset=reset, anchored=False, h3=h3)
        verify_take(right, protected[index - 1] if index else None, index, fixture, prompt,
                    reset=reset, anchored=index != 0 and not reset, h3=h3)
        if mlx_ltx:
            for name, take, arm in (("control", left, control), ("protected", right, protected)):
                ltx.exact(take, {"id": f"{name}-{index:02}" if index else "parent",
                                 "arm": name if index else "parent"}, f"{name} take {index}")
                strength = 0.25 if name == "protected" and index and not reset else 0.0
                verify_ltx_mlx_take(take, arm[index - 1] if index else None, (strength, 0.0))
        if index and (left["state_digest"] == right["state_digest"]
                      or not reset and left["unheld_video_digest"] == right["unheld_video_digest"]):
            raise ValueError(f"Long-chain take {index} has indistinguishable native arms")
        deltas.append(protection.delta(left["metrics"], right["metrics"]))

    verify_decoded_baseline(receipt.get("decoded_guide"), control, backend, family)
    last = control[-1]
    end_frame = last["start_frame"] + fixture.geometry["frames"]
    summary = {
        "takes": take_count, "end_frame": end_frame,
        "sample_frames_at_end": protection.sample_boundary(end_frame, fixture.sample_rate),
        "reset_take_indices": [reset_index], "per_take_deltas": deltas,
    }
    if mlx_ltx:
        summary["scene_stage_replay_deltas"] = verify_scene_stage_replays(receipt, prompts, fixture)
    elif "scene_stage_replays" in receipt:
        raise ValueError("Both-stage diagnostic replays are specific to the MLX LTX-2.3 qualification")
    if h3 and backend == "mlx":
        ablation = receipt.get("full_ablation")
        verify_take(ablation, control[0], 1, fixture, prompts[1], reset=False, anchored=True, h3=True)
        protection.verify_settings(ablation.get("settings"), "protected")
        protection.verify_observed_protection(ablation, "protected")
        if any(ablation["unheld_video_digest"] == take["unheld_video_digest"]
               or ablation["state_digest"] == take["state_digest"] for take in (control[1], protected[1])):
            raise ValueError("H3 full ablation needs matching inputs and a distinct native output")
        summary["full_ablation_delta"] = protection.delta(control[1]["metrics"], ablation["metrics"])
    elif receipt.get("full_ablation") is not None:
        raise ValueError("This long-chain route has no full ablation render")
    return summary


def verify_join_audio(path: Path, receipt: dict, name: str, rate: int) -> list[dict]:
    takes = receipt[name]
    samples_per_join = rate // 2
    joined = receipt.get("join_audio")
    audio = joined.get(name) if isinstance(joined, dict) else None
    ltx.exact(audio, {"sample_rate": rate, "channels": 2, "samples_per_channel": len(takes) * samples_per_join},
              "join preview audio", model=receipt["family"])
    digests = tuple(take["metrics"]["audio"].get("join_pcm_sha256") for take in takes)
    if not ltx.digest(audio.get("pcm_sha256")) or not all(ltx.digest(digest) for digest in digests):
        raise ValueError(f"Long-chain {name} join WAV lacks its native segment and full PCM digests")
    spans = verify_float_stereo_wav(path, audio, sample_rate=rate, span_digests=digests,
                                    span_ends=tuple(samples_per_join * i for i in range(1, len(takes) + 1)),
                                    min_rms=MIN_RMS)
    return [dict(span, take=take["index"], timeline_cut_sample=take["join_cut_sample"])
            for span, take in zip(spans, takes, strict=True)]


def verify_scene_replay_preview(directory: Path, main_pixels: bytes) -> None:
    diagnostic = ltx.verify_preview(directory / SCENE_REPLAY_PREVIEW, 4 * 112)
    stride = 768 * 3
    row_bytes = stride * 112
    for pair, index in enumerate(SCENE_REPLAY_INDICES):
        candidate = (index * 2) * row_bytes
        diagnostic_start = pair * 2 * row_bytes
        if diagnostic[diagnostic_start:diagnostic_start + row_bytes] != main_pixels[candidate:candidate + row_bytes]:
            raise ValueError(f"Diagnostic candidate preview at link {index} differs from the protected chain")
        # Both direct comparisons must show the identical last retained predecessor frame.
        for y in range(112):
            start = diagnostic_start + y * stride
            replay_start = start + row_bytes
            if diagnostic[start:start + 192 * 3] != diagnostic[replay_start:replay_start + 192 * 3]:
                raise ValueError(f"Diagnostic replay preview at link {index} has a different predecessor frame")


def verify_artifacts(directory: Path, backend: str, family: str) -> dict:
    receipt_path, sheet, control, protected, control_joins, protected_joins = (
        directory / name for name in COMMON_OUTPUTS
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    summary = verify_receipt(receipt, backend, family)
    rows = 2 * summary["takes"] - 1 + int("full_ablation_delta" in summary)
    sheet_pixels = ltx.verify_preview(sheet, rows * 112)
    if family == "h3":
        protection.verify_q8_projection(directory, include_reference=backend == "mlx")
        if backend == "candle-cuda":
            ltx.verify_preview(directory / "h3_decoded_guide.png", 112)
    else:
        ltx.verify_preview(directory / "ltx23_decoded_guide.png", 112)
        if backend == "mlx":
            verify_scene_replay_preview(directory, sheet_pixels)
    rate = FIXTURES[family].sample_rate
    for name, path in (("control", control), ("protected", protected)):
        audio = receipt[name][-1]["metrics"]["audio"]
        if not ltx.digest(audio.get("pcm_sha256")):
            raise ValueError(f"Long-chain {name} WAV lacks its native PCM digest")
        verify_float_stereo_wav(path, audio, sample_rate=rate,
                                span_ends=(audio["samples_per_channel"],), min_rms=MIN_RMS)
    summary["join_audio_spans"] = {
        name: verify_join_audio(path, receipt, name, rate)
        for name, path in (("control", control_joins), ("protected", protected_joins))
    }
    return summary
