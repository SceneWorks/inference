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


def verify_native_history(take: dict, previous: dict | None, *, active: bool, reset: bool, name: str) -> None:
    start = take["start_frame"]
    ltx.verify_native_stages(take, name, start, linked=previous is not None, strength=0.0)
    stage1, stage2 = take["stages"]
    ltx.exact(stage1, {"sampler_route": "ltx_denoise_av_tokens" if active else "ltx_denoise_av"}, name)
    ltx.exact(stage2, {"sampler_route": "ltx_denoise_av"}, name)
    ltx.exact(take, {
        "parent_id": previous["id"] if previous else None,
        "reloaded_parent_sha256": take["parent_digest"], "state_sha256": take["state_digest"],
        "scene_sha256": take["scene_digest"], "scene_strength": 0.0,
        "unheld_video_digest": stage2["unheld_video_sha256"],
        "decoded_video_frames": 65, "audio_sample_rate": 48_000, "audio_channels": 2,
        "audio_sample_frames": 130_000,
    }, name)
    scene = take.get("stage1_scene_sha256")
    if not ltx.digest(scene) or (previous and (scene != previous["stage1_scene_sha256"]) is not reset):
        raise ValueError(f"{name} lacks its verified native stage-one scene lineage")
    if not active:
        if "native_history" in take:
            raise ValueError(f"{name} must not apply native history outside protected non-reset takes")
        return
    history = take.get("native_history")
    if not isinstance(history, dict):
        raise ValueError(f"{name} lacks stage-one native history evidence")
    admission = history.get("admission")
    audio = stage1["audio_shape"][0]
    plain, added = 216 + audio + 1024, 24
    extra = ((plain + added)**2 - plain**2) * 32 * 8 + added * 4096 * 64 + (216 + added) * (128 * 8 + 7) * 4
    ltx.exact(admission, {
        "target_tokens": 216, "appended_tokens": added, "audio_tokens": audio,
        "prompt_token_bound": 1024, "heads": 32, "features": 4096,
        "extra_workspace_bytes": extra,
    }, f"{name} native history admission")
    carry, total, available = (admission.get(k) for k in ("carry_bytes", "total_extra_bytes", "available_bytes"))
    if (type(carry) is not int or carry <= 0 or type(total) is not int or total != carry + extra
            or type(available) is not int or available < total):
        raise ValueError(f"{name} lacks a live admission bound for native history and carry")
    ltx.exact(history.get("input"), {
        "stage": 1, "strength": 1.0, "target_tokens": 216, "appended_tokens": added,
        "held_target_tokens": 72, "target_prefix_exact": True, "history_mask_zero": True,
        "history_interval_frames": [start - 15, start - 7], "first_held_interval_frames": [start - 7, start + 1],
        "spatial_positions_exact": True, "native_scene_sha256": previous["stage1_scene_sha256"],
    }, f"{name} native history input")
    ltx.exact(history.get("output"), {
        "stage": 1, "solver_tokens": 240, "generated_tokens": 216,
        "generated_shape": [1, 128, 9, 4, 6], "target_grid_exact": True,
        "final_history_sha256": scene,
    }, f"{name} native history output")


def verify_receipt(receipt: dict, backend: str, family: str) -> dict:
    fixture = FIXTURES[family]
    h3 = family == "h3"
    mlx_history = family == "ltx_2_3" and backend == "mlx"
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
    deltas = []
    for index, (left, right, prompt) in enumerate(zip(control, protected, prompts, strict=True)):
        reset = index == reset_index
        verify_take(left, control[index - 1] if index else None, index, fixture, prompt,
                    reset=reset, anchored=False, h3=h3)
        verify_take(right, protected[index - 1] if index else None, index, fixture, prompt,
                    reset=reset, anchored=index != 0 and not reset and not mlx_history, h3=h3)
        if mlx_history:
            for name, take, arm in (("control", left, control), ("protected", right, protected)):
                ltx.exact(take, {"id": f"{name}-{index:02}" if index else "parent",
                                 "arm": name if index else "parent"}, f"{name} take {index}")
                verify_native_history(take, arm[index - 1] if index else None,
                                      active=name == "protected" and index != 0 and not reset,
                                      reset=reset, name=f"{name} take {index}")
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


def verify_artifacts(directory: Path, backend: str, family: str) -> dict:
    receipt_path, sheet, control, protected, control_joins, protected_joins = (
        directory / name for name in COMMON_OUTPUTS
    )
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    summary = verify_receipt(receipt, backend, family)
    rows = 2 * summary["takes"] - 1 + int("full_ablation_delta" in summary)
    ltx.verify_preview(sheet, rows * 112)
    if family == "h3":
        protection.verify_q8_projection(directory, include_reference=backend == "mlx")
        if backend == "candle-cuda":
            ltx.verify_preview(directory / "h3_decoded_guide.png", 112)
    else:
        ltx.verify_preview(directory / "ltx23_decoded_guide.png", 112)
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
