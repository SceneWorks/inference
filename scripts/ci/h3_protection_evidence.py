"""Validate native H3 protection comparisons and summarize matched continuation chains."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import zlib


TAKES = ("parent", "control", "anchor", "noise", "protected", "repeat")
COMPARISON = ("control_repeat", "gentle", "gentle_repeat")
RECEIPT_ORDER = (*TAKES, "reset", *COMPARISON)
PREDECESSORS = {"repeat": "protected", "reset": "repeat", "control_repeat": "control", "gentle_repeat": "gentle"}
WINDOW_INDEX = {"parent": 0, "repeat": 2, "reset": 3, "control_repeat": 2, "gentle_repeat": 2}
CONTACT_SHEET_SIZE = (768, 112 * len(RECEIPT_ORDER))
BLOCKS = [31, 32, 33, *range(36, 45), 47]
SETTINGS = {
    name: {
        "front_start_step": 2 if name in ("anchor", "noise", "protected", "repeat", "gentle", "gentle_repeat") else None,
        "trailing_start_step": 0 if name in ("anchor", "noise", "protected", "repeat") else None,
        "context_noise": 0.15 if name in ("noise", "protected", "repeat") else 0.0,
        "attention_balance": 10.0 if name in ("protected", "repeat") else None,
        "attention_blocks": BLOCKS if name in ("protected", "repeat") else [],
    }
    for name in RECEIPT_ORDER
}
GEOMETRY = {"width": 384, "height": 224, "frames": 124, "fps": 24, "steps": 4,
            "overlap_frames": 39, "regenerate_frames": 17}
SEEDS = (7532, 7533, 7533, 7533, 7533, 7534, 7535, 7534, 7533, 7534)
FEATURES = (
    "mean_luma", "mean_chroma", "mean_spatial_luma_delta",
    "mean_origin_histogram_distance", "final_origin_histogram_distance",
    "mean_adjacent_luma_delta", "seam_luma_delta",
)
SHA256 = re.compile(r"[a-f0-9]{64}")


def bounded_number(value, upper: float | None = None) -> bool:
    return (type(value) in (int, float) and math.isfinite(value) and value >= 0
            and (upper is None or value <= upper))


def sample_boundary(frame: int) -> int:
    return (frame * 32_000 + 12) // 24


def verify_metrics(metrics: dict, frames: int, start: int, *, joined: bool) -> None:
    if not isinstance(metrics, dict) or metrics.get("frame_count") != frames:
        raise ValueError("H3 protection metrics do not cover all native video frames")
    for key in FEATURES:
        value = metrics.get(key)
        if key == "seam_luma_delta" and not joined:
            if value is not None:
                raise ValueError("H3 origin take has no previous seam")
        elif not bounded_number(value, 1.0 + 1e-12):
            raise ValueError(f"H3 protection metric {key} is missing or out of range")
    moving = metrics.get("moving_pairs")
    if (type(moving) is not int or not 0 < moving < frames
            or metrics["mean_adjacent_luma_delta"] <= 0.0):
        raise ValueError("H3 protection take lacks observed frame-to-frame motion")
    audio = metrics.get("audio")
    count = sample_boundary(start + frames) - sample_boundary(start)
    if (not isinstance(audio, dict) or audio.get("sample_rate") != 32_000
            or audio.get("channels") != 2 or audio.get("samples_per_channel") != count
            or not bounded_number(audio.get("peak_abs")) or not bounded_number(audio.get("rms"))
            or not 0 < audio["rms"] <= audio["peak_abs"] + 1e-12):
        raise ValueError("H3 protection metrics lack finite nonzero stereo audio on the absolute frame clock")


def verify_settings(value, name: str) -> None:
    if not isinstance(value, dict) or value.keys() != SETTINGS[name].keys():
        raise ValueError(f"H3 protection take {name} lacks the declared controls")
    expected = SETTINGS[name]
    for key, fixed in expected.items():
        if key == "context_noise":
            # Rust stores the control as f32 and may publish the exact converted double value.
            same = bounded_number(value[key]) and abs(value[key] - fixed) <= 1e-8
        else:
            same = value[key] == fixed and (type(fixed) is not int or type(value[key]) is int)
        if not same:
            raise ValueError(f"H3 protection take {name} has unexpected {key}")


def verify_observed_protection(take: dict, name: str) -> None:
    observed = take.get("observed_protection")
    if name in ("parent", "control", "control_repeat"):
        if "observed_protection" not in take or observed is not None:
            raise ValueError(f"H3 protection take {name} must execute the ordinary sampling path")
        return
    controls = SETTINGS[name]
    steps = GEOMETRY["steps"]
    front = list(range(controls["front_start_step"], steps)) if controls["front_start_step"] is not None else []
    trailing = list(range(controls["trailing_start_step"], steps)) if controls["trailing_start_step"] is not None else []
    noise = list(range(steps)) if controls["context_noise"] else []
    blocks = controls["attention_blocks"]
    expected = {
        "front_evaluations": len(front), "trailing_evaluations": len(trailing),
        "noised_evaluations": len(noise), "balanced_blocks": len(blocks) * steps,
        "front_steps": front, "trailing_steps": trailing, "noised_steps": noise,
        "balanced_layers_by_step": [blocks] * steps,
    }
    if (not isinstance(observed, dict)
            or any(json.dumps(observed.get(key)) != json.dumps(value) for key, value in expected.items())):
        raise ValueError(f"H3 protection take {name} did not report the planned native activation counts")


def delta(a: dict, b: dict) -> dict:
    """Changes in native media proxies, without turning them into a perceptual score."""
    changes = {key: b[key] - a[key] for key in FEATURES if a[key] is not None and b[key] is not None}
    changes["audio"] = {key: b["audio"][key] - a["audio"][key] for key in ("peak_abs", "rms")}
    return changes


def verify_receipt(value: dict, backend: str) -> dict:
    """The matched short study must exercise every requested take, exact settings and lineage."""
    if (not isinstance(value, dict) or value.get("schema_version") != 1
            or backend not in ("mlx", "candle-cuda") or value.get("backend") != backend
            or any(value.get(key) != expected for key, expected in GEOMETRY.items())):
        raise ValueError("H3 protection receipt differs from the fixed native geometry/backend")
    takes = value.get("takes")
    if not isinstance(takes, list) or len(takes) != len(TAKES):
        raise ValueError("H3 protection proof needs all six matched takes")
    comparison = value.get("comparison")
    if not isinstance(comparison, list) or len(comparison) != len(COMPARISON):
        raise ValueError("H3 protection proof needs all three matched front-only comparison takes")
    by_name = {}
    advance = GEOMETRY["frames"] - GEOMETRY["overlap_frames"]
    for take, name, seed in zip([*takes, value.get("reset"), *comparison], RECEIPT_ORDER, SEEDS, strict=True):
        if (not isinstance(take, dict) or take.get("name") != name or take.get("seed") != seed
                or not isinstance(take.get("prompt"), str) or not take["prompt"].strip()
                or not isinstance(take.get("state_digest"), str) or not SHA256.fullmatch(take["state_digest"])
                or not bounded_number(take.get("elapsed_seconds")) or take["elapsed_seconds"] <= 0):
            raise ValueError(f"H3 protection take {name} lacks exact matched-run provenance")
        verify_settings(take.get("settings"), name)
        verify_observed_protection(take, name)
        predecessor = PREDECESSORS.get(name, "parent")
        parent = None if name == "parent" else by_name[predecessor]["state_digest"]
        if "parent_digest" not in take or take["parent_digest"] != parent:
            raise ValueError(f"H3 protection take {name} is not linked to its declared native carry")
        start = WINDOW_INDEX.get(name, 1) * advance
        if type(take.get("start_frame")) is not int or take["start_frame"] != start:
            raise ValueError(f"H3 protection take {name} starts at the wrong absolute frame")
        verify_metrics(take.get("metrics"), GEOMETRY["frames"], start, joined=(name != "parent"))
        by_name[name] = take
    prompt = by_name["control"]["prompt"]
    if any(by_name[name]["prompt"] != prompt for name in ("anchor", "noise", "protected")):
        raise ValueError("H3 protection first-link comparisons must share the same prompt")
    if by_name["repeat"]["prompt"] == prompt:
        raise ValueError("H3 protection repeat must exercise a prompt change")
    reset = by_name["reset"]
    if (reset.get("scene_reset_verified") is not True or reset["prompt"] in (prompt, by_name["repeat"]["prompt"])
            or reset["state_digest"] == reset["parent_digest"]):
        raise ValueError("H3 protection proof is missing an observed new scene after reset")
    for baseline, treatment in (("control", "gentle"), ("control_repeat", "gentle_repeat")):
        unprotected, gentle = by_name[baseline], by_name[treatment]
        if unprotected["prompt"] != gentle["prompt"]:
            raise ValueError(f"H3 protection {treatment} must match its unprotected prompt")
        if (unprotected["state_digest"] == gentle["state_digest"]
                or all(unprotected["metrics"][key] == gentle["metrics"][key] for key in FEATURES)):
            raise ValueError(f"H3 protection {treatment} has no distinct observed video change")
    if by_name["control_repeat"]["prompt"] != by_name["repeat"]["prompt"]:
        raise ValueError("H3 protection unprotected repeat must use the original repeat prompt")
    comparisons = (("anchor", "control", "anchor"), ("noise", "anchor", "noise"),
                   ("attention", "noise", "protected"), ("matched_full", "control", "protected"),
                   ("matched_full_repeat", "control_repeat", "repeat"),
                   ("gentle", "control", "gentle"), ("gentle_repeat", "control_repeat", "gentle_repeat"))
    return {key: delta(by_name[before]["metrics"], by_name[after]["metrics"])
            for key, before, after in comparisons}




def paeth(left: int, up: int, corner: int) -> int:
    estimate = left + up - corner
    return min((left, up, corner), key=lambda neighbor: abs(estimate - neighbor))


def decode_contact_sheet(data: bytes, size: tuple[int, int] = CONTACT_SHEET_SIZE) -> bytes:
    """Decode the bounded noninterlaced RGB8 PNG produced by the native helper."""
    width, height = size
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("H3 protection contact sheet is missing its PNG signature")
    offset, compressed = 8, bytearray()
    while offset + 12 <= len(data):
        size, kind = struct.unpack_from(">I4s", data, offset)
        end = offset + 12 + size
        if end > len(data):
            raise ValueError("H3 protection contact sheet contains a truncated PNG chunk")
        payload = data[offset + 8:end - 4]
        if zlib.crc32(kind + payload) != struct.unpack_from(">I", data, end - 4)[0]:
            raise ValueError("H3 protection contact sheet PNG CRC mismatch")
        if offset == 8 and (kind != b"IHDR" or payload != struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)):
            raise ValueError("H3 proof contact sheet has the wrong RGB geometry")
        if kind == b"IDAT":
            compressed.extend(payload)
        elif kind not in (b"IHDR", b"IEND") and not (kind[0] & 32):
            raise ValueError("H3 protection contact sheet has an unsupported critical PNG chunk")
        if kind == b"IEND":
            if size != 0 or end != len(data):
                raise ValueError("H3 protection contact sheet has an invalid PNG terminator")
            break
        offset = end
    else:
        raise ValueError("H3 protection contact sheet lacks a complete PNG terminator")

    stride = width * 3
    expected_size = height * (stride + 1)
    inflater = zlib.decompressobj()
    try:
        raw = inflater.decompress(compressed, expected_size + 1)
    except zlib.error as error:
        raise ValueError("H3 protection contact sheet PNG data cannot be decompressed") from error
    if len(raw) != expected_size or not inflater.eof or inflater.unused_data:
        raise ValueError("H3 protection contact sheet PNG data has the wrong decoded length")
    pixels = bytearray()
    up = bytearray(stride)
    for offset in range(0, len(raw), stride + 1):
        mode = raw[offset]
        row = bytearray(raw[offset + 1:offset + stride + 1])
        if mode > 4:
            raise ValueError("H3 protection contact sheet uses an invalid PNG row filter")
        for i in range(stride) if mode else ():
            left = row[i - 3] if i >= 3 else 0
            corner = up[i - 3] if i >= 3 else 0
            match mode:
                case 1:
                    prediction = left
                case 2:
                    prediction = up[i]
                case 3:
                    prediction = (left + up[i]) // 2
                case 4:
                    prediction = paeth(left, up[i], corner)
            row[i] = (row[i] + prediction) & 255
        pixels.extend(row)
        up = row
    return bytes(pixels)


def verify_wav(path: Path, audio: dict, *, span_ends: tuple[int, ...] | None = None) -> list[dict]:
    frames = audio["samples_per_channel"]
    data_bytes = frames * 8
    # Accept the exact IEEE f32 stereo layout written by the shared native helper.
    expected = struct.pack("<4sI8sIHHIIHHH4sII4sI", b"RIFF", 50 + data_bytes, b"WAVEfmt ",
                           18, 3, 2, 32_000, 256_000, 8, 32, 0, b"fact", 4, frames, b"data", data_bytes)
    ends = span_ends if span_ends is not None else (frames,)
    if (not ends or ends[-1] != frames
            or any(start >= end for start, end in zip((0, *ends[:-1]), ends, strict=True))):
        raise ValueError("H3 proof WAV spans do not partition the exact sample timeline")
    peak, energy = 0.0, 0.0
    digest = hashlib.sha256()
    spans = []
    with path.open("rb") as wave:
        if wave.read(len(expected)) != expected:
            raise ValueError(f"H3 protection {path.name} differs from the exact native sample receipt")
        for start, end in zip((0, *ends[:-1]), ends, strict=True):
            remaining = (end - start) * 8
            span_peak = left_energy = right_energy = 0.0
            while remaining:
                length = min(remaining, 64 * 1024)
                data = wave.read(length)
                if len(data) != length:
                    raise ValueError(f"H3 protection {path.name} differs from the exact native sample receipt")
                remaining -= length
                digest.update(data)
                for left, right in struct.iter_unpack("<ff", data):
                    if not math.isfinite(left) or not math.isfinite(right):
                        raise ValueError(f"H3 protection {path.name} contains nonfinite samples")
                    span_peak = max(span_peak, abs(left), abs(right))
                    left_sq, right_sq = left * left, right * right
                    left_energy += left_sq
                    right_energy += right_sq
                    energy += left_sq
                    energy += right_sq
            if span_ends is not None and (left_energy <= 0.0 or right_energy <= 0.0):
                raise ValueError(f"H3 proof {path.name} has a silent channel in sample span {start}..{end}")
            peak = max(peak, span_peak)
            spans.append({"sample_start": start, "sample_end": end, "peak_abs": span_peak,
                          "rms_per_channel": [math.sqrt(channel / (end - start))
                                              for channel in (left_energy, right_energy)]})
        if wave.read(1):
            raise ValueError(f"H3 protection {path.name} differs from the exact native sample receipt")
    if "pcm_sha256" in audio and digest.hexdigest() != audio["pcm_sha256"]:
        raise ValueError(f"H3 proof {path.name} differs from the native PCM digest")
    rms = math.sqrt(energy / (frames * 2))
    if (peak <= 0 or rms <= 0 or peak != audio["peak_abs"]
            or not math.isclose(rms, audio["rms"], rel_tol=1e-9, abs_tol=1e-12)):
        raise ValueError(f"H3 protection {path.name} differs from reported PCM peak/RMS")
    return spans



def verify_q8_projection(directory: Path, *, include_reference: bool) -> None:
    projection_path = (Path(__file__).resolve().parents[2] /
                       "crates/contracts/gen-core-h3/src/h3_q8_proof_inventory.json")
    source = json.loads(projection_path.read_text(encoding="utf-8"))
    if not include_reference:
        source["components"].pop("transformer_ref")
    actual = json.loads((directory / "h3-q8-source.json").read_text(encoding="utf-8"))
    if actual != source:
        raise ValueError("H3 proof source evidence does not match the exact Q8 projection")


def verify_artifacts(directory: Path, backend: str) -> dict:
    """Recheck the published measurements, source projection and native preview formats."""
    receipt = json.loads((directory / "protection_receipt.json").read_text(encoding="utf-8"))
    comparisons = verify_receipt(receipt, backend)
    verify_q8_projection(directory, include_reference=backend == "mlx")
    decode_contact_sheet((directory / "protection_contact_sheet.png").read_bytes())

    for index, name in ((1, "control"), (4, "protected")):
        path = directory / f"{name}.wav"
        verify_wav(path, receipt["takes"][index]["metrics"]["audio"])

    return comparisons


def last_matched_frame(takes: list[dict]) -> int:
    """Validate absolute timing and lineage in a single exported integration chain."""
    for i, take in enumerate(takes):
        previous = takes[i - 1] if i else None
        start, frames, overlap = (take.get(key) for key in ("start_frame", "frames", "overlap_frames"))
        if (type(start) is not int or start < 0 or type(frames) is not int or frames < 2
                or type(overlap) is not int or not 0 <= overlap < frames
                or (previous is None and (start, overlap) != (0, 0))
                or (previous is not None and (overlap >= previous["frames"]
                    or start != previous["start_frame"] + previous["frames"] - overlap))
                or not isinstance(take.get("state_digest"), str) or not SHA256.fullmatch(take["state_digest"])
                or take.get("parent_digest") != (previous["state_digest"] if previous else None)):
            raise ValueError(f"H3 integration chain is discontinuous at take {i}")
        verify_metrics(take.get("metrics"), frames, start, joined=(i != 0))
    return takes[-1]["start_frame"] + takes[-1]["frames"]


def summarize_chains(control: list[dict], protected: list[dict]) -> dict:
    """Compare 20–30 completed integration takes using the same native media measurements."""
    if not 20 <= len(control) <= 30 or len(control) != len(protected):
        raise ValueError("H3 integration comparison requires matching chains of 20–30 takes")
    final_frame = last_matched_frame(control)
    if last_matched_frame(protected) != final_frame or control[0] != protected[0]:
        raise ValueError("H3 integration chains must share the exact starting take and duration")
    metadata_keys = ("start_frame", "frames", "overlap_frames", "seed", "prompt")
    steps, reset_indices = [], []
    for index, (left, right) in enumerate(zip(control, protected, strict=True)):
        if (any(key not in left or key not in right or left[key] != right[key] for key in metadata_keys)
                or type(left["seed"]) is not int or not isinstance(left["prompt"], str) or not left["prompt"].strip()):
            raise ValueError(f"H3 integration comparison differs in matched inputs at take {index}")
        reset = left.get("scene_reset_verified")
        if type(reset) is not bool or right.get("scene_reset_verified") is not reset or (index == 0 and reset):
            raise ValueError(f"H3 integration comparison lacks matched observed reset events at take {index}")
        if index and left["state_digest"] == right["state_digest"]:
            raise ValueError(f"H3 integration treatment paths alias the same state at take {index}")
        if reset:
            reset_indices.append(index)
        control_mode = "parent" if not index else "reset" if reset else "control"
        protected_mode = "parent" if not index else "reset" if reset else "protected"
        for take, mode in ((left, control_mode), (right, protected_mode)):
            verify_settings(take.get("settings"), mode)
            verify_observed_protection(take, mode)
        steps.append(delta(left["metrics"], right["metrics"]))
    if not reset_indices:
        raise ValueError("H3 integration comparison contains no observed deliberate reset")
    return {"takes": len(control), "end_frame": final_frame,
            "sample_frames_at_end": sample_boundary(final_frame),
            "reset_take_indices": reset_indices, "per_take_deltas": steps}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("protected", type=Path)
    args = parser.parse_args()
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in (args.control, args.protected)]
    print(json.dumps(summarize_chains(*inputs), indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
