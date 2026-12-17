"""Validate dedicated native LTX-2.3 carry evidence and pinned inputs."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import struct

from scripts.ci.proof_png import decode_rgb_png

BINDINGS = {
    "mlx": "mlx-gen-ltx/integration/ltx23_carry_real::ltx23_native_carry_real",
    "candle-cuda": "candle-gen-ltx/integration/ltx23_carry_real::ltx23_native_carry_real",
}
DEVICE = {"mlx": "mlx-metal", "candle-cuda": "candle-cuda"}
WINDOWS_CUDA_UUID = "GPU-b1a31911-c7b4-2901-3d8b-9a62e228bfc0"
MODEL = "LTX_CARRY_MODEL_DIR"
GEMMA = "LTX_CARRY_GEMMA_DIR"
ADAPTER = "LTX_CARRY_IC_LORA"
MODEL_WEIGHTS = {
    "transformer.safetensors", "connector.safetensors", "audio_vae.safetensors",
    "vocoder.safetensors", "vae_decoder.safetensors", "vae_encoder.safetensors", "upsampler.safetensors",
}
GEMMA_WEIGHTS = {f"model-{n:05d}-of-00005.safetensors" for n in range(1, 6)}
REQUIRED_FILES = {
    MODEL: MODEL_WEIGHTS | {"embedded_config.json", "quantize_config.json", "split_model.json", "config.json"},
    GEMMA: GEMMA_WEIGHTS | {"tokenizer.json", "config.json", "model.safetensors.index.json"},
}
ADAPTER_SHA256 = "a1b888a87f661d27f08b394ae559e8e1050be33900bcc36a5cdf659e48f88d18"
TAKES = (
    ("parent", None, 7536, 0, 0),
    ("control", "parent", 7537, 40, 0),
    ("protected", "parent", 7537, 40, 0.25),
    ("control_repeat", "control", 7538, 80, 0),
    ("protected_repeat", "protected", 7538, 80, 0.25),
    ("reset", "protected", 7539, 80, 0),
)
SAMPLE_RATE = 48_000
TAKE_SAMPLES = 130_000
CHAIN_SAMPLES = 290_000
FIRST_AUDIO_JOIN_SAMPLES = 104_000
METRICS = ("mean_origin_histogram_distance", "mean_adjacent_luma_delta")
ARTIFACTS = ("ltx23_carry_receipt.json", "ltx23_carry_contact_sheet.png", "control.wav", "protected.wav")


def check_route(value: dict, backend: str) -> None:
    if value["selection"] != BINDINGS.get(backend):
        return
    if backend == "mlx" and value.get("runner") != "nax-cv-validation":
        raise ValueError("LTX-2.3 carry requires the provisioned nax-cv-validation route")
    if backend == "candle-cuda" and value["policy"].get("cudaDeviceUuid") != WINDOWS_CUDA_UUID:
        raise ValueError("LTX-2.3 carry requires its registered physical CUDA GPU 0")


def digest(value: object) -> bool:
    return isinstance(value, str) and value != "0" * 64 and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def exact(value: object, fields: dict, label: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"LTX-2.3 {label} is not a receipt object")
    for key, expected in fields.items():
        actual = value.get(key)
        if key not in value or actual != expected or (
            isinstance(expected, (int, bool)) and type(actual) is not type(expected)
        ):
            raise ValueError(f"LTX-2.3 {label} has an invalid {key}")


def audio_boundary(frame: int) -> int:
    # Exact rational round-to-even for the 25 Hz codec clock at 24 fps.
    lower, rest = divmod(25 * frame, 24)
    return lower + int(rest > 12 or (rest == 12 and lower % 2 == 1))


def verify_receipt(receipt: dict, backend: str) -> dict:
    exact(receipt, {
        "schema_version": 1, "family": "ltx_2_3", "backend": DEVICE[backend], "width": 384,
        "height": 256, "frames": 65, "fps": 24, "overlap_frames": 25,
        "regenerate_frames": 8, "audio_hold_frames": 12,
    }, "receipt")
    takes = receipt.get("takes")
    if not isinstance(takes, list) or len(takes) != len(TAKES):
        raise ValueError("LTX-2.3 proof requires six native takes")
    by_id = {}
    for take, (name, parent, seed, start, strength) in zip(takes, TAKES, strict=True):
        source = by_id.get(parent)
        exact(take, {
            "id": name, "parent_id": parent, "seed": seed, "start_frame": start,
            "reloaded_parent_sha256": source["state_sha256"] if source else None,
            "decoded_video_frames": 65, "audio_sample_rate": SAMPLE_RATE, "audio_channels": 2,
            "audio_sample_frames": TAKE_SAMPLES,
        }, name)
        actual_strength = take.get("scene_strength")
        if type(actual_strength) not in (float, int) or actual_strength != strength:
            raise ValueError(f"LTX-2.3 {name} does not use the specified scene strength")
        for key in ("state_sha256", "scene_sha256"):
            if not digest(take.get(key)):
                raise ValueError(f"LTX-2.3 {name} is missing its {key}")
        if take["state_sha256"] in {row["state_sha256"] for row in by_id.values()}:
            raise ValueError(f"LTX-2.3 {name} aliases another take's captured state")
        if source is not None and (take["scene_sha256"] == source["scene_sha256"]) == (name == "reset"):
            raise ValueError(f"LTX-2.3 {name} has the wrong scene lineage")
        if not isinstance(take.get("prompt"), str) or not take["prompt"].strip():
            raise ValueError(f"LTX-2.3 {name} is missing its prompt")
        adjustment = take.get("pcm_adjustment_samples")
        if type(adjustment) is not int or abs(adjustment) > 7 * SAMPLE_RATE // 100 + 1:
            raise ValueError(f"LTX-2.3 {name} exceeds causal codec endpoint rounding")
        for key in METRICS:
            value = take.get(key)
            if type(value) not in (int, float) or not 0 <= value <= 255:
                raise ValueError(f"LTX-2.3 {name} has invalid {key}")
        if take["mean_adjacent_luma_delta"] <= 0:
            raise ValueError(f"LTX-2.3 {name} has no measured motion")
        stages = take.get("stages")
        if not isinstance(stages, list) or len(stages) != 2:
            raise ValueError(f"LTX-2.3 {name} must prove both native stages")
        audio_start = audio_boundary(start)
        audio_rows = audio_boundary(start + 65) - audio_start
        audio_hold = audio_boundary(start + 12) - audio_start if parent else 0
        for stage, number, steps, height, width in zip(stages, (1, 2), (8, 3), (4, 8), (6, 12), strict=True):
            exact(stage, {
                "stage": number, "steps": steps,
                "video_shape": [9, 128, height, width], "audio_shape": [audio_rows, 8, 16],
                "video_held_rows": 3 if parent else 0, "audio_held_rows": audio_hold,
                "video_hold_exact": True if parent else None, "audio_hold_exact": True if parent else None,
                "video_first_interval_frames": [start - 7, start + 1] if parent else [0, 1],
                "audio_start_latent": audio_start, "scene_anchor_row": 4 if strength else None,
            }, f"{name} stage {number}")
            if not digest(stage.get("unheld_video_sha256")):
                raise ValueError(f"LTX-2.3 {name} stage {number} lacks unheld video evidence")
        by_id[name] = take

    comparisons = {}
    for label, control, protected in (
        ("first_link", "control", "protected"),
        ("prompt_change", "control_repeat", "protected_repeat"),
    ):
        left, right = by_id[control], by_id[protected]
        if left["prompt"] != right["prompt"]:
            raise ValueError(f"LTX-2.3 {label} has unmatched prompts")
        if any(a["unheld_video_sha256"] == b["unheld_video_sha256"]
               for a, b in zip(left["stages"], right["stages"], strict=True)):
            raise ValueError(f"LTX-2.3 {label} did not affect unheld video at both stages")
        comparisons[label] = {key: right[key] - left[key] for key in METRICS}
    if by_id["control"]["prompt"] == by_id["control_repeat"]["prompt"]:
        raise ValueError("LTX-2.3 comparison lacks a changed repeat prompt")
    clip = receipt.get("clip_conditioning")
    if not isinstance(clip, dict) or type(clip.get("decoded_video_frames")) is not int or clip["decoded_video_frames"] <= 0:
        raise ValueError("LTX-2.3 proof requires decoded ordinary IC-LoRA output")
    exact(clip, {"without_adapter_rejected": True, "with_adapter_rendered": True,
                "h3_rejected": True, "ltx25_rejected": True}, "clip conditioning")
    return comparisons


def wav_metrics(path: Path) -> dict:
    with path.open("rb") as stream:
        data = stream.read(8 * CHAIN_SAMPLES + 4097)
    if (not 12 <= len(data) <= 8 * CHAIN_SAMPLES + 4096
            or struct.unpack_from("<4sI4s", data) != (b"RIFF", len(data) - 8, b"WAVE")):
        raise ValueError(f"LTX-2.3 {path.name} has an invalid RIFF header")
    chunks = {}
    offset = 12
    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError(f"LTX-2.3 {path.name} contains a truncated RIFF chunk")
        kind, length = struct.unpack_from("<4sI", data, offset)
        start = offset + 8
        offset = start + length + (length & 1)
        if offset > len(data) or kind in chunks:
            raise ValueError(f"LTX-2.3 {path.name} contains an invalid RIFF chunk")
        chunks[kind] = memoryview(data)[start:start + length]
    fmt, samples = chunks.get(b"fmt ", b""), chunks.get(b"data", b"")
    if len(fmt) not in (16, 18) or (len(fmt) == 18 and fmt[16:] != b"\0\0"):
        raise ValueError(f"LTX-2.3 {path.name} lacks a standard PCM format")
    codec, channels, rate, byte_rate, block, bits = struct.unpack_from("<HHIIHH", fmt)
    if ((codec, bits) not in ((1, 16), (3, 32)) or (channels, rate) != (2, SAMPLE_RATE)
            or block != channels * bits // 8 or byte_rate != rate * block or len(samples) != CHAIN_SAMPLES * block):
        raise ValueError(f"LTX-2.3 {path.name} does not match the exact branch PCM clock")
    fact = chunks.get(b"fact")
    if fact is not None and fact != struct.pack("<I", CHAIN_SAMPLES):
        raise ValueError(f"LTX-2.3 {path.name} fact chunk disagrees with its PCM clock")
    peak, energy = 0.0, 0.0
    for (value,) in struct.iter_unpack("<h" if codec == 1 else "<f", samples):
        sample = value / 32768 if codec == 1 else value
        if not math.isfinite(sample):
            raise ValueError(f"LTX-2.3 {path.name} contains nonfinite audio")
        peak = max(peak, abs(sample))
        energy += sample * sample
    if peak <= 0:
        raise ValueError(f"LTX-2.3 {path.name} is silent")
    return {"sample_frames": CHAIN_SAMPLES, "peak_abs": peak, "rms": math.sqrt(energy / (2 * CHAIN_SAMPLES)),
            "parent_prefix_sha256": hashlib.sha256(samples[:FIRST_AUDIO_JOIN_SAMPLES * block]).hexdigest()}


def verify_artifacts(directory: Path, backend: str) -> dict:
    receipt, sheet, control, protected = (directory / name for name in ARTIFACTS)
    comparisons = verify_receipt(json.loads(receipt.read_text(encoding="utf-8")), backend)
    pixels = decode_rgb_png(sheet.read_bytes(), 768, 672, "LTX-2.3 carry contact sheet")
    if pixels == pixels[:3] * (len(pixels) // 3):
        raise ValueError("LTX-2.3 carry contact sheet is flat")
    pcm = {"control": wav_metrics(control), "protected": wav_metrics(protected)}
    if pcm["control"]["parent_prefix_sha256"] != pcm["protected"]["parent_prefix_sha256"]:
        raise ValueError("LTX-2.3 assembled audio branches did not preserve the same parent through their first audio join")
    return {"comparisons": comparisons, "pcm": pcm}


def verify_assets(snapshots: object, pins: dict, backend: str, *, preflight: bool = False) -> dict:
    """Verify the staged slots and return expected reader paths without a second asset hash."""
    if not isinstance(snapshots, dict) or set(snapshots) != {MODEL, GEMMA, ADAPTER}:
        raise ValueError("LTX-2.3 carry requires all three authenticated snapshot slots")
    path_type = PureWindowsPath if backend == "candle-cuda" else PurePosixPath
    expected = {"model-weights": set(), "tokenizer": set(), "adapter": set()}
    for name, entry in snapshots.items():
        exact(entry, {"status": "hub_content_verified", **pins[name]}, name)
        if not isinstance(entry.get("path"), str) or not digest(entry.get("manifest_sha256")):
            raise ValueError(f"LTX-2.3 {name} lacks an authenticated path and manifest")
        root = path_type(entry["path"])
        members = entry.get("files")
        if not root.is_absolute() or not isinstance(members, list) or not members:
            raise ValueError(f"LTX-2.3 {name} lacks absolute staged reader paths")
        observed = set()
        folder = PurePosixPath(entry["subfolder"])
        for member in members:
            if not isinstance(member, dict) or not isinstance(member.get("path"), str):
                raise ValueError(f"LTX-2.3 {name} has invalid staged members")
            member_path = PurePosixPath(member["path"])
            identity = member.get("digest")
            expected_width = {"lfs_sha256": 64, "git_blob_sha1": 40}.get(member.get("kind"))
            size = member.get("bytes")
            if (member_path.is_absolute() or ".." in member_path.parts or "\\" in member["path"]
                    or not isinstance(identity, str) or expected_width is None or
                    len(identity) != expected_width or not re.fullmatch(r"[0-9a-f]+", identity)
                    or type(size) is not int or size <= 0):
                raise ValueError(f"LTX-2.3 {name} has invalid authenticated member metadata")
            relative = member_path.relative_to(folder) if name != ADAPTER else member_path
            if relative in observed:
                raise ValueError(f"LTX-2.3 {name} duplicates authenticated member metadata")
            observed.add(relative)
            if name == ADAPTER:
                if len(members) != 1 or member_path != folder or identity != ADAPTER_SHA256 or root.name != folder.name:
                    raise ValueError("LTX-2.3 clip guide did not use the pinned IC-LoRA file")
                expected["adapter"].add(root)
            elif relative.as_posix() in MODEL_WEIGHTS | GEMMA_WEIGHTS:
                expected["model-weights"].add(root / relative.name)
            elif name == GEMMA and relative.as_posix() == "tokenizer.json":
                expected["tokenizer"].add(root / relative.name)
            if preflight:
                local = Path(entry["path"])
                if name != ADAPTER:
                    local = local.joinpath(*relative.parts)
                if not local.is_file() or local.stat().st_size != size:
                    raise ValueError(f"LTX-2.3 {name} changed after staging: {relative}")
        if name != ADAPTER and not {PurePosixPath(file) for file in REQUIRED_FILES[name]} <= observed:
            raise ValueError(f"LTX-2.3 {name} is missing required authenticated files")
        if preflight and name != ADAPTER:
            # Gemma is discovered by listing safetensors. An extra local shard may otherwise be loaded.
            directory = Path(entry["path"])
            checkpoint_files = {path.name for path in directory.iterdir()
                                if path.suffix == ".safetensors" and not path.name.startswith(".")}
            if checkpoint_files != {p.name for p in observed if p.suffix == ".safetensors" and len(p.parts) == 1}:
                raise ValueError(f"LTX-2.3 {name} has unexpected or missing checkpoint files in its cache directory")
    return expected


def verify_readers(snapshots: object, pins: dict, backend: str, receipts: list) -> None:
    expected = verify_assets(snapshots, pins, backend)
    path_type = PureWindowsPath if backend == "candle-cuda" else PurePosixPath
    seen = {role: set() for role in expected}
    for receipt in receipts:
        for item in receipt["items"]:
            if "absolute_lexical_path" not in item:
                continue
            path = path_type(item["absolute_lexical_path"]["display"])
            if receipt["role"] in ("model-weights", "tokenizer"):
                seen[receipt["role"]].add(path)
            if receipt["reader"] in (
                "mlx-gen::Weights::from_file",
                "crates/media/candle-gen/candle-gen/src/train/merge.rs::read_adapter_capped::std::fs::read@8751",
            ):
                seen["adapter"].add(path)
    for role, paths in expected.items():
        if not paths or not paths <= seen[role]:
            missing = ", ".join(sorted(path.name for path in paths - seen[role]))
            raise ValueError(f"LTX-2.3 authenticated {role} lacks actual reader evidence: {missing}")
    if seen["model-weights"] - expected["model-weights"] - expected["adapter"]:
        raise ValueError("LTX-2.3 native readers opened an unapproved checkpoint")
